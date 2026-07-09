# -*- coding: utf-8 -*-
"""
utils.py
"""

from __future__ import annotations
from typing import List, Dict, Optional, Tuple, Any, Union
from dataclasses import dataclass
from pathlib import Path
import os
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer
from sklearn.metrics import (
    roc_auc_score, average_precision_score, matthews_corrcoef,
    accuracy_score, precision_recall_fscore_support
)

# ---- Global Constants ----
MAX_BP_LEN = 12160


def read_fasta_records(fasta_path: str) -> Dict[str, str]:
    """Read a FASTA file into a dict of {sequence_id: sequence}."""
    if not os.path.exists(fasta_path):
        raise FileNotFoundError(f"FASTA file missing: {fasta_path}")
    records: Dict[str, str] = {}
    sid, buf = None, []
    with open(fasta_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if sid is not None:
                    records[sid] = "".join(buf).upper()
                sid = line[1:].split()[0]
                buf = []
            else:
                buf.append(line)
        if sid is not None:
            records[sid] = "".join(buf).upper()
    if not records:
        raise ValueError(f"FASTA empty: {fasta_path}")
    return records


def load_ifeature_npz(ifeature_npz_path: str):
    """Load iFeatureOmega features from .npz (expects 603-dim)."""
    if not os.path.exists(ifeature_npz_path):
        raise FileNotFoundError(f"iFeature file missing: {ifeature_npz_path}")
    z = np.load(ifeature_npz_path, allow_pickle=True)
    X = z["X"].astype(np.float32)
    ids = z["sample_ids"].astype(str)
    id2idx = {sid: i for i, sid in enumerate(ids)}
    if X.shape[1] != 603:
        raise ValueError(f"iFeature dim mismatch: expected 603, got {X.shape[1]}")
    return X, ids, id2idx


def load_ifeature_stats(stats_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load precomputed mean and std from a stats .npz file."""
    z = np.load(stats_path)
    return z["mean"].astype(np.float32), z["std"].astype(np.float32)


def save_json(obj: Dict[str, Any], path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_ratio": trainable / total if total > 0 else 0,
    }


# ---- Aggregated Track Store ----

@dataclass
class TrackRow:
    track_id: str
    resolution: int
    type_key: str
    values_path: Path
    offsets_path: Path
    lengths_path: Path
    values_data: Optional[np.ndarray] = None
    offsets_data: Optional[np.ndarray] = None
    lengths_data: Optional[np.ndarray] = None


class AGNpyStore:
    """Memory-mapped store for aggregated track data (.npy files)."""

    def __init__(self, base_dir: Path):
        self.base_dir = base_dir

        meta_path = base_dir / "tracks_metadata_npy.csv"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata missing: {meta_path}")
        self.meta_df = pd.read_csv(meta_path)

        all_ids_path = base_dir / "all_ids.txt"
        if not all_ids_path.exists():
            raise FileNotFoundError(f"ID list missing: {all_ids_path}")
        with open(all_ids_path, "r") as f:
            self.all_ids = [line.strip() for line in f if line.strip()]
        self.id2gidx = {sid: i for i, sid in enumerate(self.all_ids)}

        rows: List[TrackRow] = []
        for _, r in self.meta_df.iterrows():
            v = (base_dir / r["values_npy"]).resolve()
            o = (base_dir / r["offsets_npy"]).resolve()
            l = (base_dir / r["lengths_npy"]).resolve()
            if not v.exists():
                raise FileNotFoundError(f"Missing values: {v}")

            tr = TrackRow(str(r["track_id"]), int(r["resolution"]),
                          str(r["type_key"]), v, o, l)
            tr.values_data = np.load(v, mmap_mode="r")
            tr.offsets_data = np.load(o, mmap_mode="r")
            tr.lengths_data = np.load(l, mmap_mode="r")
            rows.append(tr)

        self.rows = rows
        self.rows_by_res = {}
        for tr in rows:
            self.rows_by_res.setdefault(tr.resolution, []).append(tr)

    def read_track_vector(self, tr: TrackRow, sample_id: str,
                          max_len: int) -> np.ndarray:
        j = self.id2gidx.get(sample_id, None)
        if j is None:
            return np.zeros((0,), dtype=np.float32)

        src = tr.values_data
        off = int(tr.offsets_data[j])
        L = int(tr.lengths_data[j])
        if L <= 0 or off < 0 or (off + L) > src.shape[0]:
            return np.zeros((0,), dtype=np.float32)

        actual_len = min(L, max_len)
        v = src[off: off + actual_len].astype(np.float32)
        if np.isnan(v).any():
            v = np.nan_to_num(v, nan=0.0)
        return v

    def list_type_keys(self, resolution: int) -> List[str]:
        return sorted(set(tr.type_key for tr in self.rows_by_res.get(resolution, [])))


def resolve_ag_npy_dir(data_roots: List[Union[str, Path]],
                       biosample: str) -> Optional[Path]:
    """Find the aggregated track directory for a biosample."""
    for root in data_roots:
        root = Path(root)
        cand1 = root / "ag_track_npy" / biosample
        cand2 = root / "ag_track" / biosample / "npy"
        if (cand1 / "tracks_metadata_npy.csv").exists():
            return cand1
        if (cand2 / "tracks_metadata_npy.csv").exists():
            return cand2
    return None


def build_global_type_maps(
    stores: Dict[str, Optional[AGNpyStore]]
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Build global type-to-index maps across all stores."""
    fine_keys, coarse_keys = set(), set()
    for _, store in stores.items():
        if store is None:
            continue
        fine_keys.update(store.list_type_keys(1))
        coarse_keys.update(store.list_type_keys(128))
    fine_map = {k: i for i, k in enumerate(sorted(fine_keys))}
    coarse_map = {k: i for i, k in enumerate(sorted(coarse_keys))}
    return fine_map, coarse_map


# ---- Dataset ----

@dataclass
class SampleRef:
    biosample: str
    sample_id: str
    label: float
    split: str
    root_path: Path


class MultiBiosampleORIDataset(Dataset):
    """
    Dataset for ORI prediction spanning one or more biosamples.
    Expects a precomputed iFeature stats file for standardization.
    """

    def __init__(self, data_roots, biosamples, split, fine_map, coarse_map,
                 max_bp_len, ifeature_stats_path=None):
        super().__init__()
        self.data_roots = [Path(p) for p in data_roots]
        self.split = split
        self.biosamples = biosamples
        self.max_bp_len = max_bp_len
        self.fine_map = fine_map
        self.coarse_map = coarse_map

        self.if_X = {}
        self.if_id2idx = {}
        self.stores = {}
        self.rows = []
        self.seqs = []
        self.report_data = []

        print(f"[{split.upper()}] Initializing dataset ({len(biosamples)} biosamples)...")

        for bs in biosamples:
            found_root = None
            for root in self.data_roots:
                if (root / "splited" / f"{bs}.bed").exists():
                    found_root = root
                    break
            if found_root is None:
                raise FileNotFoundError(f"No data root found for {bs}")

            # Load BED (filtered by split)
            bed_path = found_root / "splited" / f"{bs}.bed"
            bed_df = pd.read_csv(bed_path, sep="\t", header=None, comment="#")
            if bed_df.shape[1] < 6:
                raise ValueError(f"Invalid BED format: {bed_path}")
            bed_df.columns = (["chr", "start", "end", "id", "region_tag", "split"]
                              + list(bed_df.columns[6:]))
            bed_df = bed_df[bed_df["split"] == split].reset_index(drop=True)
            if bed_df.empty:
                continue

            # Load sequences
            fasta_path = found_root / "seq" / f"{bs}.fasta"
            fasta_records = read_fasta_records(str(fasta_path))

            # Load iFeature
            ifeature_npz_path = found_root / "iFeature" / f"{bs}.npz"
            X, ids, id2idx = load_ifeature_npz(str(ifeature_npz_path))
            self.if_X[bs] = X
            self.if_id2idx[bs] = id2idx

            # Load tracks
            ag_dir = resolve_ag_npy_dir([found_root], bs)
            if ag_dir is None:
                self.stores[bs] = None
                track_info_str = "NONE"
            else:
                self.stores[bs] = AGNpyStore(ag_dir)
                track_info_str = f"OK ({len(self.stores[bs].rows)} tracks)"

            # Build sample references
            for _, r in bed_df.iterrows():
                sid = str(r["id"])
                label = 1.0 if sid.lower().startswith(("ori", "pos")) else 0.0
                self.rows.append(SampleRef(
                    biosample=bs, sample_id=sid, label=label,
                    split=split, root_path=found_root
                ))
                seq = fasta_records.get(sid, "")
                if not seq:
                    raise ValueError(f"Empty sequence for {sid}")
                if len(seq) > self.max_bp_len:
                    seq = seq[:self.max_bp_len]
                self.seqs.append(seq)

            self.report_data.append({
                "Biosample": bs, "Samples": len(bed_df), "Tracks": track_info_str
            })

        # Standardize iFeature using precomputed stats
        if ifeature_stats_path is not None:
            mean, std = load_ifeature_stats(ifeature_stats_path)
            for bs in self.if_X:
                self.if_X[bs] = (self.if_X[bs] - mean) / std
            print(f"  iFeature standardized with: {ifeature_stats_path}")
        else:
            print("  [WARN] No iFeature stats provided; features are NOT standardized.")

        self.num_fine_types = len(self.fine_map)
        self.num_coarse_types = len(self.coarse_map)

    def __len__(self) -> int:
        return len(self.rows)

    def _build_track_matrix(self, store, sample_id, resolution,
                            C_global, L_target):
        if store is None:
            return None
        rows = store.rows_by_res.get(resolution, [])
        if not rows or C_global == 0:
            return None

        out = np.zeros((C_global, L_target), dtype=np.float32)
        type_map = self.fine_map if resolution == 1 else self.coarse_map
        cnt = np.zeros((C_global,), dtype=np.int32)
        have_any = False

        for tr in rows:
            c = type_map.get(tr.type_key, None)
            if c is None:
                continue
            v = store.read_track_vector(tr, sample_id, max_len=L_target)
            L = v.shape[0]
            if L == 0:
                continue
            out[c, :L] += v
            cnt[c] += 1
            have_any = True

        if not have_any:
            return None
        nz = cnt > 0
        out[nz, :] = out[nz, :] / cnt[nz, None]
        return torch.from_numpy(out)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        bs = row.biosample
        sid = row.sample_id
        seq_str = self.seqs[idx]
        seq_len = len(seq_str)

        gidx = self.if_id2idx[bs].get(sid, None)
        if gidx is None:
            raise ValueError(f"iFeature missing for {sid}")
        g = self.if_X[bs][gidx].astype(np.float32)

        coarse_target_len = (seq_len + 127) // 128
        fine_mat = self._build_track_matrix(
            self.stores.get(bs), sid, 1, self.num_fine_types, L_target=seq_len)
        coarse_mat = self._build_track_matrix(
            self.stores.get(bs), sid, 128, self.num_coarse_types,
            L_target=coarse_target_len)

        out = {
            "seq": seq_str,
            "global_feat": torch.from_numpy(g),
            "labels": torch.tensor(row.label, dtype=torch.float32),
        }
        if fine_mat is not None:
            out["fine_values"] = fine_mat
        if coarse_mat is not None:
            out["coarse_values"] = coarse_mat
        return out

    def print_dataset_report(self):
        if not self.report_data:
            return
        header = f"DATASET REPORT ({self.split.upper()})"
        print(f"\n{'='*80}\n{header}")
        print(pd.DataFrame(self.report_data).to_string(index=False))
        print("=" * 80 + "\n")


# ---- Data Collator ----

class DataCollatorAG:
    """Collate and pad variable-length track matrices for batching."""

    def __init__(self, tokenizer: PreTrainedTokenizer,
                 max_bp_len: int = MAX_BP_LEN):
        self.tokenizer = tokenizer
        self.max_bp_len = max_bp_len

    @staticmethod
    def _pad_and_stack(
        batch_list: List[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not batch_list:
            return None, None
        lens = [mat.shape[1] for mat in batch_list]
        max_len = max(lens)
        padded = []
        for mat in batch_list:
            L = mat.shape[1]
            if L < max_len:
                mat = torch.nn.functional.pad(mat, (0, max_len - L), "constant", 0)
            padded.append(mat)
        return torch.stack(padded, dim=0), torch.tensor(lens, dtype=torch.long)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        seqs = [b["seq"] for b in batch]
        enc = self.tokenizer(
            seqs, padding=True, truncation=True,
            max_length=self.max_bp_len, return_tensors="pt",
        )

        global_feats = torch.stack([b["global_feat"] for b in batch], dim=0)
        labels = (torch.stack([b["labels"] for b in batch], dim=0)
                  if "labels" in batch[0] else None)

        fine_values, fine_lengths = None, None
        coarse_values, coarse_lengths = None, None

        if any("fine_values" in b for b in batch):
            ref = next(b["fine_values"] for b in batch if "fine_values" in b)
            C = ref.shape[0]
            tmp = [b.get("fine_values", torch.zeros((C, 0), dtype=torch.float32))
                   for b in batch]
            fine_values, fine_lengths = self._pad_and_stack(tmp)

        if any("coarse_values" in b for b in batch):
            ref = next(b["coarse_values"] for b in batch if "coarse_values" in b)
            C = ref.shape[0]
            tmp = [b.get("coarse_values", torch.zeros((C, 0), dtype=torch.float32))
                   for b in batch]
            coarse_values, coarse_lengths = self._pad_and_stack(tmp)

        out = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "global_feat": global_feats,
        }
        if labels is not None:
            out["labels"] = labels
        if fine_values is not None:
            out["fine_values"] = fine_values
            out["fine_lengths"] = fine_lengths
        if coarse_values is not None:
            out["coarse_values"] = coarse_values
            out["coarse_lengths"] = coarse_lengths
        return out


# ---- Metrics ----

def compute_metrics(eval_pred) -> Dict[str, float]:
    """Compute evaluation metrics from Trainer predictions."""
    if hasattr(eval_pred, "predictions"):
        logits, labels = eval_pred.predictions, eval_pred.label_ids
    else:
        logits, labels = eval_pred
    logits = np.asarray(logits).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_true = labels.astype(np.float32)
    y_pred = (probs >= 0.5).astype(np.int64)
    unique = np.unique(y_true)

    try:
        auc = roc_auc_score(y_true, probs) if len(unique) > 1 else 0.5
    except Exception:
        auc = 0.5
    try:
        auprc = average_precision_score(y_true, probs) if len(unique) > 1 else 0.0
    except Exception:
        auprc = 0.0

    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred) if len(unique) > 1 else 0.0
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)

    return {
        "acc": float(acc), "auc": float(auc), "mcc": float(mcc),
        "auprc": float(auprc), "f1": float(f1),
        "recall": float(rec), "precision": float(prec),
    }
