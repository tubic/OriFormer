# -*- coding: utf-8 -*-
"""
test.py
"""

import argparse
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from peft import PeftModel
from sklearn.metrics import (
    roc_auc_score, average_precision_score, matthews_corrcoef,
    accuracy_score, precision_recall_fscore_support,
)

from model import OriFormer
from utils import (
    MAX_BP_LEN, load_json,
    MultiBiosampleORIDataset, DataCollatorAG,
    resolve_ag_npy_dir, AGNpyStore,
)


def parse_args():
    p = argparse.ArgumentParser(description="Test OriFormer model")
    p.add_argument("--data_roots", nargs="+",
                   default=["../dataset/HS_dataset", "../dataset/MM_dataset",
                            "../dataset/AT_dataset", "../dataset/GG_dataset"],
                   help="Dataset root directories")
    p.add_argument("--biosample", type=str, required=True,
                   help="Biosample to test")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Path to the checkpoint directory")
    p.add_argument("--foundation_dir", type=str, default="./foundation",
                   help="Path to foundation model directory")
    p.add_argument("--ifeature_stats_dir", type=str, default="./ifeature_stats",
                   help="Directory containing precomputed iFeature stats")
    p.add_argument("--output_dir", type=str, default="./test_results")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def calculate_metrics(y_true, y_probs, y_preds):
    """Calculate binary classification metrics."""
    if len(np.unique(y_true)) < 2:
        return {k: 0.0 for k in
                ["Accuracy", "AUC", "MCC", "AUPRC", "F1", "Recall", "Precision"]}

    auc = roc_auc_score(y_true, y_probs)
    try:
        auprc = average_precision_score(y_true, y_probs)
    except Exception:
        auprc = 0.0
    mcc = matthews_corrcoef(y_true, y_preds)
    acc = accuracy_score(y_true, y_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_preds, average="binary", zero_division=0)

    return {
        "Accuracy": acc, "AUC": auc, "MCC": mcc, "AUPRC": auprc,
        "F1": f1, "Recall": rec, "Precision": prec,
    }


def load_foundation_meta(foundation_dir: Path) -> dict:
    """Load foundation metadata."""
    for p in [foundation_dir / "foundation_meta.json",
              foundation_dir.parent / "foundation_meta.json"]:
        if p.exists():
            return load_json(p)
    raise FileNotFoundError(
        f"foundation_meta.json not found in {foundation_dir}")


def load_model(ckpt_path: Path, foundation_dir: Path, device: torch.device):
    """
    Load and assemble model.
    Auto-detect:
    - Foundation: checkpoint contains foundation_meta.json
    - Finetune: requires both foundation and checkpoint weights
    """
    print(f"Inspecting checkpoint: {ckpt_path}")

    # Load track type maps
    map_path = ckpt_path / "track_type_maps.json"
    if not map_path.exists():
        map_path = ckpt_path.parent / "track_type_maps.json"
    if not map_path.exists():
        raise FileNotFoundError("Missing track_type_maps.json")
    target_maps = load_json(map_path)
    target_fine_dim = len(target_maps.get("fine_map", {}))
    target_coarse_dim = len(target_maps.get("coarse_map", {}))

    # Detect foundation model
    is_foundation = (ckpt_path / "foundation_meta.json").exists()

    # Load architecture parameters
    f_meta = load_foundation_meta(foundation_dir)
    nt_path = f_meta["nt_model"]

    if is_foundation:
        print("Model type: FOUNDATION")
        init_fine_dim = target_fine_dim
        init_coarse_dim = target_coarse_dim
    else:
        print("Model type: FINETUNE")
        f_map_path = foundation_dir / "track_type_maps.json"
        if not f_map_path.exists():
            f_map_path = foundation_dir.parent / "track_type_maps.json"
        if f_map_path.exists():
            f_maps = load_json(f_map_path)
            init_fine_dim = len(f_maps.get("fine_map", {}))
            init_coarse_dim = len(f_maps.get("coarse_map", {}))
        else:
            print("[WARN] Foundation maps not found, using meta defaults.")
            init_fine_dim = f_meta.get("num_fine_types", 0)
            init_coarse_dim = f_meta.get("num_coarse_types", 0)

    # Initialize base architecture
    print(f"Initializing base model (fine={init_fine_dim}, "
          f"coarse={init_coarse_dim})...")
    model = OriFormer(
        nt_model_name_or_path=nt_path, nt_trainable=False,
        embed_dim=f_meta.get("embed_dim", 512),
        num_seq_layers=f_meta.get("num_seq_layers", 4),
        num_heads=f_meta.get("num_heads", 4), dropout=0.0,
        global_feat_dim=603,
        num_fine_types=init_fine_dim, num_coarse_types=init_coarse_dim,
        num_track_layers=f_meta.get("num_track_layers", 2),
        drop_cls_token=True, max_bp_len=MAX_BP_LEN,
    )

    if is_foundation:
        print(f"Loading foundation adapters from {ckpt_path}...")
        model = PeftModel.from_pretrained(model, str(ckpt_path))
    else:
        print(f"[1/2] Loading & merging foundation from {foundation_dir}...")
        model = PeftModel.from_pretrained(model, str(foundation_dir))
        model = model.merge_and_unload()

        print(f"Expanding embeddings: fine {init_fine_dim}->{target_fine_dim}, "
              f"coarse {init_coarse_dim}->{target_coarse_dim}")
        model.expand_fine_types(target_fine_dim)
        model.expand_coarse_types(target_coarse_dim)

        print(f"[2/2] Loading fine-tune adapters from {ckpt_path}...")
        model = PeftModel.from_pretrained(model, str(ckpt_path))

    model.to(device)
    model.eval()
    return model, target_maps, nt_path


def main():
    args = parse_args()
    device = torch.device(args.device)
    ckpt_path = Path(args.checkpoint)
    foundation_dir = Path(args.foundation_dir)
    out_dir = Path(args.output_dir)
    metric_dir = out_dir / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    bs = args.biosample
    stats_dir = Path(args.ifeature_stats_dir)

    is_foundation = (ckpt_path / "foundation_meta.json").exists()
    
    if is_foundation:
        stats_path = stats_dir / "global_ifeature_stats.npz"
        print(f"Routing rule: Foundation model detected. "
              f"Using global stats -> {stats_path}")
    else:
        stats_path = stats_dir / f"{bs}_ifeature_stats.npz"
        print(f"Routing rule: Finetune model detected. "
              f"Using specific stats -> {stats_path}")

    # Verify stats file existence
    if not stats_path.exists():
        print(f"[ERROR] Required iFeature stats file not found: {stats_path}")
        sys.exit(1)

    # Load model
    model, type_maps, nt_path = load_model(ckpt_path, foundation_dir, device)
    fine_map = type_maps.get("fine_map", {})
    coarse_map = type_maps.get("coarse_map", {})

    tokenizer = AutoTokenizer.from_pretrained(nt_path, trust_remote_code=True)
    collator = DataCollatorAG(tokenizer, max_bp_len=MAX_BP_LEN)

    # Load dataset
    print(f"\n{'='*40} Testing {bs} {'='*40}")
    try:
        ds = MultiBiosampleORIDataset(
            data_roots=[Path(p) for p in args.data_roots],
            biosamples=[bs], split="test",
            fine_map=fine_map, coarse_map=coarse_map,
            max_bp_len=MAX_BP_LEN,
            ifeature_stats_path=str(stats_path),  # Pass dynamically resolved path
        )
    except Exception as e:
        print(f"[ERROR] Failed to load dataset for {bs}: {e}")
        sys.exit(1)

    if len(ds) == 0:
        print(f"[WARN] No test samples for {bs}")
        sys.exit(0)

    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    collate_fn=collator, num_workers=args.num_workers)

    # Inference
    all_probs, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for batch in tqdm(dl, desc=f"Infer {bs}"):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            logits = model(**batch)["logits"]
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(batch["labels"].cpu().numpy())

    # Save predictions
    all_ids = [row.sample_id for row in ds.rows][:len(all_probs)]
    df_res = pd.DataFrame({
        "id": all_ids,
        "true_label": [int(l) for l in all_labels[:len(all_ids)]],
        "probs": [round(float(p), 4) for p in all_probs[:len(all_ids)]],
        "preds": all_preds[:len(all_ids)],
    })
    df_res.to_csv(out_dir / f"{bs}.csv", index=False)

    # Compute and save metrics
    m = calculate_metrics(all_labels, all_probs, all_preds)
    m["Biosample"] = bs
    print(f"Results: Acc={m['Accuracy']:.4f}, AUC={m['AUC']:.4f}, "
          f"MCC={m['MCC']:.4f}, AUPRC={m['AUPRC']:.4f}")

    df = pd.DataFrame([m])
    cols = ["Biosample", "Accuracy", "AUC", "MCC", "AUPRC",
            "F1", "Recall", "Precision"]
    df = df[cols]
    for c in cols[1:]:
        df[c] = df[c].apply(lambda x: f"{x:.4f}")
    df.to_csv(metric_dir / f"{bs}.csv", index=False)
    print(f"Saved metrics to {metric_dir / f'{bs}.csv'}")


if __name__ == "__main__":
    main()