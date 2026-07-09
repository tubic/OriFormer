# -*- coding: utf-8 -*-
"""
Convert AlphaGenome track `.npz` files into `.npy` memmap triplets
with a unified sample order.

Usage:
python npz2npy.py --ag_track_dir ../HS_dataset/ag_track --out_dir ../HS_dataset/ag_track_npy
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
from numpy.lib.format import open_memmap


# Track type key helpers.
def _norm_str(x) -> str:
    if x is None: return "NA"
    s = str(x).strip()
    return s if s else "NA"

def make_track_type_key(row: pd.Series) -> str:
    """Build `output_type|assay|histone|tf`, or `output_type|name` for splice sites."""
    output_type = _norm_str(row.get("output_type", "NA"))
    name = _norm_str(row.get("name", "NA"))
    assay = _norm_str(row.get("Assay title", "NA")) 
    histone = _norm_str(row.get("histone_mark", "NA"))
    tf = _norm_str(row.get("transcription_factor", "NA"))
    
    if output_type == "splice_sites":
        return f"{output_type}|{name}"
    else:
        return f"{output_type}|{assay}|{histone}|{tf}"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ag_track_dir", type=str, default="./ag_track",
                   help="Directory containing biosample subdirectories with .npz tracks. Default: ./ag_track")
    p.add_argument("--out_dir", type=str, default="./ag_track_npy",
                   help="Root output directory. Subdirectories for each biosample will be created here.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing files if True.")
    return p.parse_args()

def load_bed_ids(bed_path: Path):
    """Load sample IDs from a BED file and preserve the original order."""
    cols = ["chr","start","end","id","region_tag","split"]
    try:
        # Accept BED files with extra columns and rename only required fields.
        df = pd.read_csv(bed_path, sep="\t", header=None, comment='#')
        if df.shape[1] < 4:
            raise ValueError("BED file must have at least 4 columns")
        mapping = {0: "chr", 1: "start", 2: "end", 3: "id", 5: "split"}
        df = df.rename(columns=mapping)
    except Exception as e:
        print(f"[Error] Failed to read BED {bed_path}: {e}")
        return []
        
    # Keep the full original order across train/val/test.
    ids = df["id"].astype(str).tolist()
    return ids

def convert_one_biosample(bs: str, ag_track_root: Path, data_root: Path, out_root: Path, overwrite: bool):
    """
    Convert one biosample directory.
    :param bs: Biosample name.
    :param ag_track_root: Root directory that contains biosample folders.
    :param data_root: Dataset root used to locate `splited/{bs}.bed`.
    :param out_root: Output root directory.
    """
    ag_dir = ag_track_root / bs
    meta_csv = ag_dir / "tracks_metadata.csv"
    # Expect `splited/{bs}.bed` under `data_root`.
    bed_path = data_root / "splited" / f"{bs}.bed"

    if not ag_dir.exists():
        print(f"[Skip] {bs}: Directory not found: {ag_dir}")
        return
    if not meta_csv.exists():
        print(f"[Skip] {bs}: Metadata not found: {meta_csv}")
        return
    if not bed_path.exists():
        print(f"[Skip] {bs}: BED file not found: {bed_path} (Expected at ../splited/)")
        return

    # Load global sample IDs.
    all_ids = load_bed_ids(bed_path)
    if not all_ids:
        print(f"[Skip] {bs}: failed to load IDs from BED.")
        return
        
    id_to_gidx = {sid: i for i, sid in enumerate(all_ids)}
    N = len(all_ids)

    # Ensure output layout: out_root/{biosample}/
    out_dir = out_root / bs
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save the global ID order.
    with open(out_dir / "all_ids.txt", "w") as f:
        for sid in all_ids:
            f.write(sid + "\n")

    # Load and clean metadata.
    meta_df = pd.read_csv(meta_csv)
    
    # Drop tracks on the negative strand.
    if "strand" in meta_df.columns:
        initial_count = len(meta_df)
        meta_df = meta_df[meta_df["strand"].astype(str).str.strip() != "-"]
        filtered_count = len(meta_df)
        if initial_count != filtered_count:
            print(f"[{bs}] Filtered out {initial_count - filtered_count} tracks with strand '-'")
    
    # Build type keys.
    meta_df["type_key"] = meta_df.apply(make_track_type_key, axis=1)
    
    # Deduplicate by type key, preferring `strand='.'`.
    if "strand" in meta_df.columns:
        before_dedup = len(meta_df)
        
        # Lower priority value means higher preference.
        meta_df["_strand_prio"] = meta_df["strand"].astype(str).str.strip().apply(lambda x: 0 if x == "." else 1)
        
        meta_df = meta_df.sort_values(by=["type_key", "_strand_prio"], ascending=[True, True])
        meta_df = meta_df.drop_duplicates(subset=["type_key"], keep="first")
        meta_df = meta_df.drop(columns=["_strand_prio"])
        
        after_dedup = len(meta_df)
        if before_dedup != after_dedup:
            print(f"[{bs}] Deduplicated {before_dedup - after_dedup} tracks (Conflict resolution: prioritize strand='.')")

    # Final duplicate check.
    if meta_df["type_key"].duplicated().any():
        dups = meta_df[meta_df["type_key"].duplicated()]["type_key"].unique()
        print(f"[ERROR] {bs}: Duplicate type keys found even after deduplication! Keys: {dups}")
        print(f"[Skip] {bs}: skipping due to metadata conflict.")
        return

    rows_out = []
    
    # Process each track.
    for _, row in tqdm(meta_df.iterrows(), total=len(meta_df), desc=f"Processing {bs}"):
        track_id = str(row["track_id"])
        res = int(row["resolution"])
        npz_file = ag_dir / str(row["npz_file"])
        
        if not npz_file.exists():
            # Try a fallback path under `npz/`.
            if (ag_dir / "npz" / npz_file.name).exists():
                npz_file = ag_dir / "npz" / npz_file.name
            else:
                print(f"[Warn] Missing npz file: {npz_file}")
                continue

        # Output filenames.
        v_name = f"{track_id}_values.npy"
        o_name = f"{track_id}_offsets.npy"
        l_name = f"{track_id}_lengths.npy"
        
        v_out = out_dir / v_name
        o_out = out_dir / o_name
        l_out = out_dir / l_name

        # Skip existing outputs unless overwriting.
        if v_out.exists() and o_out.exists() and l_out.exists() and not overwrite:
            rows_out.append({
                "track_id": track_id,
                "resolution": res,
                "type_key": row["type_key"],
                "values_npy": v_name,
                "offsets_npy": o_name,
                "lengths_npy": l_name,
            })
            continue

        # Load NPZ arrays.
        try:
            z = np.load(npz_file)
            ids = z["ids"].astype(str)
            values = z["values"]
            offsets = z["offsets"]
            lengths = z["lengths"]
        except Exception as e:
            print(f"[Error] Failed to load {npz_file}: {e}")
            continue

        id_to_idx = {sid: i for i, sid in enumerate(ids)}

        # Pass 1: compute total flattened length.
        total_len = 0
        exist_mask = np.zeros((N,), dtype=bool)
        src_idx = np.full((N,), -1, dtype=np.int64)
        
        for i, sid in enumerate(all_ids):
            j = id_to_idx.get(sid, -1)
            if j >= 0:
                exist_mask[i] = True
                src_idx[i] = j
                total_len += int(lengths[j])

        # Create memmaps.
        v_mem = open_memmap(v_out, mode="w+", dtype=values.dtype, shape=(total_len,))
        o_mem = open_memmap(o_out, mode="w+", dtype=offsets.dtype, shape=(N,))
        l_mem = open_memmap(l_out, mode="w+", dtype=lengths.dtype, shape=(N,))

        # Pass 2: write values and per-sample offsets.
        cursor = 0
        for i in range(N):
            if not exist_mask[i]:
                o_mem[i] = cursor
                l_mem[i] = 0
                continue
            
            j = int(src_idx[i])
            L = int(lengths[j])
            off = int(offsets[j])
            
            if L > 0:
                if off + L > len(values):
                    print(f"[Error] Index out of bounds for {track_id}, sample {ids[j]}")
                    continue
                v_mem[cursor: cursor + L] = values[off: off + L]
            
            o_mem[i] = cursor
            l_mem[i] = L
            cursor += L

        # Flush and close files.
        v_mem.flush(); o_mem.flush(); l_mem.flush()
        del v_mem, o_mem, l_mem

        # Record output metadata.
        rows_out.append({
            "track_id": track_id,
            "resolution": res,
            "type_key": row["type_key"],
            "values_npy": v_name,
            "offsets_npy": o_name,
            "lengths_npy": l_name,
        })

    # Write the output metadata table.
    if rows_out:
        out_meta = out_dir / "tracks_metadata_npy.csv"
        pd.DataFrame(rows_out).to_csv(out_meta, index=False)
        print(f"[OK] {bs}: Processed {len(rows_out)} tracks. Saved to {out_dir}")
    else:
        print(f"[Warn] {bs}: No tracks processed.")


if __name__ == "__main__":
    args = parse_args()
    
    ag_track_root = Path(args.ag_track_dir).resolve()
    out_root = Path(args.out_dir).resolve()
    
    # Infer `data_root` from the parent of `ag_track_dir`.
    data_root = ag_track_root.parent
    
    print(f"Scanning Biosamples in: {ag_track_root}")
    print(f"Inferred Data Root: {data_root} (Expects 'splited' dir here)")
    print(f"Output Root: {out_root}")
    
    if not ag_track_root.exists():
        print(f"[Error] ag_track directory not found: {ag_track_root}")
        exit(1)

    # Treat subdirectories as biosamples.
    biosamples = [
        d.name for d in ag_track_root.iterdir() 
        if d.is_dir() and not d.name.startswith(".")
    ]
    biosamples.sort()
    
    if not biosamples:
        print(f"[Warn] No subdirectories found in {ag_track_root}")
    else:
        print(f"Found {len(biosamples)} biosamples: {biosamples}")
    
    for bs in biosamples:
        convert_one_biosample(bs, ag_track_root, data_root, out_root, args.overwrite)
