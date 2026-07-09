# -*- coding: utf-8 -*-
"""
finetune.py
"""

import gc
import sys
import shutil
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import Trainer, TrainingArguments, TrainerCallback, AutoTokenizer
from peft import PeftModel, LoraConfig, get_peft_model

from model import OriFormer
from utils import (
    MAX_BP_LEN,
    AGNpyStore, resolve_ag_npy_dir, build_global_type_maps,
    MultiBiosampleORIDataset, DataCollatorAG, compute_metrics,
    load_json, save_json, count_parameters, load_ifeature_npz,
)


class CopyMetaCallback(TrainerCallback):
    """Copy metadata and type maps into each checkpoint directory."""

    def __init__(self, output_dir: Path, meta: dict):
        self.output_dir = output_dir
        self.meta = meta

    def on_save(self, args, state, control, **kwargs):
        ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if ckpt_dir.exists():
            save_json(self.meta, ckpt_dir / "finetune_meta.json")
            src = self.output_dir / "track_type_maps.json"
            if src.exists():
                shutil.copy2(src, ckpt_dir / "track_type_maps.json")


def compute_train_stats(data_roots, biosample):
    """
    Compute iFeature mean/std from the training split of a single biosample.
    Returns (mean, std) arrays of shape (603,).
    """
    # Locate data root
    found_root = None
    for root in data_roots:
        if (root / "splited" / f"{biosample}.bed").exists():
            found_root = root
            break
    if found_root is None:
        raise FileNotFoundError(f"No data root found for {biosample}")

    # Load BED and filter to train split
    bed_path = found_root / "splited" / f"{biosample}.bed"
    bed_df = pd.read_csv(bed_path, sep="\t", header=None, comment="#")
    bed_df.columns = (["chr", "start", "end", "id", "region_tag", "split"]
                      + list(bed_df.columns[6:]))
    train_ids = set(bed_df[bed_df["split"] == "train"]["id"].astype(str))

    # Load iFeature and select training samples
    npz_path = found_root / "iFeature" / f"{biosample}.npz"
    X, ids, _ = load_ifeature_npz(str(npz_path))
    train_mask = np.array([sid in train_ids for sid in ids])
    X_train = X[train_mask]

    if X_train.shape[0] == 0:
        raise ValueError(f"No training samples found for {biosample}")

    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    return mean, std


def resolve_ifeature_stats(data_roots, biosample, stats_dir):
    """
    Resolve the iFeature stats file for a biosample.
    If a precomputed file exists in stats_dir, return its path.
    Otherwise, compute stats from the training split, save, and return the path.
    """
    stats_path = Path(stats_dir) / f"{biosample}_ifeature_stats.npz"
    if stats_path.exists():
        print(f"  Using precomputed stats: {stats_path}")
        return str(stats_path)

    print(f"  Stats file not found. Computing from training split...")
    mean, std = compute_train_stats(data_roots, biosample)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(stats_path, mean=mean, std=std)
    print(f"  Saved stats: {stats_path} (computed from train split)")
    return str(stats_path)


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune OriFormer on a single biosample")
    p.add_argument("--data_roots", nargs="+",
                   default=["../dataset/HS_dataset", "../dataset/MM_dataset",
                            "../dataset/AT_dataset", "../dataset/CE_dataset",
                            "../dataset/DM_dataset", "../dataset/GG_dataset"],
                   help="Dataset root directories")
    p.add_argument("--biosample", type=str, required=True,
                   help="Biosample to fine-tune on")
    p.add_argument("--foundation_dir", type=str, default="./foundation",
                   help="Foundation model checkpoint directory")
    p.add_argument("--output_root", type=str, default="./finetune",
                   help="Root directory for fine-tune outputs")
    p.add_argument("--ifeature_stats_dir", type=str, default="./ifeature_stats",
                   help="Directory containing precomputed iFeature stats")
    # Training hyperparameters
    p.add_argument("--per_device_train_batch_size", type=int, default=16)
    p.add_argument("--per_device_eval_batch_size", type=int, default=16)
    p.add_argument("--num_train_epochs", type=int, default=10)
    p.add_argument("--learning_rate", type=float, default=5e-6)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--logging_steps", type=int, default=1)
    p.add_argument("--save_strategy", type=str, default="steps")
    p.add_argument("--eval_strategy", type=str, default="steps")
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    biosample = args.biosample
    data_roots = [Path(p) for p in args.data_roots]
    fdir = Path(args.foundation_dir)
    out_dir = Path(args.output_root) / biosample
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Fine-tuning: {biosample}")
    print(f"Output: {out_dir}")
    print(f"{'='*60}")

    # 1. Load foundation metadata and type maps
    meta_candidates = [fdir / "foundation_meta.json",
                       fdir.parent / "foundation_meta.json"]
    f_meta = None
    for p in meta_candidates:
        if p.exists():
            f_meta = load_json(p)
            break
    if f_meta is None:
        raise FileNotFoundError(f"foundation_meta.json not found in {fdir}")

    map_candidates = [fdir / "track_type_maps.json",
                      fdir.parent / "track_type_maps.json"]
    f_maps = None
    for p in map_candidates:
        if p.exists():
            f_maps = load_json(p)
            break
    if f_maps is None:
        raise FileNotFoundError("track_type_maps.json not found")

    # 2. Extend type maps with new track types from the target biosample
    print("Scanning tracks...")
    ag_dir = resolve_ag_npy_dir(data_roots, biosample)
    store = AGNpyStore(ag_dir) if ag_dir is not None else None
    fine_map_new, coarse_map_new = build_global_type_maps({biosample: store})

    fine_map = dict(f_maps.get("fine_map", {}))
    coarse_map = dict(f_maps.get("coarse_map", {}))
    num_fine_old = len(fine_map)
    num_coarse_old = len(coarse_map)

    for k in sorted(fine_map_new):
        if k not in fine_map:
            fine_map[k] = len(fine_map)
    for k in sorted(coarse_map_new):
        if k not in coarse_map:
            coarse_map[k] = len(coarse_map)

    save_json({"fine_map": fine_map, "coarse_map": coarse_map},
              out_dir / "track_type_maps.json")
    print(f"Fine types: {num_fine_old} -> {len(fine_map)}")
    print(f"Coarse types: {num_coarse_old} -> {len(coarse_map)}")

    # 3. Resolve iFeature stats
    stats_path = resolve_ifeature_stats(data_roots, biosample,
                                        args.ifeature_stats_dir)

    # 4. Datasets
    ds_kwargs = dict(
        data_roots=data_roots, biosamples=[biosample],
        fine_map=fine_map, coarse_map=coarse_map, max_bp_len=MAX_BP_LEN,
        ifeature_stats_path=stats_path,
    )
    train_ds = MultiBiosampleORIDataset(split="train", **ds_kwargs)
    val_ds = MultiBiosampleORIDataset(split="val", **ds_kwargs)

    # 5. Tokenizer
    print(f"Loading tokenizer: {f_meta['nt_model']}")
    tokenizer = AutoTokenizer.from_pretrained(f_meta["nt_model"],
                                              trust_remote_code=True)

    # 6. Build model: initialize with foundation dimensions, load LoRA, merge
    print("Initializing base model...")
    model = OriFormer(
        nt_model_name_or_path=f_meta["nt_model"], nt_trainable=False,
        embed_dim=f_meta["embed_dim"],
        num_seq_layers=f_meta["num_seq_layers"],
        num_heads=f_meta["num_heads"],
        dropout=f_meta["dropout"],
        global_feat_dim=603,
        num_fine_types=num_fine_old,
        num_coarse_types=num_coarse_old,
        num_track_layers=f_meta["num_track_layers"],
        drop_cls_token=True, max_bp_len=MAX_BP_LEN,
    )

    print(f"Loading and merging foundation LoRA from {fdir}...")
    model = PeftModel.from_pretrained(model, str(fdir))
    model = model.merge_and_unload()

    # Expand embeddings for new track types
    model.expand_fine_types(len(fine_map))
    model.expand_coarse_types(len(coarse_map))

    # 7. Apply new LoRA for fine-tuning
    print("Applying fine-tuning LoRA...")
    peft_config = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["query", "value"],
        lora_dropout=0.1, bias="none",
        modules_to_save=["pool", "global_proj", "global_ln", "cls",
                         "fine_encoder", "coarse_encoder"],
    )
    model = get_peft_model(model, peft_config)

    param_stats = count_parameters(model)
    print(f"Model stats: {param_stats}")

    # 8. Save metadata
    finetune_meta = vars(args).copy()
    finetune_meta["data_roots"] = [str(p) for p in data_roots]
    finetune_meta.update(param_stats)
    finetune_meta["from_foundation"] = str(fdir)
    finetune_meta["cmd"] = " ".join(sys.argv)
    save_json(finetune_meta, out_dir / "finetune_meta.json")

    # 9. Trainer
    collator = DataCollatorAG(tokenizer, max_bp_len=MAX_BP_LEN)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate,
                      weight_decay=args.weight_decay)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        eval_strategy=args.eval_strategy,
        save_steps=args.eval_steps,
        eval_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=args.seed,
        bf16=True,
        report_to=["tensorboard"],
        logging_dir=str(out_dir / "runs"),
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=8,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        max_grad_norm=0.5,
        gradient_accumulation_steps=8,
    )

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
        tokenizer=None, data_collator=collator,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, None),
        callbacks=[CopyMetaCallback(out_dir, finetune_meta)],
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()
    # save_json(finetune_meta, out_dir / "finetune_meta.json")
    print(f"Fine-tuning completed for {biosample}.")

    # Release memory
    del model, trainer, optimizer
    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
