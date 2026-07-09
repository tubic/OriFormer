# -*- coding: utf-8 -*-
"""
train_foundation.py
"""

import sys
import time
import shutil
import argparse
from pathlib import Path

from peft import LoraConfig, get_peft_model
from transformers import (Trainer, TrainingArguments, EarlyStoppingCallback,
                          TrainerCallback, AutoTokenizer)

from model import OriFormer
from utils import (
    MAX_BP_LEN,
    AGNpyStore, resolve_ag_npy_dir, build_global_type_maps,
    MultiBiosampleORIDataset, DataCollatorAG, compute_metrics,
    save_json, count_parameters,
)


class CopyMetaCallback(TrainerCallback):
    """Copy metadata and type maps into each checkpoint directory."""

    def __init__(self, root_dir: Path, meta_data: dict):
        self.root_dir = Path(root_dir)
        self.meta_data = meta_data

    def on_save(self, args, state, control, **kwargs):
        try:
            ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if ckpt_dir.exists():
                save_json(self.meta_data, ckpt_dir / "foundation_meta.json")
                src = self.root_dir / "track_type_maps.json"
                if src.exists():
                    shutil.copy2(src, ckpt_dir / "track_type_maps.json")
        except Exception as e:
            print(f"[WARN] CopyMetaCallback: {e}")


def parse_args():
    p = argparse.ArgumentParser(description="Train OriFormer foundation model")
    p.add_argument("--data_roots", nargs="+",
                   default=["../dataset/HS_dataset", "../dataset/MM_dataset",
                            "../dataset/CE_dataset"],
                   help="Dataset root directories")
    p.add_argument("--biosamples", nargs="+", required=True,
                   help="Biosamples for foundation training")
    p.add_argument("--nt_model", type=str,
                   default="../nucleotide-transformer-v2-50m-multi-species/")
    p.add_argument("--output_dir", type=str, default="./foundation_model")
    p.add_argument("--ifeature_stats", type=str, default="./ifeature_stats/global_ifeature_stats.npz",
                   help="Path to global iFeature stats .npz file")
    # Training hyperparameters
    p.add_argument("--per_device_train_batch_size", type=int, default=16)
    p.add_argument("--per_device_eval_batch_size", type=int, default=16)
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_strategy", type=str, default="steps")
    p.add_argument("--eval_strategy", type=str, default="steps")
    p.add_argument("--eval_steps", type=int, default=50)
    p.add_argument("--save_total_limit", type=int, default=50)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--resume_from_checkpoint", type=str, default=None)
    p.add_argument("--early_stop", action="store_true")
    p.add_argument("--early_stop_patience", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=8)
    # Model architecture
    p.add_argument("--embed_dim", type=int, default=512)
    p.add_argument("--num_seq_layers", type=int, default=4)
    p.add_argument("--num_track_layers", type=int, default=2)
    p.add_argument("--num_heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    return p.parse_args()


def main():
    args = parse_args()
    data_roots = [Path(p) for p in args.data_roots]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Data roots: {data_roots}")
    print(f"Biosamples: {args.biosamples}")

    # Tokenizer
    print(f"Loading tokenizer: {args.nt_model}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.nt_model,
                                                  trust_remote_code=True)
    except Exception as e:
        print(f"[FATAL] Failed to load tokenizer: {e}")
        sys.exit(1)

    # Track stores (memory-mapped)
    stores = {}
    print("Loading track stores (mmap mode)...")
    for bs in args.biosamples:
        ag_dir = resolve_ag_npy_dir(data_roots, bs)
        if ag_dir is None:
            print(f"[INFO] No tracks for {bs}, skipping.")
            stores[bs] = None
        else:
            stores[bs] = AGNpyStore(ag_dir)

    fine_map, coarse_map = build_global_type_maps(stores)
    save_json({"fine_map": fine_map, "coarse_map": coarse_map},
              output_dir / "track_type_maps.json")

    # Datasets
    print("\nInitializing datasets...")
    ds_kwargs = dict(
        data_roots=data_roots, biosamples=args.biosamples,
        fine_map=fine_map, coarse_map=coarse_map, max_bp_len=MAX_BP_LEN,
        ifeature_stats_path=args.ifeature_stats,
    )
    train_ds = MultiBiosampleORIDataset(split="train", **ds_kwargs)
    val_ds = MultiBiosampleORIDataset(split="val", **ds_kwargs)
    train_ds.print_dataset_report()
    val_ds.print_dataset_report()

    # Model
    model = OriFormer(
        nt_model_name_or_path=args.nt_model, nt_trainable=False,
        embed_dim=args.embed_dim, num_seq_layers=args.num_seq_layers,
        num_heads=args.num_heads, dropout=args.dropout, global_feat_dim=603,
        num_fine_types=len(fine_map), num_coarse_types=len(coarse_map),
        num_track_layers=args.num_track_layers, drop_cls_token=True,
        max_bp_len=MAX_BP_LEN,
    )

    # LoRA configuration
    modules_to_save = [
        "seq_proj", "coarse_to_seq", "fine_fusion_proj",
        "pool", "global_proj", "global_ln", "cls",
        "fine_encoder", "coarse_encoder",
    ] + [f"seq_blocks.{i}" for i in range(len(model.seq_blocks))]

    peft_config = LoraConfig(
        r=16, lora_alpha=32, target_modules=["query", "value"],
        lora_dropout=0.1, bias="none", modules_to_save=modules_to_save,
    )
    model = get_peft_model(model, peft_config)

    # Save metadata
    foundation_meta = vars(args)
    foundation_meta["data_roots"] = [str(p) for p in data_roots]
    foundation_meta.update(count_parameters(model))
    foundation_meta.update({"max_bp_len": MAX_BP_LEN, "cmd": " ".join(sys.argv)})
    save_json(foundation_meta, output_dir / "foundation_meta.json")

    # Trainer
    collator = DataCollatorAG(tokenizer, max_bp_len=MAX_BP_LEN)
    run_name = f"run_{time.strftime('%Y%m%d_%H%M%S')}"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        max_grad_norm=0.5,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        eval_strategy=args.eval_strategy,
        save_steps=args.eval_steps,
        eval_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_mcc",
        greater_is_better=True,
        seed=args.seed,
        bf16=True,
        report_to=["tensorboard"],
        logging_dir=str(output_dir / "runs" / run_name),
        run_name=run_name,
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=(args.num_workers > 0),
        gradient_accumulation_steps=8,
    )

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_ds, eval_dataset=val_ds,
        tokenizer=None, data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[CopyMetaCallback(output_dir, foundation_meta)],
    )
    if args.early_stop:
        trainer.add_callback(
            EarlyStoppingCallback(early_stopping_patience=args.early_stop_patience))

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model()
    save_json(foundation_meta, output_dir / "foundation_meta.json")


if __name__ == "__main__":
    main()
