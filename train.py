"""
Train a Swedish grammaticality scoring model in standard Hugging Face format.

Architecture:
    AutoModelForSequenceClassification (num_labels=1) initialized from a Swedish
    pretrained encoder (<1.3B params), e.g.:
      - KB/electra-small-swedish-cased-discriminator (16M)
      - KBLab/electra-base-swedish-cased-discriminator (110M)
      - AI-Sweden-Models/ModernBERT-large (396M)
      - AI-Sweden-Models/roberta-large-1160k (355M)
      - KBLab/megatron-bert-large-swedish-cased-165k (370M)

Objective:
    - bce_rank (default): Soft BCEWithLogitsLoss on continuous targets in [0, 1]
      plus an in-batch pairwise logistic ranking loss to directly optimize
      Spearman rank correlation.
    - bce: Soft BCEWithLogitsLoss only.
    - mse: MSELoss on sigmoid(logits).

GPU Optimizations:
    - Automatic mixed precision (BF16 on Ampere/Ada+ GPUs, FP16 fallback on older GPUs)
    - Gradient accumulation & optional gradient checkpointing
    - Mid-epoch validation checkpoints (--eval-steps-per-epoch)
    - Proper AdamW weight-decay grouping (no decay on biases/LayerNorm)
"""

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
    set_seed,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)


class GrammaticalityDataset(Dataset):
    def __init__(self, rows: List[dict]):
        self.texts = [r["text"] for r in rows]
        self.scores = [float(r["score"]) for r in rows]
        self.labels = [1 if r.get("label") == "good" else 0 for r in rows]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        return {
            "text": self.texts[idx],
            "score": self.scores[idx],
            "label": self.labels[idx],
        }


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch: List[dict]) -> Dict[str, torch.Tensor]:
        enc = tokenizer(
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["scores"] = torch.tensor([b["score"] for b in batch], dtype=torch.float32)
        enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc

    return collate


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss_type: str,
    rank_weight: float = 0.25,
) -> torch.Tensor:
    logits = logits.squeeze(-1).float()
    targets = targets.float()
    if loss_type == "mse":
        preds = torch.sigmoid(logits)
        return F.mse_loss(preds, targets)

    bce = F.binary_cross_entropy_with_logits(logits, targets)
    if loss_type == "bce":
        return bce

    # bce_rank: pairwise logistic ranking loss for pairs with score gap >= 0.10
    diff_t = targets.unsqueeze(1) - targets.unsqueeze(0)
    mask = diff_t >= 0.10
    if mask.any():
        diff_p = logits.unsqueeze(1) - logits.unsqueeze(0)
        rank_loss = F.softplus(-diff_p[mask]).mean()
        return bce + rank_weight * rank_loss
    return bce


def get_amp_dtype(device: str, amp_mode: str):
    if device != "cuda" or amp_mode == "none":
        return None
    if amp_mode == "bf16":
        return torch.bfloat16
    if amp_mode == "fp16":
        return torch.float16
    # auto: prefer bf16 on Ampere/Ada+ GPUs
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


@torch.inference_mode()
def evaluate_dataset(
    model,
    tokenizer,
    rows: List[dict],
    device: str,
    batch_size: int,
    max_length: int,
    amp_dtype=None,
) -> Dict[str, float]:
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    sorted_texts = [rows[i]["text"] for i in order]
    preds_sorted = []
    for start in range(0, len(sorted_texts), batch_size):
        batch_texts = sorted_texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device, non_blocking=(device == "cuda")) for k, v in enc.items()}
        if amp_dtype is not None:
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(**enc).logits.squeeze(-1).float()
        else:
            logits = model(**enc).logits.squeeze(-1).float()
        probs = torch.sigmoid(logits).cpu().numpy()
        if np.ndim(probs) == 0:
            preds_sorted.append(float(probs))
        else:
            preds_sorted.extend(probs.tolist())

    preds = [0.0] * len(rows)
    for idx, p in zip(order, preds_sorted):
        preds[idx] = p

    y_score = [float(r["score"]) for r in rows]
    y_bin = [1 if r.get("label") == "good" else 0 for r in rows]
    sp = float(spearmanr(y_score, preds).correlation)
    auc = float(roc_auc_score(y_bin, preds))
    mae = float(np.mean(np.abs(np.array(y_score) - np.array(preds))))
    return {"spearman": sp, "roc_auc": auc, "mae": mae}


def load_jsonl(path: str, limit: int = 0) -> List[dict]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    if limit > 0:
        rows = rows[:limit]
    return rows


def build_optimizer_params(model, lr: float, weight_decay: float, head_lr_mult: float = 1.0):
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    head_keys = ("classifier", "head", "score")
    groups = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = any(k in name for k in head_keys)
        is_no_decay = any(nd in name for nd in no_decay)
        groups.append({
            "params": [param],
            "lr": lr * (head_lr_mult if is_head else 1.0),
            "weight_decay": 0.0 if is_no_decay else weight_decay,
        })
    return groups


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a Swedish grammaticality scoring model.")
    parser.add_argument("--model-name", type=str, default="KBLab/electra-base-swedish-cased-discriminator")
    parser.add_argument("--train-file", type=str, default="data/train_combined.jsonl")
    parser.add_argument("--val-dalaj", type=str, default="data/val_dalaj.jsonl")
    parser.add_argument("--val-graded", type=str, default="data/val_graded.jsonl")
    parser.add_argument("--output-dir", type=str, default="models/electra-base-combined")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--head-lr-mult", type=float, default=3.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--loss", type=str, default="bce_rank", choices=["bce_rank", "bce", "mse"])
    parser.add_argument("--rank-weight", type=float, default=0.25)
    parser.add_argument("--amp", type=str, default="auto", choices=["auto", "bf16", "fp16", "none"])
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--evals-per-epoch", type=int, default=2, help="Evaluate N times per epoch (e.g. 2 = mid + end)")
    parser.add_argument("--max-train-samples", type=int, default=0, help="Optional cap for fast ablation runs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
    else:
        torch.set_num_threads(os.cpu_count() or 8)
        gpu_name = "CPU"

    amp_dtype = get_amp_dtype(device, args.amp)
    use_scaler = (device == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(args.train_file, limit=args.max_train_samples)
    val_dalaj = load_jsonl(args.val_dalaj)
    val_graded = load_jsonl(args.val_graded)

    print(
        f"Device: {device} ({gpu_name}) | AMP: {amp_dtype} | Model: {args.model_name} | "
        f"Loss: {args.loss} | EffBatch: {args.batch_size * args.grad_accum}",
        flush=True,
    )
    print(f"Train: {len(train_rows)} | Val-DaLAJ: {len(val_dalaj)} | Val-Graded: {len(val_graded)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    config = AutoConfig.from_pretrained(
        args.model_name,
        num_labels=1,
        problem_type="regression",
    )
    if hasattr(config, "reference_compile"):
        config.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        config=config,
        ignore_mismatched_sizes=True,
    ).to(device)

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,} ({n_params / 1e6:.2f}M)", flush=True)
    assert n_params < 1_300_000_000, "Model exceeds 1.3B parameter constraint!"

    train_ds = GrammaticalityDataset(train_rows)
    collate_fn = make_collate_fn(tokenizer, args.max_length)
    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=g,
        pin_memory=(device == "cuda"),
    )

    param_groups = build_optimizer_params(model, args.lr, args.weight_decay, args.head_lr_mult)
    optimizer = torch.optim.AdamW(param_groups)
    steps_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_composite = -1.0
    history = []
    t0 = time.perf_counter()

    def run_eval(tag: str, avg_loss: float):
        nonlocal best_composite
        m_dalaj = evaluate_dataset(model, tokenizer, val_dalaj, device, args.eval_batch_size, args.max_length, amp_dtype)
        m_graded = evaluate_dataset(model, tokenizer, val_graded, device, args.eval_batch_size, args.max_length, amp_dtype)
        composite = 0.5 * (m_dalaj["roc_auc"] + m_graded["spearman"])
        rec = {
            "checkpoint": tag,
            "train_loss": avg_loss,
            "val_dalaj": m_dalaj,
            "val_graded": m_graded,
            "composite": composite,
            "elapsed_s": time.perf_counter() - t0,
        }
        history.append(rec)
        print(
            f"==> [{tag}] DaLAJ AUC={m_dalaj['roc_auc']:.4f} Sp={m_dalaj['spearman']:.4f} MAE={m_dalaj['mae']:.4f} | "
            f"Graded Sp={m_graded['spearman']:.4f} AUC={m_graded['roc_auc']:.4f} MAE={m_graded['mae']:.4f} | "
            f"Composite={composite:.4f} ({rec['elapsed_s']:.1f}s)",
            flush=True,
        )
        if composite > best_composite:
            best_composite = composite
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            print(f"    Saved new best model to {out_dir}", flush=True)
        model.train()

    # Determine eval step intervals inside each epoch
    eval_points = set()
    if args.evals_per_epoch > 1:
        for k in range(1, args.evals_per_epoch):
            eval_points.add(int(len(train_loader) * k / args.evals_per_epoch))
    eval_points.add(len(train_loader))

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        ep_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            inputs = {
                k: v.to(device, non_blocking=(device == "cuda"))
                for k, v in batch.items()
                if k in ("input_ids", "attention_mask", "token_type_ids")
            }
            targets = batch["scores"].to(device, non_blocking=(device == "cuda"))

            if amp_dtype is not None:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(**inputs).logits
                    loss = compute_loss(logits, targets, args.loss, args.rank_weight)
            else:
                logits = model(**inputs).logits
                loss = compute_loss(logits, targets, args.loss, args.rank_weight)

            scaled_loss = loss / args.grad_accum
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += loss.item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 200 == 0 or step == len(train_loader):
                elapsed_ep = time.perf_counter() - ep_t0
                sps = (step * args.batch_size) / max(elapsed_ep, 1e-6)
                print(
                    f"  Epoch {epoch}/{args.epochs} | Step {step}/{len(train_loader)} | "
                    f"Loss {running_loss / step:.4f} | {sps:.1f} samples/s",
                    flush=True,
                )

            if step in eval_points:
                frac = epoch - 1 + step / len(train_loader)
                run_eval(f"ep{frac:.2f}", running_loss / step)

    summary = {
        "args": vars(args),
        "device": device,
        "gpu_name": gpu_name,
        "amp_dtype": str(amp_dtype),
        "n_params": n_params,
        "best_composite": best_composite,
        "history": history,
    }
    with open(out_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Training finished in {time.perf_counter() - t0:.1f}s. Best composite={best_composite:.4f}", flush=True)


if __name__ == "__main__":
    main()
