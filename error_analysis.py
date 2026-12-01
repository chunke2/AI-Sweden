"""
Comprehensive evaluation and qualitative error analysis for Swedish grammaticality models.

Evaluates a model directory on:
  1. Starter held-out test set (starter_repo/data/test.jsonl + test_labels.jsonl)
  2. DaLAJ Dev validation set (data/val_dalaj.jsonl)
  3. DaLAJ Test blind human test set (data/test_dalaj.jsonl)
  4. Graded synthetic validation set (data/val_graded.jsonl)

Also extracts concrete failure modes (false positives and false negatives)
for the paper's Limitations section.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from predict import predict_scores


def eval_split(
    name: str,
    texts: list[str],
    y_score: list[float],
    y_label: list[str],
    model_path: str,
    batch_size: int,
    device: str = "",
):
    t0 = time.perf_counter()
    preds = predict_scores(texts, model_path=model_path, batch_size=batch_size, device_override=device)
    elapsed = time.perf_counter() - t0

    sp = float(spearmanr(y_score, preds).correlation)
    auc = float(roc_auc_score([lbl == "good" for lbl in y_label], preds))
    mae = float(np.mean(np.abs(np.array(y_score) - np.array(preds))))
    spm = len(texts) / max(elapsed, 1e-6) * 60.0
    print(f"| {name} | {len(texts)} | {sp:.4f} | {auc:.4f} | {mae:.4f} | {elapsed:.2f}s | {spm:.0f} |")
    return preds, {"spearman": sp, "roc_auc": auc, "mae": mae, "time_s": elapsed, "samples_per_min": spm}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to local HF model dir or HF model ID")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="", help="Optional device override: cuda or cpu")
    parser.add_argument("--out-json", type=str, default="", help="Optional path to save analysis JSON")
    args = parser.parse_args()

    print(f"Evaluating model: {args.model} (device={args.device or 'auto'})\n")
    print("| Split | N | Spearman | ROC-AUC | MAE | Time | Samples/min |")
    print("|---|---|---|---|---|---|---|")

    metrics = {}

    # 1. Starter test set
    test_rows = [json.loads(l) for l in open("starter_repo/data/test.jsonl", encoding="utf-8")]
    lbl_map = {r["id"]: r for r in map(json.loads, open("starter_repo/data/test_labels.jsonl", encoding="utf-8"))}
    t_texts = [r["text"] for r in test_rows]
    t_scores = [lbl_map[r["id"]]["score"] for r in test_rows]
    t_labels = [lbl_map[r["id"]]["label"] for r in test_rows]
    t_preds, metrics["starter_test"] = eval_split(
        "Starter Test", t_texts, t_scores, t_labels, args.model, args.batch_size, args.device
    )

    # 2. DaLAJ Dev
    d_rows = [json.loads(l) for l in open("data/val_dalaj.jsonl", encoding="utf-8")]
    _, metrics["dalaj_val"] = eval_split(
        "DaLAJ Dev",
        [r["text"] for r in d_rows],
        [r["score"] for r in d_rows],
        [r["label"] for r in d_rows],
        args.model,
        args.batch_size,
        args.device,
    )

    # 3. DaLAJ Test (strictly blind human test set)
    dt_path = Path("data/test_dalaj.jsonl")
    if dt_path.exists():
        dt_rows = [json.loads(l) for l in open(dt_path, encoding="utf-8")]
        _, metrics["dalaj_test"] = eval_split(
            "DaLAJ Test (blind)",
            [r["text"] for r in dt_rows],
            [r["score"] for r in dt_rows],
            [r["label"] for r in dt_rows],
            args.model,
            args.batch_size,
            args.device,
        )

    # 4. Graded synthetic val
    g_rows = [json.loads(l) for l in open("data/val_graded.jsonl", encoding="utf-8")]
    g_preds, metrics["graded_val"] = eval_split(
        "Graded Val",
        [r["text"] for r in g_rows],
        [r["score"] for r in g_rows],
        [r["label"] for r in g_rows],
        args.model,
        args.batch_size,
        args.device,
    )

    # Qualitative error analysis on Starter Test
    errors = []
    for r, y_s, y_l, p in zip(test_rows, t_scores, t_labels, t_preds):
        errors.append({
            "id": r["id"],
            "text": r["text"],
            "true_score": y_s,
            "true_label": y_l,
            "pred_score": round(p, 4),
            "abs_err": round(abs(y_s - p), 4),
        })

    fps = sorted([e for e in errors if e["true_label"] == "poor"], key=lambda x: -x["pred_score"])[:8]
    fns = sorted([e for e in errors if e["true_label"] == "good"], key=lambda x: x["pred_score"])[:5]

    print("\n--- Top False Positives (poor text scored high) ---")
    for e in fps:
        print(f"  [true={e['true_score']:.2f}, pred={e['pred_score']:.3f}] {e['text']}")

    print("\n--- Top False Negatives (good text scored low) ---")
    for e in fns:
        print(f"  [true={e['true_score']:.2f}, pred={e['pred_score']:.3f}] {e['text']}")

    # Mean predicted score per error count on Graded Val
    by_bucket: dict[str, list[float]] = {}
    for r, p in zip(g_rows, g_preds):
        src = r["source"]
        if src.endswith("_clean"):
            b = "0_errors_clean"
        elif src.endswith("_1err"):
            b = "1_error"
        elif src.endswith("_2err"):
            b = "2_errors"
        elif src.endswith("_3err"):
            b = "3_errors"
        else:
            b = src
        by_bucket.setdefault(b, []).append(p)
    print("\n--- Calibration on Graded Val (mean predicted score by corruption level) ---")
    for b in ("0_errors_clean", "1_error", "2_errors", "3_errors"):
        vals = by_bucket.get(b, [])
        if vals:
            print(f"  {b:16s}: n={len(vals):4d}, mean_pred={np.mean(vals):.3f}, std={np.std(vals):.3f}")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": args.model,
                    "device": args.device or "auto",
                    "metrics": metrics,
                    "false_positives": fps,
                    "false_negatives": fns,
                    "graded_calibration": {k: float(np.mean(v)) for k, v in by_bucket.items()},
                },
                f,
                indent=2,
                ensure_ascii=False,
            )


if __name__ == "__main__":
    main()
