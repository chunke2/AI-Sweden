"""
Comprehensive evaluation and qualitative error analysis for Swedish grammaticality models.

Evaluates a model directory on:
  1. Starter held-out test set (starter_repo/data/test.jsonl + test_labels.jsonl)
  2. DaLAJ validation set (data/val_dalaj.jsonl)
  3. Graded synthetic validation set (data/val_graded.jsonl)

Also extracts concrete failure modes (false positives, false negatives, and
worst score errors) for the paper's Limitations section.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from predict import predict_scores


def eval_split(name: str, texts: list[str], y_score: list[float], y_label: list[str], model_path: str, batch_size: int):
    t0 = time.perf_counter()
    preds = predict_scores(texts, model_path=model_path, batch_size=batch_size)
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
    parser.add_argument("--out-json", type=str, default="", help="Optional path to save analysis JSON")
    args = parser.parse_args()

    print(f"Evaluating model: {args.model}\n")
    print("| Split | N | Spearman | ROC-AUC | MAE | Time | Samples/min |")
    print("|---|---|---|---|---|---|---|")

    # 1. Starter test set
    test_rows = [json.loads(l) for l in open("starter_repo/data/test.jsonl", encoding="utf-8")]
    lbl_map = {r["id"]: r for r in map(json.loads, open("starter_repo/data/test_labels.jsonl", encoding="utf-8"))}
    t_texts = [r["text"] for r in test_rows]
    t_scores = [lbl_map[r["id"]]["score"] for r in test_rows]
    t_labels = [lbl_map[r["id"]]["label"] for r in test_rows]
    t_preds, m_test = eval_split("Starter Test", t_texts, t_scores, t_labels, args.model, args.batch_size)

    # 2. DaLAJ val
    d_rows = [json.loads(l) for l in open("data/val_dalaj.jsonl", encoding="utf-8")]
    d_preds, m_dalaj = eval_split(
        "DaLAJ Val",
        [r["text"] for r in d_rows],
        [r["score"] for r in d_rows],
        [r["label"] for r in d_rows],
        args.model,
        args.batch_size,
    )

    # 3. Graded synthetic val
    g_rows = [json.loads(l) for l in open("data/val_graded.jsonl", encoding="utf-8")]
    g_preds, m_graded = eval_split(
        "Graded Val",
        [r["text"] for r in g_rows],
        [r["score"] for r in g_rows],
        [r["label"] for r in g_rows],
        args.model,
        args.batch_size,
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

    # Worst false positives (poor text scored high)
    fps = sorted([e for e in errors if e["true_label"] == "poor"], key=lambda x: -x["pred_score"])[:5]
    # Worst false negatives (good text scored low)
    fns = sorted([e for e in errors if e["true_label"] == "good"], key=lambda x: x["pred_score"])[:5]

    print("\n--- Top False Positives (poor text scored high) ---")
    for e in fps:
        print(f"  [true={e['true_score']:.2f}, pred={e['pred_score']:.3f}] {e['text']}")

    print("\n--- Top False Negatives (good text scored low) ---")
    for e in fns:
        print(f"  [true={e['true_score']:.2f}, pred={e['pred_score']:.3f}] {e['text']}")

    # Mean predicted score per error count on Graded Val
    by_src = {}
    for r, p in zip(g_rows, g_preds):
        by_src.setdefault(r["source"], []).append(p)
    print("\n--- Calibration on Graded Val (mean predicted score by corruption level) ---")
    for src in ("synthetic_clean", "synthetic_1err", "synthetic_2err", "synthetic_3err"):
        vals = by_src.get(src, [])
        if vals:
            print(f"  {src:16s}: n={len(vals):3d}, mean_pred={np.mean(vals):.3f}, std={np.std(vals):.3f}")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model": args.model,
                    "metrics": {"starter_test": m_test, "dalaj_val": m_dalaj, "graded_val": m_graded},
                    "false_positives": fps,
                    "false_negatives": fns,
                    "graded_calibration": {k: float(np.mean(v)) for k, v in by_src.items()},
                },
                f,
                indent=2,
                ensure_ascii=False,
            )


if __name__ == "__main__":
    main()
