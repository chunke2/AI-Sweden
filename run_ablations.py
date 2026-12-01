"""
Run reproducible baseline, data-ablation, and model-scaling experiments
and evaluate every model on Starter Test, DaLAJ Dev, DaLAJ Test (blind), and Graded Val.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from transformers import AutoModel, AutoTokenizer, set_seed


def run_frozen_svr_baseline():
    """Frozen KB/electra-small mean-pooled embeddings + SVR trained on starter train.jsonl."""
    print("\n=== Experiment 0: Frozen KB/electra-small + SVR (starter train only) ===", flush=True)
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "KB/electra-small-swedish-cased-discriminator"
    tok = AutoTokenizer.from_pretrained(model_name)
    enc_model = AutoModel.from_pretrained(model_name).to(device).eval()

    @torch.inference_mode()
    def embed(texts, batch_size=64):
        out = []
        for i in range(0, len(texts), batch_size):
            b = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt")
            b = {k: v.to(device) for k, v in b.items()}
            h = enc_model(**b).last_hidden_state.float()
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
        return np.concatenate(out, axis=0)

    train_rows = [json.loads(l) for l in open("starter_repo/data/train.jsonl", encoding="utf-8")]
    X_tr = embed([r["text"] for r in train_rows])
    y_tr = np.array([r["score"] for r in train_rows])
    reg = make_pipeline(StandardScaler(), SVR(C=1.0)).fit(X_tr, y_tr)

    results = {}
    test_rows = [json.loads(l) for l in open("starter_repo/data/test.jsonl", encoding="utf-8")]
    lbl_map = {r["id"]: r for r in map(json.loads, open("starter_repo/data/test_labels.jsonl", encoding="utf-8"))}
    t0 = time.perf_counter()
    preds_t = np.clip(reg.predict(embed([r["text"] for r in test_rows])), 0, 1)
    dt = time.perf_counter() - t0
    results["starter_test"] = {
        "spearman": float(spearmanr([lbl_map[r["id"]]["score"] for r in test_rows], preds_t).correlation),
        "roc_auc": float(roc_auc_score([lbl_map[r["id"]]["label"] == "good" for r in test_rows], preds_t)),
        "time_s": dt,
    }

    for name, path in [
        ("dalaj_val", "data/val_dalaj.jsonl"),
        ("dalaj_test", "data/test_dalaj.jsonl"),
        ("graded_val", "data/val_graded.jsonl"),
    ]:
        if not Path(path).exists():
            continue
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        preds = np.clip(reg.predict(embed([r["text"] for r in rows])), 0, 1)
        results[name] = {
            "spearman": float(spearmanr([r["score"] for r in rows], preds).correlation),
            "roc_auc": float(roc_auc_score([r["label"] == "good" for r in rows], preds)),
        }

    Path("outputs").mkdir(exist_ok=True)
    with open("outputs/eval_frozen_svr.json", "w", encoding="utf-8") as f:
        json.dump({"model": "frozen_electra_small_svr", "metrics": results}, f, indent=2)
    print("Frozen SVR results:", json.dumps(results, indent=2), flush=True)


def run_cmd(cmd: list[str]):
    print("\n>>> Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    run_frozen_svr_baseline()

    # Scaling 1: ELECTRA-small (16M) on full 66k combined dataset
    run_cmd([
        sys.executable, "train.py",
        "--model-name", "KB/electra-small-swedish-cased-discriminator",
        "--train-file", "data/train_combined.jsonl",
        "--output-dir", "models/electra-small-v2",
        "--epochs", "3", "--batch-size", "64", "--lr", "1.5e-4", "--head-lr-mult", "2.0",
        "--max-length", "256", "--loss", "bce_rank", "--evals-per-epoch", "2", "--seed", "42",
    ])
    run_cmd([
        sys.executable, "error_analysis.py",
        "--model", "models/electra-small-v2",
        "--out-json", "outputs/eval_electra_small_v2.json",
    ])

    # Scaling 2: ELECTRA-base (125M) on full 66k combined dataset
    run_cmd([
        sys.executable, "train.py",
        "--model-name", "KBLab/electra-base-swedish-cased-discriminator",
        "--train-file", "data/train_combined.jsonl",
        "--output-dir", "models/electra-base-v2",
        "--epochs", "3", "--batch-size", "32", "--lr", "3e-5", "--head-lr-mult", "3.0",
        "--max-length", "256", "--loss", "bce_rank", "--evals-per-epoch", "2", "--seed", "42",
    ])
    run_cmd([
        sys.executable, "error_analysis.py",
        "--model", "models/electra-base-v2",
        "--out-json", "outputs/eval_electra_base_v2.json",
    ])

    # Scaling 3: AI-Sweden ModernBERT-large (396M) on full 66k combined dataset
    run_cmd([
        sys.executable, "train.py",
        "--model-name", "AI-Sweden-Models/ModernBERT-large",
        "--train-file", "data/train_combined.jsonl",
        "--output-dir", "models/modernbert-large-v2",
        "--epochs", "3", "--batch-size", "16", "--grad-accum", "2", "--lr", "2e-5", "--head-lr-mult", "3.0",
        "--max-length", "256", "--loss", "bce_rank", "--gradient-checkpointing",
        "--evals-per-epoch", "2", "--seed", "42",
    ])
    run_cmd([
        sys.executable, "error_analysis.py",
        "--model", "models/modernbert-large-v2",
        "--out-json", "outputs/eval_modernbert_large_v2.json",
    ])

    print("\nAll scaling & ablation experiments completed!", flush=True)


if __name__ == "__main__":
    main()
