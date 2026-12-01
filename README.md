# Swedish Grammaticality Scoring

A high-accuracy, fast, reproducible Swedish grammaticality scoring model (`[0, 1]`) built for the AI Sweden Master's Thesis selection task.

## Overview

- **Model:** Fine-tuned `AI-Sweden-Models/ModernBERT-large` (**395.83M parameters**, <31% of the 1.3B limit, standard Hugging Face `AutoModelForSequenceClassification` with `num_labels=1`, native 8,192-token context), published at [`Chunk1e/swedish-grammaticality-modernbert-large`](https://huggingface.co/Chunk1e/swedish-grammaticality-modernbert-large).
- **Objective:** Soft `BCEWithLogitsLoss` on continuous targets in `[0, 1]` + in-batch pairwise logistic ranking loss (`bce_rank`).
- **Training Data (66,492 rows):** Published at [`Chunk1e/swedish-grammaticality-scoring`](https://huggingface.co/datasets/Chunk1e/swedish-grammaticality-scoring). Combines full balanced authentic Swedish L2 learner data from **DaLAJ-GED** (`sprakbanken-se/superlim-2`, 33,536 rows) + deterministic graded multi-error Swedish synthetic corruptions across 14 linguistic error categories applied to clean DaLAJ sentences (16,000 rows) and native **Swedish Wikipedia** formal sentences & multi-sentence paragraphs (16,000 rows) + starter `train.jsonl` (478 × 2). Strictly zero overlap with `starter_repo/data/test.jsonl`, `val_dalaj.jsonl` (DaLAJ `dev`), and `test_dalaj.jsonl` (DaLAJ `test`, blind).
- **Short Paper:** See [`paper.md`](paper.md) for full methodology, scaling experiments, ablations, results, and error analysis.

## Results (NVIDIA GeForce RTX 4070 SUPER / Intel Core i5-13600KF)

| Split | N | Spearman | ROC-AUC | MAE | Throughput |
|---|---|---|---|---|---|
| **Starter Test** (`evaluate.py` end-to-end incl. cold start & load) | 120 | **0.856** | **0.981** | **0.063** | **816 samples/min** (8.8s GPU; 5.65s / 1,273 samples/min CPU excl. Python cold start) |
| **DaLAJ Dev** (real human L2 Swedish) | 4,536 | **0.758** | **0.938** | **0.104** | **78,605 samples/min** (3.46s GPU) |
| **DaLAJ Test** (strictly blind human L2 Swedish) | 4,223 | **0.767** | **0.942** | **0.100** | **79,453 samples/min** (3.19s GPU) |
| **Graded Val** (DaLAJ + Wiki 0/1/2/3 errors) | 2,000 | **0.896** | **0.976** | **0.083** | **54,307 samples/min** (2.21s GPU) |

### Model Scaling Comparison (same 66,492-row training set)

| Model | Params | Starter Test Sp / AUC / MAE | DaLAJ Test (blind) Sp / AUC / MAE | Graded Val Sp / AUC / MAE | GPU Throughput (DaLAJ Test) |
|---|---|---|---|---|---|
| Official Starter Baseline (Frozen ModernBERT-large + SVR, 478 rows) | 396M | 0.528 / 0.783 / — | — | — | 714 s/min (CPU) |
| `KB/electra-small-swedish-cased-discriminator` | 16.08M | 0.826 / 0.969 / 0.100 | 0.689 / 0.902 / 0.132 | 0.813 / 0.948 / 0.118 | 337,907 s/min |
| `KBLab/electra-base-swedish-cased-discriminator` | 124.69M | 0.831 / **0.983** / 0.068 | 0.734 / 0.925 / 0.120 | 0.847 / 0.968 / 0.106 | 151,234 s/min |
| **`AI-Sweden-Models/ModernBERT-large` (Selected)** | **395.83M** | **0.856** / 0.981 / **0.063** | **0.767 / 0.942 / 0.100** | **0.896 / 0.976 / 0.083** | **79,453 s/min** |

## Quickstart: Inference

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

- Input JSONL: `{"id": ..., "text": "..."}`
- Output JSONL: `{"id": ..., "score": <float between 0 and 1>}`
- Override model path or HF repo with `--model <path-or-hf-id>`.

Verify against the official starter evaluation script:

```bash
git clone https://github.com/nicher92/swedish_correctness_classifier.git starter_repo
python starter_repo/evaluate.py --repo . --input starter_repo/data/test.jsonl --labels starter_repo/data/test_labels.jsonl
```

## Reproducing Training from Scratch

All random seeds are fixed (`--seed 42`) and dependency versions are pinned in `requirements.txt`.

```bash
# 1. Install pinned dependencies (for CUDA GPU training, install CUDA PyTorch wheel e.g. cu128)
pip install -r requirements.txt

# 2. Clone official starter repo for train anchor + held-out test exclusion & evaluation
git clone https://github.com/nicher92/swedish_correctness_classifier.git starter_repo

# 3. Build deterministic large-scale datasets (66,492 train + val/test splits, zero leakage)
python build_dataset.py --seed 42 --output-dir data

# 4. Fine-tune AI-Sweden-Models/ModernBERT-large with BF16 AMP
python train.py \
  --model-name AI-Sweden-Models/ModernBERT-large \
  --train-file data/train_combined.jsonl \
  --output-dir models/best \
  --epochs 3 --batch-size 16 --grad-accum 2 \
  --lr 2e-5 --head-lr-mult 3.0 --max-length 256 \
  --loss bce_rank --gradient-checkpointing --evals-per-epoch 2 --seed 42

# 5. Run full evaluation across all 4 benchmarks and qualitative error analysis
python error_analysis.py --model models/best --out-json outputs/eval_best.json

# 6. (Optional) Reproduce all baseline and model-scaling experiments (16M / 125M / 396M)
python run_ablations.py
```

## Publishing to Hugging Face Hub

```bash
python -c "from huggingface_hub import login; login()"
python publish_hf.py \
  --model-dir models/best \
  --model-repo <your-hf-username>/swedish-grammaticality-modernbert-large \
  --dataset-repo <your-hf-username>/swedish-grammaticality-scoring
```

After uploading, update `DEFAULT_MODEL` in `predict.py` to your published Hugging Face Model ID so anyone cloning the GitHub repo can run `python predict.py --input test.jsonl --output scores.jsonl` directly without local weights.
