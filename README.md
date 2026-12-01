# Swedish Grammaticality Scoring

A fast, compact, reproducible Swedish grammaticality scoring model (`[0, 1]`) built for the AI Sweden Master's Thesis selection task.

## Overview

- **Model:** Fine-tuned `KB/electra-small-swedish-cased-discriminator` (**16.08M parameters**, standard Hugging Face `AutoModelForSequenceClassification` with `num_labels=1`).
- **Objective:** Soft `BCEWithLogitsLoss` on continuous targets in `[0, 1]` + in-batch pairwise logistic ranking loss (`bce_rank`).
- **Training Data (22,956 rows):** Balanced authentic Swedish learner data from **DaLAJ-GED** (`sprakbanken-se/superlim-2`) + deterministic graded multi-error Swedish synthetic corruptions (0/1/2/3 errors) + starter `train.jsonl`. Strictly zero overlap with `starter_repo/data/test.jsonl`.
- **Short Paper:** See [`paper.md`](paper.md) for full methodology, ablations, results, and error analysis.

## Results (AMD Ryzen 7 5800H CPU, no GPU)

| Split | N | Spearman | ROC-AUC | MAE | Throughput (CPU) |
|---|---|---|---|---|---|
| **Starter Test** (`evaluate.py` end-to-end incl. load) | 120 | **0.795** | **0.944** | 0.094 | **513 samples/min** (14.0s total; 1.12s pure inference = 6,406 samples/min) |
| **DaLAJ Val** (real human L2 Swedish) | 4,538 | **0.679** | **0.895** | 0.132 | **21,716 samples/min** |
| **Graded Val** (0/1/2/3 synthetic errors) | 1,200 | **0.768** | **0.939** | 0.131 | **21,568 samples/min** |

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
python starter_repo/evaluate.py --repo . --input starter_repo/data/test.jsonl --labels starter_repo/data/test_labels.jsonl
```

## Reproducing Training from Scratch

All random seeds are fixed (`--seed 42`) and dependency versions are pinned in `requirements.txt`.

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Build deterministic datasets (DaLAJ + graded synthetic + starter train)
python build_dataset.py --seed 42 --output-dir data

# 3. Train the Swedish ELECTRA-small grammaticality scorer
python train.py \
  --model-name KB/electra-small-swedish-cased-discriminator \
  --train-file data/train_combined.jsonl \
  --output-dir models/best \
  --epochs 3 --batch-size 32 --lr 1.5e-4 --loss bce_rank --seed 42

# 4. Run full evaluation and qualitative error analysis
python error_analysis.py --model models/best --out-json outputs/eval_best.json

# 5. (Optional) Reproduce all baseline and data ablation experiments
python run_ablations.py
```

## Publishing to Hugging Face Hub

```bash
python -c "from huggingface_hub import login; login()"
python publish_hf.py \
  --model-dir models/best \
  --model-repo <your-hf-username>/swedish-grammaticality-electra-small \
  --dataset-repo <your-hf-username>/swedish-grammaticality-scoring
```

After uploading, update `DEFAULT_MODEL` in `predict.py` to your published Hugging Face Model ID so anyone cloning the GitHub repo can run `python predict.py --input test.jsonl --output scores.jsonl` directly without local weights.
