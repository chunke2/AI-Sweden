"""
Inference script for Swedish grammaticality scoring (0 = poor, 1 = good).

Required interface:
    python predict.py --input test.jsonl --output scores.jsonl

Each input line:  {"id": ..., "text": "..."}
Each output line: {"id": ..., "score": <float between 0 and 1>}
"""

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Published Hugging Face Model ID (works out-of-the-box without local weights)
DEFAULT_MODEL = "Chunk1e/swedish-grammaticality-modernbert-large"


def resolve_model_path(model_arg: str) -> str:
    if model_arg:
        return model_arg
    return DEFAULT_MODEL


@torch.inference_mode()
def predict_scores(
    texts: list[str],
    model_path: str,
    batch_size: int = 64,
    max_length: int = 512,
    device_override: str = "",
) -> list[float]:
    device = device_override or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(os.cpu_count() or 8)
        dtype = torch.float32
    else:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            dtype=dtype,
        )
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            torch_dtype=dtype,
        )
    if hasattr(model.config, "reference_compile"):
        model.config.reference_compile = False
    model = model.to(device).eval()

    # Sort by character length to minimize padding overhead, then restore original order
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]

    preds_sorted: list[float] = []
    for start in range(0, len(sorted_texts), batch_size):
        batch = sorted_texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device, non_blocking=(device == "cuda")) for k, v in enc.items()}
        logits = model(**enc).logits.squeeze(-1).float()
        probs = torch.sigmoid(logits).clamp(0.0, 1.0).cpu().tolist()
        if isinstance(probs, float):
            probs = [probs]
        preds_sorted.extend(probs)

    scores = [0.0] * len(texts)
    for idx, score in zip(order, preds_sorted):
        scores[idx] = float(score)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score Swedish texts for grammatical correctness (0 = poor, 1 = good)."
    )
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default="", help="Hugging Face model ID or local model directory")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size")
    parser.add_argument("--max-length", type=int, default=512, help="Maximum token length")
    parser.add_argument("--device", default="", help="Optional device override: cuda or cpu")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    model_path = resolve_model_path(args.model)
    texts = [r["text"] for r in rows]
    scores = predict_scores(
        texts=texts,
        model_path=model_path,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device_override=args.device,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": float(s)}) + "\n")


if __name__ == "__main__":
    main()
