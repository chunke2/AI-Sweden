"""
Publish the trained Swedish grammaticality scoring model and dataset to Hugging Face Hub.

Usage:
    # First log in once via: python -c "from huggingface_hub import login; login()"
    python publish_hf.py \
        --model-dir models/best \
        --model-repo <your-username>/swedish-grammaticality-electra-small \
        --dataset-repo <your-username>/swedish-grammaticality-scoring
"""

import argparse
from pathlib import Path

from datasets import DatasetDict, load_dataset
from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description="Upload model and dataset to Hugging Face Hub.")
    parser.add_argument("--model-dir", required=True, help="Local HF model directory to upload")
    parser.add_argument("--model-repo", required=True, help="Target HF model repo ID (user/repo)")
    parser.add_argument("--dataset-repo", required=True, help="Target HF dataset repo ID (user/repo)")
    parser.add_argument("--data-dir", default="data", help="Directory containing JSONL dataset splits")
    args = parser.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    print(f"Authenticated on Hugging Face Hub as: {user}")

    # 1. Push model + tokenizer in standard Hugging Face format
    print(f"Uploading model from {args.model_dir} -> {args.model_repo} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.push_to_hub(args.model_repo)
    tokenizer.push_to_hub(args.model_repo)
    print(f"Model published: https://huggingface.co/{args.model_repo}")

    # 2. Push dataset splits (train, validation_dalaj, validation_graded)
    data_dir = Path(args.data_dir)
    print(f"Uploading dataset from {data_dir} -> {args.dataset_repo} ...")
    ds = DatasetDict({
        "train": load_dataset("json", data_files=str(data_dir / "train_combined.jsonl"), split="train"),
        "validation_dalaj": load_dataset("json", data_files=str(data_dir / "val_dalaj.jsonl"), split="train"),
        "test_dalaj": load_dataset("json", data_files=str(data_dir / "test_dalaj.jsonl"), split="train"),
        "validation_graded": load_dataset("json", data_files=str(data_dir / "val_graded.jsonl"), split="train"),
    })
    ds.push_to_hub(args.dataset_repo)
    print(f"Dataset published: https://huggingface.co/datasets/{args.dataset_repo}")


if __name__ == "__main__":
    main()
