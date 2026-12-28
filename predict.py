"""Offline inference for one or many Chinese texts.

Examples:
    python predict.py --checkpoint output/checkpoint-1198 --text "房间干净，服务很好"
    python predict.py --checkpoint output/checkpoint-1198 --input-csv examples.csv --output-csv predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Dict

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_texts(args: argparse.Namespace) -> List[str]:
    texts = list(args.text or [])
    if args.input_csv:
        with open(args.input_csv, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if "text" not in (reader.fieldnames or []):
                raise ValueError("input CSV must contain a text column")
            texts.extend((row.get("text") or "").strip() for row in reader)
    texts = [t for t in texts if t]
    if not texts:
        raise ValueError("provide --text or --input-csv")
    return texts


def predict(texts: List[str], checkpoint: str, max_length: int, batch_size: int, threshold: float) -> List[Dict]:
    if not 0 < threshold < 1 or batch_size < 1 or max_length < 2:
        raise ValueError("Check threshold, batch size and max length")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True).to(device)
    model.eval()
    rows: List[Dict] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(batch, truncation=True, padding=True, max_length=max_length, return_tensors="pt").to(device)
            probabilities = torch.softmax(model(**encoded).logits, dim=-1).cpu().tolist()
            for text, probs in zip(batch, probabilities):
                negative, positive = float(probs[0]), float(probs[1])
                rows.append({
                    "text": text,
                    "negative_probability": round(negative, 6),
                    "positive_probability": round(positive, 6),
                    "prediction": "负面" if negative >= threshold else "正面",
                    "label": 0 if negative >= threshold else 1,
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Use a local fine-tuned checkpoint to classify Chinese texts.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", action="append", help="text to classify; can be provided more than once")
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5, help="negative class threshold (default: 0.5)")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    rows = predict(load_texts(args), args.checkpoint, args.max_length, args.batch_size, args.threshold)
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
