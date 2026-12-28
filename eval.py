"""Evaluate a local checkpoint and optionally export predictions."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from metrics import classification_metrics, threshold_predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, default=Path("data/grouped/test.parquet"))
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args()
    ds = pq.read_table(args.data_file, columns=["text", "label"]).to_pydict()
    texts, labels = ds["text"], [int(x) for x in ds["label"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(args.checkpoint), local_files_only=True).to(device).eval()
    negative_probs = []
    with torch.no_grad():
        for start in range(0, len(texts), args.batch_size):
            batch = tokenizer(texts[start:start + args.batch_size], truncation=True, padding=True, max_length=args.max_length, return_tensors="pt").to(device)
            negative_probs.extend(torch.softmax(model(**batch).logits, dim=-1)[:, 0].cpu().tolist())
    preds = threshold_predictions(negative_probs, args.threshold)
    result = {"samples": len(labels), "threshold": args.threshold, **classification_metrics(labels, preds),
              "confusion_matrix": confusion_matrix(labels, preds).tolist(),
              "classification_report": classification_report(labels, preds, target_names=["负面", "正面"], output_dict=True)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True); args.output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_csv, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f); writer.writerow(["text", "label", "negative_probability", "prediction"])
            writer.writerows([[t, y, round(p, 6), pred] for t, y, p, pred in zip(texts, labels, negative_probs, preds)])


if __name__ == "__main__":
    main()
