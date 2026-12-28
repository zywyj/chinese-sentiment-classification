"""Fine-tune hfl/rbt3 on a local parquet dataset.

Use grouped validation by default. The original split is for historical comparisons.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/rbt3")
    parser.add_argument("--data-dir", type=Path, default=Path("data/grouped"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/grouped"))
    parser.add_argument("--eval-split", choices=["test", "validation"], default="validation")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data_files = {"train": str(args.data_dir / "train.parquet"), args.eval_split: str(args.data_dir / f"{args.eval_split}.parquet")}
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose a new output directory for each training run")
    ds = DatasetDict({name: Dataset(pq.read_table(path, columns=["text", "label"]))
                      for name, path in data_files.items()})
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=args.max_length)

    tokenized = ds.map(tokenize, batched=True, remove_columns=["text"])
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2, local_files_only=True)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {"accuracy": accuracy_score(labels, pred), "macro_f1": f1_score(labels, pred, average="macro")}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate, weight_decay=0.01, warmup_steps=0.1,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="accuracy", greater_is_better=True, seed=args.seed,
        logging_steps=20, report_to=[], save_total_limit=3,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized["train"],
                      eval_dataset=tokenized[args.eval_split], processing_class=tokenizer,
                      compute_metrics=compute_metrics)
    trainer.train()
    best = args.output_dir / "best"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))
    metrics = trainer.evaluate()
    manifest = {"model": args.model, "data_dir": str(args.data_dir), "eval_split": args.eval_split,
                "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                "max_length": args.max_length, "seed": args.seed, "metrics": metrics,
                "best_checkpoint": trainer.state.best_model_checkpoint,
                "note": "Selection metrics only. Evaluate a held-out split separately."}
    (args.output_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
