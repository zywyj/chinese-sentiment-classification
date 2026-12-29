"""Reproducible classical baselines for comparison with the Transformer model."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def load_split(path: Path):
    ds = pq.read_table(path, columns=["text", "label"]).to_pydict()
    return ds["text"], ds["label"]


def score(model, x_train, y_train, x_test, y_test):
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return pred, {"accuracy": float(accuracy_score(y_test, pred)), "macro_f1": float(f1_score(y_test, pred, average="macro")), "negative_recall": float(recall_score(y_test, pred, pos_label=0))}


def make_models():
    """Return unfitted pipelines. Both comparators learn the vocabulary on train only."""
    features = dict(analyzer="char", ngram_range=(2, 5), min_df=2, max_features=100000)
    return {
        "tfidf_logistic_regression": Pipeline([("tfidf", TfidfVectorizer(**features)),
                                              ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
        "tfidf_naive_bayes": Pipeline([("tfidf", TfidfVectorizer(**features)), ("clf", MultinomialNB())]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("data/grouped"))
    parser.add_argument("--output", type=Path, default=Path("output/baselines.json"))
    parser.add_argument("--output-csv", type=Path, help="Local predictions with text for row alignment")
    args = parser.parse_args()
    x_train, y_train = load_split(args.input_dir / "train.parquet")
    x_test, y_test = load_split(args.input_dir / "test.parquet")
    models = make_models()
    predictions, results = {}, {}
    for name, model in models.items():
        predictions[name], results[name] = score(model, x_train, y_train, x_test, y_test)
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["text", "label", *predictions])
            writer.writerows(zip(x_test, y_test, *predictions.values(), strict=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
