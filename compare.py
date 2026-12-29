"""Reproduce the grouped comparison. Inputs stay local; export aggregate results only."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from sklearn.metrics import confusion_matrix

from baselines import load_split
from metrics import classification_metrics, threshold_predictions


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def classification(y, pred):
    matrix = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    return dict(samples=len(y), correct=matrix[0][0] + matrix[1][1],
                confusion_matrix=matrix, **classification_metrics(y, pred))


def compare_rows(y, baseline, rbt):
    """Count paired wins/losses on the same rows, retaining duplicate records."""
    n = Counter((a == t, b == t) for t, a, b in zip(y, baseline, rbt, strict=True))
    return {"both_correct": n[True, True], "rbt3_only": n[False, True],
            "baseline_only": n[True, False], "both_wrong": n[False, False]}


def read_scores(path, x, y):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [(r["text"], int(r["label"])) for r in rows] != list(zip(x, y)):
        raise ValueError(f"File or record order mismatch: {path}")
    scores = [float(r["negative_probability"]) for r in rows]
    if not all(0 <= value <= 1 for value in scores):
        raise ValueError("Invalid score")
    pred = [int(r["prediction"]) for r in rows]
    if pred != threshold_predictions(scores, 0.5):
        raise ValueError("Use threshold 0.50 and full precision probabilities")
    return scores, pred


def split_stats(x, y):
    groups = defaultdict(set)
    for t, label in zip(x, y, strict=True):
        groups[t].add(label)
    return {"rows": len(y), "unique_texts": len(groups), "negative": y.count(0),
            "positive": y.count(1), "conflicts": sum(len(v) > 1 for v in groups.values())}


def input_audit(pieces, model, limit, test_predictions=None):
    """Identical token sequences can arise even without identical source strings."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    encoded, counts, full = {}, {}, {}
    for name, (texts, _) in pieces.items():
        long = tokenizer(texts, truncation=False, padding=False, verbose=False)["input_ids"]
        full[name] = list(map(tuple, long))
        batch = tokenizer(texts, truncation=True, padding=False, max_length=limit)
        encoded[name] = list(map(tuple, batch["input_ids"]))
        counts[name] = {"truncated": sum(len(t) > limit for t in long),
                        "unique_inputs": len(set(encoded[name]))}
    for left, right in combinations(encoded, 2):
        previous = set(encoded[left])
        counts[right]["also_in_" + left] = sum(t in previous for t in encoded[right])
        uncut = set(full[left])
        counts[right]["full_match_" + left] = sum(t in uncut for t in full[right])
    if test_predictions is not None:
        train_ids = set(encoded["train"])
        unseen = [i for i, ids in enumerate(encoded["test"]) if ids not in train_ids]
        gold = pieces["test"][1]
        counts["test"]["excluding_train_matches"] = {
            k: classification([gold[i] for i in unseen], [p[i] for i in unseen])
            for k, p in test_predictions.items()
        }
    return counts


def compare(data, run, baseline_file, dest):
    pieces = {name: load_split(data / f"{name}.parquet") for name in ("train", "validation", "test")}
    overlap = {a + "_" + b: len(set(pieces[a][0]) & set(pieces[b][0]))
               for a, b in combinations(pieces, 2)}
    if any(overlap.values()):
        raise ValueError("Identical texts cross split boundaries")
    manifest = read_json(run / "run_manifest.json")
    if manifest["eval_split"] != "validation":
        raise ValueError("This experiment selects checkpoints on validation only")
    states = [read_json(p) for p in run.glob("checkpoint-*/trainer_state.json")]
    state = max(states, key=lambda item: item["global_step"])
    history = state["log_history"]
    validation = []
    for rec in history:
        if "eval_accuracy" in rec:
            val = {k: rec[k] for k in ("epoch", "step", "eval_accuracy", "eval_macro_f1", "eval_loss")}
            val["correct"] = round(val["eval_accuracy"] * len(pieces["validation"][1]))
            validation.append(val)
    best = max(validation, key=lambda v: v["eval_accuracy"])
    if Path(manifest["best_checkpoint"]).name != f"checkpoint-{best['step']}":
        raise ValueError("Recorded best checkpoint does not match validation history")
    vx, vy = pieces["validation"]
    vscores, vpred = read_scores(run / "validation.csv", vx, vy)
    if classification(vy, vpred)["correct"] != best["correct"]:
        raise ValueError("Reloaded model differs from best validation result")
    x, y = pieces["test"]
    _, pred = read_scores(run / "test.csv", x, y)
    metrics = {"rbt3": classification(y, pred)}
    paired, predictions = {}, {"rbt3": pred}
    with baseline_file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [(r["text"], int(r["label"])) for r in rows] != list(zip(x, y)):
        raise ValueError("Baseline rows do not match the test file")
    for key in ("tfidf_logistic_regression", "tfidf_naive_bayes"):
        bp = [int(row[key]) for row in rows]
        predictions[key] = bp
        metrics[key] = classification(y, bp)
        paired[key] = compare_rows(y, bp, pred)
    report = {
        "grouped_split": read_json(data / "split_manifest.json"),
        "split_stats": {s: split_stats(*part) for s, part in pieces.items()},
        "tokenized_inputs": input_audit(pieces, run / "best", manifest["max_length"], predictions),
        "exact_text_intersections": overlap,
        "training": {"model": "hfl/rbt3", **{k: manifest[k] for k in (
            "seed", "epochs", "batch_size", "learning_rate", "max_length", "eval_split")},
            "best_step": best["step"], "best_epoch": best["epoch"],
            "selection": "highest validation accuracy", "steps": state["global_step"]},
        "validation": validation,
        "training_loss": [[v["step"], v["loss"]] for v in history if "loss" in v],
        "validation_thresholds": {f"{t:.2f}": classification(vy, threshold_predictions(vscores, t))
                                  for t in (0.4, 0.5, 0.6)},
        "test_negative_threshold": 0.5,
        "matrix_order": "rows: true, columns: predicted; both [negative, positive]",
        "grouped_test": metrics, "paired_test": paired,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/grouped"))
    parser.add_argument("--run", type=Path, default=Path("output/grouped"))
    parser.add_argument("--baselines", type=Path, default=Path("output/baselines.csv"))
    parser.add_argument("--output", type=Path, default=Path("output/comparison.json"))
    args = parser.parse_args()
    compare(args.data_dir, args.run, args.baselines, args.output)
