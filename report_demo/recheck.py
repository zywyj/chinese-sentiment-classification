"""Recompute report Tables 6-2, 8-2, Fig. 6.2, and validate the offline comparison slider."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import unicodedata

import pyarrow.parquet as pq
from tokenizers import Tokenizer


def check(ok, message):
    if not ok:
        raise ValueError(message)


def has_han(text):
    return any("CJK" in unicodedata.name(c, "") and "IDEOGRAPH" in unicodedata.name(c, "") for c in text)


def run(root):
    output = root / "output"
    tokenizer = Tokenizer.from_file(str(output / "grouped/best/tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    labels = defaultdict(Counter)
    lengths = [[0, 0] for _ in range(4)]
    seen = set()
    for split in ["train", "validation", "test"]:
        file = root / "data/grouped" / (split + ".parquet")
        rows = pq.read_table(file, columns=["text", "label"]).to_pylist()
        current = {r["text"] for r in rows}
        check(not (current & seen), "Identical text in different splits")
        seen.update(current)
        print(split, "rows", len(rows), "unique", len(current),
              "no Han", sum(not has_han(r["text"]) for r in rows))
        # Keep special tokens, without any truncation or padding.
        for start in range(0, len(rows), 256):
            batch = rows[start:start+256]
            for row, tokens in zip(batch, tokenizer.encode_batch([r["text"] for r in batch]), strict=True):
                text, label = row["text"], int(row["label"])
                check(text.strip() and label in (0, 1), "Invalid text or label")
                labels[text][label] += 1
                row["length"] = len(tokens.ids)
                lengths[sum(row["length"] > t for t in (64, 128, 256))][label] += 1
        if split == "test":
            test = rows
    counts = [[0, 0] for _ in range(3)]
    for cm in labels.values():
        n = sum(cm.values())
        bucket = 0 if n == 1 else (1 if len(cm) == 1 else 2)
        counts[bucket][0] += 1
        counts[bucket][1] += n
    print("Table 6-2 [groups,rows] single/same/conflict", counts)
    print("Minimum disagreements", sum(min(c[0], c[1]) for c in labels.values()))
    print("Fig 6.2 [negative,positive] <=64,65-128,129-256,>256", lengths)
    with (output / "study_rows.csv").open(encoding="utf-8-sig", newline="") as f:
        scores = list(csv.DictReader(f))
    for i, (row, pred) in enumerate(zip(test, scores, strict=True)):
        check((i, row["label"], row["length"]) == tuple(int(pred[k]) for k in ("index", "label", "tokens")),
              f"Prediction alignment mismatch at {i}")
    nb, lr, rbt = "tfidf_naive_bayes", "tfidf_logistic_regression", "rbt128"
    def correct(p, k):
        return (float(p[k]) >= .5) == (int(p["label"]) == 0)
    for k in [nb, lr, rbt]:
        kept = [p for row, p in zip(test, scores) if has_han(row["text"])]
        print(k, "correct on full and Han subset", sum(correct(p,k) for p in scores),
              sum(correct(p,k) for p in kept), "/", len(kept))
    # Count both directions, separately for each original label.
    print("Table 8-2: method A, B, label, fixed, broken, net")
    for a, b in [(nb, lr), (lr, rbt)]:
        for y in ("0", "1"):
            changes = Counter((correct(p,a),correct(p,b)) for p in scores if p["label"] == y)
            plus, minus = changes[False,True], changes[True,False]
            print(a, b, y, plus, minus, plus - minus)
    html = Path(__file__).with_name("compare.html").read_text(encoding="utf-8")
    snapshot, _ = json.JSONDecoder().raw_decode(html.split("const series=", 1)[1])
    for k, saved in zip((rbt, lr, nb), snapshot, strict=True):
        n = 0
        curve = []
        for row in sorted(scores, key=lambda p: -float(p[k])):
            n += int(row["label"] == "0")
            curve.append(n)
        print(k, "matches fixed demonstration for every K:", curve == saved)
        print("negative counts", {i: curve[i-1] for i in (500,954) if len(curve)>=i})


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    run(args.parse_args().root)
