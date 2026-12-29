"""Paired comparisons on the fixed test split. Never use them for checkpoint selection."""
import argparse
import csv
from pathlib import Path
import random
from statistics import quantiles

NB = "tfidf_naive_bayes"
LR = "tfidf_logistic_regression"
MAIN = "rbt128"


def paired_counts(y, before, after):
    """Separate gains from losses on exactly the same rows, by reference label."""
    if not len(y) == len(before) == len(after):
        raise ValueError("mismatched row counts")
    out = []
    for label in [0, 1]:
        pairs = [(a == t, b == t) for t, a, b in zip(y, before, after) if t == label]
        wins = pairs.count((False, True))
        losses = pairs.count((True, False))
        out.append((wins, losses, wins-losses))
    return out


def overlap(y, first, second, k):
    """Return sizes and negative counts for shared, first-only and second-only lists."""
    if not 0 < k <= len(y) or not len(y) == len(first) == len(second):
        raise ValueError("invalid k or score count")

    def select(scores):
        return set(sorted(range(len(y)), key=lambda i: (-scores[i], i))[:k])

    a, b = select(first), select(second)
    negatives = {i for i, t in enumerate(y) if t == 0}
    return [(len(group), len(group & negatives)) for group in (a & b, a-b, b-a)]


def intervals(x, y, pred, repeats=10000):
    """Resample entire original texts with replacement and keep duplicate rows together."""
    groups = {}
    for i, text in enumerate(x):
        groups.setdefault(text, []).append(i)
    units = []
    for group in groups.values():
        a, b, c = [sum(pred[key][i] == y[i] for i in group)
                   for key in (LR, MAIN, "rbt256")]
        units.append((len(group), b-a, c-b))
    rng = random.Random(42)
    first, second = [], []
    for _ in range(repeats):
        n = gap = extra = 0
        for size, d, e in rng.choices(units, k=len(units)):
            n += size
            gap += d
            extra += e
        first.append(gap*100/n)
        second.append(extra*100/n)
    for tag, values in [("128 - LR", first), ("256 - 128", second)]:
        q = quantiles(values, n=40, method="inclusive")
        print(tag, len(units), "groups, 95% percentile interval (pp):",
              f"[{q[0]:+.3f}, {q[-1]:+.3f}]")


def probe(x, y, scores):
    """Use character offsets from the seed-42 split. Never write or display review text."""
    from inference import Classifier
    net = Classifier()
    for index, cuts, lengths in [(1518, (141, 151), [128, 143, 153, 173]),
                                 (1040, (134, 139), [128, 135, 140, 141])]:
        s = x[index]
        info = net.tokenizer(s, truncation=True, max_length=128, return_offsets_mapping=True)
        stop = info["offset_mapping"][-2][1]
        prefixes = [s[:stop], s[:cuts[0]], s[:cuts[1]], s]
        if y[index] != 1 or net.lengths(prefixes) != lengths:
            raise ValueError("The two case studies require the original seed-42 split and tokenizer.")
        values = net.scores(prefixes, 256)
        for value, key in [(values[0], MAIN), (values[-1], "rbt256")]:
            if abs(value-scores[key][index]) > 1e-5:
                raise ValueError("Scores and checkpoint disagree. Run study.py on this checkpoint.")
        print("index", index, "label", y[index], "tokens / negative score",
              [(n, round(v, 6)) for n, v in zip(lengths, values)])


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=Path("output/study_rows.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/grouped/test.parquet"))
    parser.add_argument("--probe", action="store_true", help="Also evaluate two prefix sequences")
    args = parser.parse_args()
    test = pq.read_table(args.test, columns=["text", "label"]).to_pydict()
    x, y = test["text"], test["label"]
    with args.rows.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if [(int(r["index"]), int(r["label"])) for r in rows] != list(enumerate(y)):
        raise ValueError("Row order or labels differ from the test file.")
    scores = {k: [float(r[k]) for r in rows] for k in (LR, NB, "rbt64", MAIN, "rbt256")}
    pred = {k: [int(p < .5) for p in values] for k, values in scores.items()}
    for a, b in [(NB, LR), (LR, MAIN), ("rbt64", MAIN), (MAIN, "rbt256")]:
        stats = paired_counts(y, pred[a], pred[b])
        print(a, "->", b, "negative / positive (fixed, broken, net)", stats,
              "total net", sum(row[2] for row in stats))
    for k in [500, 954, 1018]:
        if len(y) >= k:
            print(k, "shared / LR only / RBT3 only (selected, negative)",
                  overlap(y, scores[LR], scores[MAIN], k))
    intervals(x, y, pred)
    if args.probe:
        probe(x, y, scores)


if __name__ == "__main__":
    main()
