"""Create a deterministic group-aware split to reduce exact-text leakage.

All identical raw texts stay in one split. Conflicting labels are reported instead of
silently corrected, because they are a data-quality issue that should be discussed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List

import pyarrow as pa
import pyarrow.parquet as pq


def read_rows(input_dir: Path) -> List[Dict]:
    files = [input_dir / "train.parquet", input_dir / "test.parquet"]
    existing = [p for p in files if p.exists()]
    if len(existing) != 2:
        raise FileNotFoundError("expected train.parquet and test.parquet in " + str(input_dir))
    rows: List[Dict] = []
    for path in existing:
        rows.extend(pq.read_table(path, columns=["text", "label"]).to_pylist())
    return rows


def make_split(rows: List[Dict], seed: int) -> Dict[str, List[Dict]]:
    groups: Dict[str, List[Dict]] = {}
    for row in rows:
        text = str(row.get("text", ""))
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        groups.setdefault(key, []).append({"text": text, "label": int(row["label"])})
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = {"train": len(rows) * 0.8, "validation": len(rows) * 0.1, "test": len(rows) * 0.1}
    output = {"train": [], "validation": [], "test": []}
    for key in keys:
        name = min(output, key=lambda n: len(output[n]) / max(target[n], 1))
        output[name].extend(groups[key])
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/grouped"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.resolve() == args.input_dir.resolve():
        parser.error("Choose a different directory to preserve the source files")
    rows = read_rows(args.input_dir)
    split = make_split(rows, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in split.items():
        pq.write_table(pa.Table.from_pylist(values), args.output_dir / f"{name}.parquet")
    conflicts = sum(1 for values in _groups(rows).values() if len({int(v["label"]) for v in values}) > 1)
    manifest = {"seed": args.seed, "source_rows": len(rows), "sizes": {k: len(v) for k, v in split.items()}, "conflicting_text_groups": conflicts}
    (args.output_dir / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def _groups(rows: List[Dict]) -> Dict[str, List[Dict]]:
    result: Dict[str, List[Dict]] = {}
    for row in rows:
        key = hashlib.sha256(str(row.get("text", "")).encode("utf-8")).hexdigest()
        result.setdefault(key, []).append(row)
    return result


if __name__ == "__main__":
    main()
