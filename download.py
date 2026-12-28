"""Download local inputs. Never unpickle or rewrite downloaded model files here."""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    for name in ("train", "test"):
        dest = Path("data") / f"{name}.parquet"
        if dest.exists():
            continue
        source = hf_hub_download("ndiy/ChnSentiCorp", repo_type="dataset",
                                 filename=f"data/{name}-00000-of-00001.parquet")
        dest.parent.mkdir(exist_ok=True)
        temporary = dest.with_suffix(".part")
        temporary.write_bytes(Path(source).read_bytes())
        temporary.replace(dest)
    if not args.data_only:
        snapshot_download("hfl/rbt3", local_dir="models/rbt3",
                          allow_patterns=["*.json", "vocab.txt", "model.safetensors", "pytorch_model.bin"])


if __name__ == "__main__":
    main()
