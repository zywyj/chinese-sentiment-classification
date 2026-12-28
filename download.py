# -*- coding: utf-8 -*-
"""
一键下载模型（hfl/rbt3）和数据集（ChnSentiCorp）到本地。

运行方式：
    python download.py

模型和数据集走国内镜像 hf-mirror 下载，一次性完成后即可离线训练。

本组实现说明（王艳杰、张依）：
针对国内访问 HuggingFace 不稳定的问题，采用 hf-mirror 镜像直连下载，
并对新版 PyTorch(>=2.6) 无法加载旧格式权重的问题做了兼容转换，
保证后续训练与评估脚本可离线、可复现运行。
"""
import os
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
MIRROR = "https://hf-mirror.com"

# hfl/rbt3 模型需要的文件
MODEL_FILES = [
    "config.json",
    "pytorch_model.bin",
    "vocab.txt",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "added_tokens.json",
]

# ChnSentiCorp 数据集的 train/test 两个 parquet
DATA_FILES = {
    "train.parquet": "datasets/ndiy/ChnSentiCorp/resolve/main/data/train-00000-of-00001.parquet",
    "test.parquet": "datasets/ndiy/ChnSentiCorp/resolve/main/data/test-00000-of-00001.parquet",
}


def download(url, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"已存在，跳过 {os.path.basename(dst)}")
        return
    print(f"下载 {os.path.basename(dst)} ...")
    urllib.request.urlretrieve(url, dst)
    print(f"  完成（{os.path.getsize(dst)} 字节）")


def main():
    # 1. 下载模型
    for f in MODEL_FILES:
        download(
            f"{MIRROR}/hfl/rbt3/resolve/main/{f}",
            os.path.join(BASE, "models", "rbt3", f),
        )

    # 2. 下载数据
    for name, path in DATA_FILES.items():
        download(f"{MIRROR}/{path}", os.path.join(BASE, "data", name))

    # 3. 修复新版 PyTorch(>=2.6) 无法加载旧格式权重的问题
    bin_path = os.path.join(BASE, "models", "rbt3", "pytorch_model.bin")
    try:
        import torch
        state = torch.load(bin_path, map_location="cpu", weights_only=False)
        torch.save(state, bin_path)
        print("权重已转换为新版兼容格式")
    except Exception as e:
        print("权重格式转换跳过：", e)

    print("全部完成，可以运行 python train.py 了。")


if __name__ == "__main__":
    main()
