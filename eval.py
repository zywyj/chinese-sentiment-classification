# -*- coding: utf-8 -*-
"""
测试集评估：准确率、宏平均 F1、混淆矩阵、分类报告、bad case 分析。

运行方式：
    python eval.py

前提：已运行 train.py，且 ./output 目录下保存了模型。

本组实现说明（王艳杰、张依）：
在课程提供的评估框架基础上，补充了评估结果持久化功能——
将准确率、F1、分类报告与混淆矩阵导出为文本文件，便于撰写实验报告与结果核对。
"""
import os

# 项目根目录（脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ===================== 配置区 =====================
MODEL_DIR = os.path.join(BASE_DIR, "output")   # 训练好的模型目录
DATA_FILES = {"test": os.path.join(BASE_DIR, "data", "test.parquet")}
TEXT_COL = "text"
LABEL_COL = "label"
LABEL_NAMES = ["负面", "正面"]
MAX_LEN = 128
BATCH = 64
TOP_BAD = 10                            # 输出多少个分类错误的样本
# =================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_batch(model, tokenizer, texts):
    """分批预测，返回预测标签和概率。"""
    model.eval()
    all_preds, all_probs = [], []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            batch = texts[i : i + BATCH]
            enc = tokenizer(
                batch, truncation=True, padding="max_length",
                max_length=MAX_LEN, return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            all_preds.append(probs.argmax(dim=-1).cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_preds), np.concatenate(all_probs)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)

    ds = load_dataset("parquet", data_files=DATA_FILES)

    texts = ds["test"][TEXT_COL]
    labels = [int(x) for x in ds["test"][LABEL_COL]]

    preds, probs = predict_batch(model, tokenizer, texts)

    # 指标
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    print("=" * 50)
    print(f"测试集样本数：{len(labels)}")
    print(f"准确率 Accuracy：{acc:.4f}")
    print(f"宏平均 F1：{macro_f1:.4f}")
    print("=" * 50)

    # 混淆矩阵
    cm = confusion_matrix(labels, preds)
    print("\n混淆矩阵（行=真实，列=预测）：")
    header = "         " + "".join(f"{n:>6}" for n in LABEL_NAMES)
    print(header)
    for i, row in enumerate(cm):
        print(f"{LABEL_NAMES[i]:>6}  " + "".join(f"{v:>6}" for v in row))

    # 分类报告
    print("\n分类报告：")
    print(
        classification_report(
            labels, preds, target_names=LABEL_NAMES, digits=4
        )
    )

    # bad case：找出预测错误的样本，按置信度从高到低排序
    texts = np.array(texts)
    labels = np.array(labels)
    wrong = preds != labels
    wrong_idx = np.where(wrong)[0]
    if len(wrong_idx) > 0:
        wrong_conf = probs[wrong_idx].max(axis=-1)
        order = np.argsort(-wrong_conf)[:TOP_BAD]
        print(f"\n预测最自信却出错的 {min(TOP_BAD, len(wrong_idx))} 个样本：")
        for rank, o in enumerate(order, 1):
            idx = wrong_idx[o]
            print(
                f"\n[{rank}] 真实={LABEL_NAMES[labels[idx]]}  预测="
                f"{LABEL_NAMES[preds[idx]]}（置信度 {wrong_conf[o]:.3f}）"
            )
            print(f"    文本：{texts[idx][:80]}")
    else:
        print("\n测试集全部预测正确！")

    # 本组新增：把完整评估结果导出为文本文件，便于报告引用与复现核对
    result_text = (
        f"测试集样本数：{len(labels)}\n"
        f"准确率 Accuracy：{acc:.4f}\n"
        f"宏平均 F1：{macro_f1:.4f}\n\n"
        "混淆矩阵（行=真实，列=预测）：\n"
        + header + "\n"
        + "\n".join(
            f"{LABEL_NAMES[i]:>6}  " + "".join(f"{v:>6}" for v in row)
            for i, row in enumerate(cm)
        )
        + "\n\n分类报告：\n"
        + classification_report(labels, preds, target_names=LABEL_NAMES, digits=4)
    )
    result_path = os.path.join(MODEL_DIR, "eval_result.txt")
    with open(result_path, "w", encoding="utf-8") as f:
        f.write(result_text)
    print(f"评估结果已保存到 {result_path}")

    print("\n评估完成。")


if __name__ == "__main__":
    main()
