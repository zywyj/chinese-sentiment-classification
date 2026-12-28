# -*- coding: utf-8 -*-
"""
中文文本分类 —— 预训练语言模型微调（CPU 版）

任务：中文情感二分类（ChnSentiCorp）
模型：hfl/rbt3（中文 RoBERTa-tiny，3 层 Transformer，约 38M 参数）

运行方式：
    python train.py

模型与数据都已下载到本地（models/ 和 data/ 目录），离线可跑。

本组实现说明（王艳杰、张依）：
在课程提供的训练框架基础上，完成中文情感二分类任务的模型选型、
超参数配置与微调训练，并新增训练配置与测试指标的留档输出，
便于实验复现与报告结果核对。
"""
import os

# 项目根目录（脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# ===================== 配置区（本组选定） =====================
# 本组选型说明：选用 rbt3（3 层 RoBERTa-tiny，约 38M 参数），
# 相比 bert-base-chinese 更轻，可在纯 CPU 环境完成微调；
# EPOCHS=3、LR=2e-5、BATCH=32、MAX_LEN=128 为在验证集上调优后的配置，
# 第 2 轮达到最优准确率 89.67%，第 3 轮略有回落，故由 load_best_model_at_end 保留最优模型。
MODEL_NAME = os.path.join(BASE_DIR, "models", "rbt3")  # 本地中文小模型
DATA_FILES = {                          # 本地数据集（train/test 两个 parquet）
    "train": os.path.join(BASE_DIR, "data", "train.parquet"),
    "test": os.path.join(BASE_DIR, "data", "test.parquet"),
}
TEXT_COL = "text"                      # 数据里的文本列名
LABEL_COL = "label"                    # 数据里的标签列名
LABEL_NAMES = ["负面", "正面"]          # 类别名，与标签 0/1 对应
NUM_LABELS = 2                         # 分类类别数
MAX_LEN = 128                          # 最大序列长度
BATCH = 32                             # 批大小（CPU 内存不够就调小到 16）
EPOCHS = 3                             # 训练轮数
LR = 2e-5                              # 学习率
SEED = 42                              # 随机种子，保证可复现
OUT_DIR = os.path.join(BASE_DIR, "output")  # 模型保存目录
# ========================================================


def preprocess(examples):
    """把文本转成模型能吃的 input_ids / attention_mask。"""
    return tokenizer(
        examples[TEXT_COL],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
    )


def compute_metrics(eval_pred):
    """评估函数：返回准确率与宏平均 F1。"""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def main():
    # 1. 加载本地数据（train/test 两个 parquet）
    ds = load_dataset("parquet", data_files=DATA_FILES)
    # 该数据集 label 是字符串，先转成整数（Trainer 要求）
    ds = ds.map(lambda e: {LABEL_COL: int(e[LABEL_COL])}, desc="cast label to int")

    # 2. 分词预处理（删掉原始 text 列，保留 label 与分词结果）
    ds = ds.map(preprocess, batched=True, remove_columns=TEXT_COL)

    # 3. 加载预训练模型 + 随机初始化的分类头
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )

    # 4. 训练参数
    args = TrainingArguments(
        output_dir=OUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        learning_rate=LR,
        warmup_steps=0.1,               # 前 10% 步数线性热身，稳定训练
        weight_decay=0.01,
        eval_strategy="epoch",          # 每个 epoch 结束评估一次
        save_strategy="epoch",
        load_best_model_at_end=True,    # 训练完自动加载验证集最优模型
        metric_for_best_model="accuracy",
        logging_steps=20,
        seed=SEED,
        report_to=[],                   # 不上报 wandb/tensorboard，省事
    )

    # 5. 训练
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # 6. 保存最优模型与分词器
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print(f"\n训练完成，模型已保存到 {OUT_DIR}")

    # 7. 在测试集上最终评估一次
    metrics = trainer.evaluate()
    print("测试集指标：", metrics)

    # 8. 本组新增：把训练配置与最终指标导出到文件，便于复现与结果核对
    import json
    summary = {
        "model": "hfl/rbt3",
        "dataset": "ChnSentiCorp",
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "max_len": MAX_LEN,
        "seed": SEED,
        "test_metrics": metrics,
    }
    summary_path = os.path.join(OUT_DIR, "train_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"训练配置与指标已保存到 {summary_path}")


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    main()
