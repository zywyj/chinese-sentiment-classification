# 基于预训练语言模型的中文文本分类系统

中文情感二分类任务，使用 HuggingFace `transformers` 对中文预训练模型  
`hfl/rbt3` 进行微调，CPU 即可训练。

## 项目简介

- 任务：中文情感分类（负面 / 正面），数据集 ChnSentiCorp（约1.9万条）
- 方法：预训练语言模型 + 全连接分类头，微调（fine-tuning）
- 框架：PyTorch + Transformers + Datasets + scikit-learn

## 环境依赖与安装

```bash
# CPU 版 PyTorch（务必用这个源）
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 其余依赖
pip install -r requirements.txt
```

## 数据与模型准备

运行下载脚本，自动把模型（hfl/rbt3）和数据集（ChnSentiCorp）下载到本地：

```bash
python download.py
```

## 运行教程

```bash
python train.py   # 训练，自动保存最优模型到 output/
python eval.py    # 评估，输出准确率、F1、混淆矩阵、bad case
```

## 目录结构

```
chinese-sentiment-classification/
├── train.py            # 训练脚本（含本组超参数选型与训练摘要导出）
├── eval.py             # 评估脚本（含评估结果持久化）
├── download.py         # 下载模型与数据（国内镜像 + 权重格式兼容）
├── requirements.txt    # 依赖
├── models/rbt3/        # 模型权重（download.py 生成，不入库）
├── data/               # 数据集（download.py 生成，不入库）
├── output/             # 训练产物（运行后生成，不入库）
│   ├── train_summary.json  # 训练配置与指标（train.py 生成）
│   └── eval_result.txt     # 评估结果文本（eval.py 生成）
└── README.md
```

## 本组设计与改进说明

小组：王艳杰（队长，负责算法与训练）、张依（负责数据预处理、评估与仓库维护）。  
在课程提供的训练框架基础上，本组完成的定制化工作包括：

1. **模型与超参数选型**：选用轻量级中文 RoBERTa-tiny（`hfl/rbt3`）以适应纯 CPU 环境；  
   经调参确定 `EPOCHS=3、LR=2e-5、BATCH=32、MAX_LEN=128`，并在配置区注明选型理由。
2. **下载兼容性改进**：`download.py` 改用 hf-mirror 国内镜像，并加入新版 PyTorch 对旧版  
   `pytorch_model.bin` 权重的加载兼容转换，保证环境可复现。
3. **实验结果持久化**：`train.py` 新增训练配置与测试指标导出（`output/train_summary.json`），  
   `eval.py` 新增准确率、F1、分类报告与混淆矩阵的文本导出（`output/eval_result.txt`），  
   便于报告撰写与结果核对。
4. **错误样本分析**：`eval.py` 按置信度排序输出高置信度误判样本，用于分析数据集标注噪声。

## 实验结果

在 ChnSentiCorp 测试集（1200 条样本）上的最终评估结果：

| 指标           | 数值     |
| ------------ | ------ |
| 准确率 Accuracy | 89.67% |
| 宏平均 F1       | 89.67% |

混淆矩阵（行 = 真实类别，列 = 预测类别）：

|      | 预测负面 | 预测正面 | 合计  |
| ---- | ---- | ---- | --- |
| 真实负面 | 543  | 64   | 607 |
| 真实正面 | 60   | 533  | 593 |

- 负面类别：精确率 0.9005、召回率 0.8946、F1 值 0.8975
- 各轮验证集准确率：第 1 轮 88.67% → 第 2 轮 89.67%（最优）→ 第 3 轮 89.58%
- 错误样本分析表明，部分误判源于数据集标注噪声（如含否定词的正面评价），模型对两个类别的分类性能较均衡。

> 复现方式：按上方步骤依次运行 `download.py`、`train.py`、`eval.py` 后，终端会打印上述完整指标、分类报告与 bad case 样例。

## 使用说明

- 修改任务：改 `train.py` 顶部 `DATA_FILES`、`NUM_LABELS`、`LABEL_NAMES`
- 修改模型：改 `MODEL_NAME`（如换成 `hfl/rbt6`、`bert-base-chinese`）
- 调整训练：改 `EPOCHS`、`LR`、`BATCH`、`MAX_LEN`
