# 基于预训练语言模型的中文文本分类系统

输入一条中文评论，系统输出负面和正面两个得分。标签 0 表示负面，1 表示正面。可调节负面判定阈值，也可以批量导出结果。数据来自 [ChnSentiCorp](https://huggingface.co/datasets/ndiy/ChnSentiCorp)，预训练模型为 [hfl/rbt3](https://huggingface.co/hfl/rbt3)。

## 相同原文出现在不同集合时，如何评估？

原训练集有 19,146 条，评估集有 1,200 条，其中 325 条能在训练集中找到完全相同的原文。原实验每轮都用这批数据选模型。第二轮 checkpoint-1198 判对 1,076 条，准确率 **89.67%**，宏平均 F1 为 0.896659。混淆矩阵按真实类别分行、预测类别分列。

| 原评估集 | 预测负面 | 预测正面 |
| --- | ---: | ---: |
| 真实负面 | 543 | 64 |
| 真实正面 | 60 | 533 |

补充实验将两份文件合并，按原文分组，用种子 42 打乱组，再按目标比例分配。训练、验证、测试分别有 16,276、2,035、2,035 条，两两检查均有 0 条相同原文。保留了 30 组同文异标记录。分组能避免完全相同的字符串跨集合，仍可能存在近义改写。

| 新划分的测试集 | 准确率 | 宏平均 F1 | 负面召回率 |
| --- | ---: | ---: | ---: |
| 字符 TF-IDF + 逻辑回归 | 84.77% | 0.8476 | 86.12% |
| 字符 TF-IDF + 多项式朴素贝叶斯 | 82.85% | 0.8283 | 82.35% |

两种基线使用同样的 2 至 5 字符片段，仅用训练集拟合词表和权重。逻辑回归多判对 39 条。原 RBT3 与这两行的评估数据不同，不能用 89.67% 减去表中数字来衡量模型提升。新版 RBT3 已用小样本验证训练和保存流程，完整分组训练尚未执行。[查看汇总结果](results.json)。

## 复现实验

从项目根目录运行。实测环境为 Python 3.13、PyTorch 2.16 CPU、Transformers 5.27.1、scikit-learn 1.10.0。首次下载需联网。已有本地数据和权重时可以跳过下载。

~~~bash
python -m pip install -r requirements.txt
python -m unittest -v test_project
python download.py --data-only
python split_data.py --seed 42
python baselines.py
~~~

完整版下载会补齐模型。训练默认使用验证集准确率选轮次，保存到新目录，最后单独评估测试集。重复实验时请用 --output-dir 指定空目录。

~~~bash
python download.py
python train.py
python eval.py --checkpoint output/grouped/best --output-json output/test_metrics.json
python predict.py --checkpoint output/grouped/best --text "房间干净，服务很周到"
python predict.py --checkpoint output/grouped/best --input-csv examples.csv --output-csv output/predictions.csv
~~~

批量文件用 UTF-8 编码，表头需包含 text。若负面得分大于等于阈值，预测为负面。默认阈值为 0.5。可在验证集上考察 --threshold 0.4 等设置，确定后再运行测试。导出的逐条 CSV 含原文，仅供本地分析。

## 核对原报告

已有当时的第二轮检查点时，可按下列命令复评。旧输出根目录未必对应第二轮。重新训练受初始化、依赖版本等影响，结果可能不同。

~~~bash
python eval.py --checkpoint output/checkpoint-1198 --data-file data/test.parquet --output-json output/round2.json
~~~

要按原划分重新训练，可运行 `python train.py --data-dir data --eval-split test --output-dir output/original`。此时 test 参与选轮，结果只能作为选模评估记录。

## 目录及文件

- download.py 准备 data/ 和 models/rbt3/。split_data.py 在 data/grouped/ 生成三份数据及切分记录。
- baselines.py 输出 output/baselines.json。train.py 保存每轮检查点、最佳模型及 run_manifest.json。
- eval.py 和 metrics.py 计算分类指标。predict.py 处理单条和批量预测。
- test_project.py 检查混淆矩阵对应的指标、阈值边界与分组规则。results.json 仅保存汇总值。

补充实验脚本、代码整理与结果核对使用了 OpenAI Codex 辅助。公开文件不包含评论原文数据集、个人报告或模型权重。
