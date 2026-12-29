# 基于预训练语言模型的中文文本分类系统

输入一条中文评论，判断整体情感是负面（0）还是正面（1）。本项目用 [hfl/rbt3](https://huggingface.co/hfl/rbt3) 微调二分类器，并与字符 TF-IDF 逻辑回归、多项式朴素贝叶斯比较。支持单句和 CSV 批量预测。

## 实验结果

本次从预训练权重重新微调 3 轮，共 1,527 步。按验证准确率选第 3 轮（第 1527 步）。测试时固定负面阈值 0.50，三种方法使用相同的 16,276 条训练记录和 2,035 条测试记录。[results.json](results.json) 保存本次实验的完整汇总。

| 方法 | 测试判对数 | 准确率 | 宏平均 F1 | 负面召回率 |
|---|---:|---:|---:|---:|
| RBT3 | 1757 | 86.34% | 0.8631 | 84.49% |
| 逻辑回归 | 1725 | 84.77% | 0.8476 | 86.12% |
| 朴素贝叶斯 | 1686 | 82.85% | 0.8283 | 82.35% |

| 原标签 | 预测为负面 | 预测为正面 | 合计 |
|---|---:|---:|---:|
| 负面 | 828 | 152 | 980 |
| 正面 | 126 | 929 | 1055 |
| 合计 | 954 | 1081 | 2035 |

RBT3 筛出 954 条，其中真正标为负面的有 828 条，负面精确率为 86.79%。如果客服只看筛出的评论，会漏掉 152 条差评。逐条对照逻辑回归，只有 RBT3 判对的有 133 条，只有逻辑回归判对的有 101 条。两者相抵，RBT3 比逻辑回归多判对 32 条，准确率相差 1.57 个百分点。

逐类核对，RBT3 少误报 48 条正面评论（174 降至 126），却多漏掉 16 条负面评论（136 增至 152）。若只看负面召回率，逻辑回归更高。假设误报一次的成本为 1，漏报一次的成本为 x，则两者的错误成本分别为 126 + 152x 和 174 + 136x。本次测试中 x = 3 时两者相等。实际选型还要核实业务成本。

### 如何选检查点

| 轮次 | 步数 | 验证判对数 | 验证准确率 | 宏平均 F1 | 验证损失 |
|---|---:|---:|---:|---:|---:|
| 1 | 509 | 1683 | 82.70% | 0.8264 | 0.4034 |
| 2 | 1018 | 1690 | 83.05% | 0.8295 | 0.3995 |
| 3 | 1527 | 1707 | 83.88% | 0.8383 | 0.3918 |

验证集也有 2,035 条，负面记录有 1,002 条。下表只展示验证集的筛查成本。降低阈值会扩大送审范围。判定规则为负面得分大于等于阈值时判为负面。

| 负面阈值 | 送审 | 找回负面 | 漏判负面 | 误报正面 | 负面召回率 |
|---|---:|---:|---:|---:|---:|
| 0.40 | 980 | 831 | 171 | 149 | 82.93% |
| 0.50 | 922 | 798 | 204 | 124 | 79.64% |
| 0.60 | 875 | 768 | 234 | 107 | 76.65% |

### 为什么重新分组

[ndiy/ChnSentiCorp](https://huggingface.co/datasets/ndiy/ChnSentiCorp) 的原始评估文件中有 325 条记录的原文也在训练文件中。旧实验还使用这 1,200 条记录选择轮次，原先的 89.67% 只能描述选模表现。两次实验的训练样本和评估样本都不同，不能相减后当作改进幅度。

合并原始文件得到 20,346 条记录。按原文精确分组，固定种子 42 打乱组的顺序，每次把整组交给相对于目标容量最空的集合。按约 8∶1∶1 得到训练、验证、测试三份，任意两份原文交集为空。存在相反标签的 30 组原文均保留。测试集有 2 组此类记录。

原文不同也可能产生相同词元编号。测试集有 400 条被截断，有 2 条与训练集的输入编号相同，取消截断后仍重合。仅统计未匹配的 2,033 条时，RBT3 准确率为 86.33%。主表保留全部 2,035 条。这是一次固定划分的结果，尚未验证其他来源的评论。

## 环境与复现

建议在独立虚拟环境中执行。以下命令均从仓库根目录运行。首次下载需要联网，本地训练和推理读取已下载的文件。使用 Python 3.11 以上并选择支持对应版本的 PyTorch。实测 Windows、Python 3.13.14、CPU，torch 2.16.0+cpu、transformers 5.27.1、datasets 5.2.0、accelerate 1.16.0、scikit-learn 1.10.0、pyarrow 27.0.0、numpy 2.5.5、huggingface-hub 2.8.0。硬件和依赖版本不同可能影响结果。

~~~bash
python -m pip install -r requirements.txt
python -m unittest -v test_project
python download.py
python split_data.py --seed 42
python baselines.py --output-csv output/baselines.csv
python train.py
python eval.py --checkpoint output/grouped/best --data-file data/grouped/validation.parquet --output-csv output/grouped/validation.csv --output-json output/grouped/validation.json
python eval.py --checkpoint output/grouped/best --data-file data/grouped/test.parquet --output-csv output/grouped/test.csv --output-json output/grouped/test.json
python compare.py
python demo.py
~~~

双击打开 output/demo.html，即可离线切换测试模型、检查同文异标样本和比较验证集阈值。该页读取本次保存的结果，含一条本地示例原文，请勿上传网页。演示案例对应默认的种子 42 和原始文件顺序。

每次训练请使用空的输出目录，已有实验需先另存。若用自定义路径，后续评估与比较的目录也要相应指定。两个基线均从训练文本拟合 2 至 5 字符的 TF-IDF，最小文档频数为 2，最多 100,000 个特征。RBT3 输入上限 128 个词元，批量 32，学习率 2e-5，权重衰减 0.01，预热比例 10%。

### 使用微调后的模型

~~~bash
python predict.py --checkpoint output/grouped/best --text "前台很耐心，可惜夜里隔音太差了。"
python predict.py --checkpoint output/grouped/best --input-csv examples.csv --output-csv output/predictions.csv
~~~

批量输入文件使用 UTF-8 编码，包含 text 列。输出给出正负面得分和类别。可用 --threshold 调整负面判定阈值。模型只做整条评论二分类，不能分别评价每个方面。复现上表应保持默认阈值。

## 文件说明

| 文件或目录 | 作用 |
|---|---|
| download.py、split_data.py | 下载输入，按相同原文分组并保存划分记录 |
| baselines.py、train.py | 拟合两种基线，按验证准确率保存 RBT3 |
| eval.py、metrics.py、predict.py | 评估、指标计算和推理 |
| compare.py | 核对文件行序、阈值、检查点、输入重合和配对结果 |
| demo.py | 使用本地实验结果生成离线演示页 |
| test_project.py | 检查分组、冲突标签、边界值及公开指标 |
| requirements.txt、results.json | 依赖列表和已发布的汇总结果 |
| data/grouped/、models/rbt3/ | 本地划分和原始模型 |
| output/grouped/、output/comparison.json | 本地检查点、逐条预测和复算汇总 |

可将 output/comparison.json 与根目录的 results.json 对照。仓库不分发原始评论、逐条预测或模型权重。课程项目使用了大模型辅助编程、实验复核及文档整理。
