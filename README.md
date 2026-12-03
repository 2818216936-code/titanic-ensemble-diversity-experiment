# 集成学习多样性实验

本目录包含泰坦尼克号生存预测的完整实验代码、数据、指标表和报告。

## 实验内容

- 对照组：单棵 CART 决策树。
- 实验组 1：25 棵树使用相同训练数据和特征，仅改变随机种子；用于构造低多样性投票。
- 实验组 2：25 棵树分别使用自助采样样本和 `sqrt` 个随机特征，再进行多数投票。
- 主要评价：5 折重复 10 次的重复分层交叉验证，共 50 个折外评估结果。
- 补充评价：固定 75%/25% 分层留出集，用于混淆矩阵、ROC 曲线和树间分歧率展示。

## 运行

在本目录下执行：

```powershell
..\.venv\Scripts\python.exe .\titanic_diversity_experiment.py
```

所有结果会重新写入 `outputs/`。脚本固定随机种子 `2026`，可复现本文报告中的数值。

## 文件说明

- `data/titanic.csv`：seaborn 提供的泰坦尼克号数据集副本。
- `titanic_diversity_experiment.py`：数据预处理、三组模型、交叉验证、多样性统计和绘图代码。
- `outputs/cv_metric_summary.csv`：50 个折的指标均值和标准差。
- `outputs/cv_fold_metrics.csv`：每个折、每个模型的完整指标。
- `outputs/diversity_diagnostics.csv`：树间分歧率、成员平均准确率和集成增益。
- `outputs/holdout_metrics.csv`：固定测试集上的指标。
- `outputs/fig1_cv_metric_distributions.png` 至 `fig4_holdout_tree_diversity.png`：报告图表。
- `outputs/results.json`：汇总结果。
- `集成学习多样性实验报告.docx`：可直接提交的实验报告。

## 环境

已使用 Python 3.12、scikit-learn 1.6.1、pandas 2.3.3、numpy 2.5.5 和 matplotlib 3.11.2 完成验证。
