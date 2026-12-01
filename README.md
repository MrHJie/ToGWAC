# ToGWAC

ToGWAC（Topic-Gated Window Aggregation Classifier）识别工业监控专利中用于监测或控制的无线通信功能。输入为每个 DOCDB 专利族一件代表申请的英文标题和摘要，输出为该族的正类概率及二元判定。此目录提供 ToGWAC 的训练、验证、测试及四种结构对照的参考实现。

## 安装

使用 Python 3.10 或更高版本，在本目录运行以下命令。

```bash
python -m pip install -r requirements.txt
```

## 输入

复制 `families.template.csv` 到本地工作目录，另存为 `families.csv`，按下表填写。每个专利族只出现一次。训练、验证和测试集各自均需包含正例和负例。

| CSV 字段 | 内容 |
| --- | --- |
| docdb_family_id | 唯一专利族标识 |
| split | train、val 或 test |
| title | 代表申请的英文标题 |
| abstract | 代表申请的英文摘要。标题与摘要至少填写一项 |
| label | 1 表示发明明确使用无线链路完成监测或控制，0 表示其他情形 |

## 训练与评测

```bash
python wireless_function.py --data /path/to/families.csv --out runs/full --variant full
```

将 `/path/to/families.csv` 换成本地文件路径。每次运行使用单独的空输出目录。程序默认从 Hugging Face 加载 `answerdotai/ModernBERT-base`，也可通过 `--backbone /path/to/model --offline` 使用本地权重。

`--variant` 可选 `full`（完整模型）、`no-topic`（移除主题门控）、`single`（仅编码单句）、`concat`（拼接主题向量）和 `document`（整篇文本作为单个窗口）。运行 `python wireless_function.py --help` 可查看全部参数。

程序在训练集上建立词表并训练主题模型，在验证集上按宏平均 F1 选取检查点和分类阈值，最后在测试集上逐族预测。`metrics.json` 记录运行参数、验证轨迹、测试指标与混淆计数，指标取值为 0 至 1。`predictions.csv` 保存逐族标签、概率和预测，`best.pt` 保存最佳权重，使用主题特征的配置还会生成 `topics.joblib`。
