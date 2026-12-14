# 3-class Partial-Aware Judge：B 外部测试

训练：第一批 50 条人审（A，250 行）· 测试：第二批 50 条人审（B，250 行）· A/B claim 零重叠

| Judge | 3-class acc | QWK | partial R | strict κ | lenient κ |
|---|---|---|---|---|---|
| 3C RoBERTa (A→B) | 0.600 | 0.5342 | 60.2% | 0.3040 | 0.6708 |
| qwen binary | 0.576 | 0.6066 | 0.0% | 0.6014 | 0.3930 |
| bert binary | 0.460 | 0.2557 | 0.0% | 0.0968 | 0.3464 |
| roberta binary | 0.484 | 0.2922 | 0.0% | 0.0900 | 0.4369 |

Bootstrap（按 claim 重采样 1000 次）：QWK 95% CI [0.3729, 0.6795]；partial recall 95% CI [0.434, 0.7813]。

**局限**：B 是按 Qwen 判定分层抽的 29 支持 / 21 不支持，不是随机样本；这个外部测试只说明模型能迁移到另一批 claim，不代表总体泛化。