# C：真实硬负样本 verifier（B 外部测试）

训练：合成 train 12,799 + A 50 条人审真实 pairs（strict 245 / lenient 460，human no 权重 2.5）；测试：B 50 条（零重叠）。

| Judge | strict κ | strict acc | lenient κ | lenient acc | P1 break | P3 break |
|---|---|---|---|---|---|---|
| qwen binary | 0.6014 | 80.0% | 0.393 | 70.4% | — | — |
| bert binary | 0.0968 | 53.6% | 0.3464 | 73.6% | — | — |
| roberta binary | 0.09 | 52.8% | 0.4369 | 79.2% | — | — |
| 3C RoBERTa (A→B) | 0.304 | 66.4% | 0.6708 | 88.0% | — | — |
| c_strict_bert | 0.1267 | 55.2% | 0.3347 | 72.8% | 36.8% | 5.3% |
| c_strict_roberta | 0.1423 | 56.0% | 0.4325 | 76.8% | 41.0% | 5.1% |
| c_lenient_bert | 0.1519 | 56.4% | 0.3523 | 74.0% | 38.5% | 5.1% |
| c_lenient_roberta | 0.1255 | 54.8% | 0.5075 | 81.2% | 33.3% | 0.0% |

**注**：C 的 strict/lenient 是两个分开训练的模型；B 是外部测试，未参与训练。P1/P3 break 是模型自己判支持 → 扰动后判不支持的比例。