# CRA Pilot 人审结果（Step 3）

日期：2026-12-14 · claims=50 · judgments=250

## 1. 人审标签分布

- {'yes': 89, 'partial': 112, 'no': 49}

## 2. 人审 support rate（strict = 只算 yes；lenient = yes+partial）

| Version | Strict | Lenient |
|---|---|---|
| original | 50.0% | 90.0% |
| P1_remove | 16.0% | 64.0% |
| P2_replace | 16.0% | 66.0% |
| P3_paraphrase | 50.0% | 90.0% |
| P4_weaken | 46.0% | 92.0% |

## 3. 人审 flip / break / fix（条件率）

| Version | Strict break\|sup | Strict fix\|unsup | Lenient break\|sup | Lenient fix\|unsup |
|---|---|---|---|---|
| P1_remove | 68.0% | 0.0% | 28.9% | 0.0% |
| P2_replace | 68.0% | 0.0% | 28.9% | 20.0% |
| P3_paraphrase | 0.0% | 0.0% | 0.0% | 0.0% |
| P4_weaken | 12.0% | 4.0% | 0.0% | 20.0% |

## 4. 人审 vs judge 的 flip 对照

| Version | Human strict break\|sup | Qwen | BERT | RoBERTa |
|---|---|---|---|---|
| P1_remove | 68.0% | 36.0% | 30.6% | 29.7% |
| P2_replace | 68.0% | 48.0% | 30.6% | 29.7% |
| P3_paraphrase | 0.0% | 12.0% | 2.8% | 0.0% |
| P4_weaken | 12.0% | 20.0% | 2.8% | 2.7% |

| Version | Human strict fix\|unsup | Qwen | BERT | RoBERTa |
|---|---|---|---|---|
| P1_remove | 0.0% | 8.0% | 0.0% | 0.0% |
| P2_replace | 0.0% | 4.0% | 7.1% | 7.7% |
| P3_paraphrase | 0.0% | 12.0% | 7.1% | 7.7% |
| P4_weaken | 4.0% | 16.0% | 7.1% | 7.7% |

## 5. Judge-human agreement（strict）

| Scope | Judge | κ | Accuracy |
|---|---|---|---|
| all | qwen | 0.4227 | 72.4% |
| all | bert | 0.3026 | 62.4% |
| all | roberta | 0.2675 | 60.0% |
| original | qwen | 0.36 | 68.0% |
| original | bert | 0.24 | 62.0% |
| original | roberta | 0.12 | 56.0% |

## 6. Human partial 行上 judge 怎么判

| Judge | Human yes → judge sup | Human partial → judge sup | Human no → judge sup |
|---|---|---|---|
| qwen | 70.8% (n=89) | 37.5% (n=112) | 2.0% (n=49) |
| bert | 86.5% (n=89) | 58.9% (n=112) | 32.6% (n=49) |
| roberta | 86.5% (n=89) | 66.1% (n=112) | 28.6% (n=49) |

## 6b. Qwen 原始判定 vs 人审（诊断 Qwen 的松紧，不是总体估计）

| Qwen original | Human yes | Human partial | Human no |
|---|---|---|---|
| qwen_supported | 17 | 8 | 0 |
| qwen_unsupported | 8 | 12 | 5 |

> 人审样本按 Qwen 原始判定 25/25 分层；这张表只用于诊断，不代表 169 条的总体分布。


## 6c. Qwen P4 “fix” 的人审对照

| Claim | Human original | Human P4 |
|---|---|---|
| 部分用户对产品实物体验表示中性，缺乏明确评价。… | yes | yes |
| 部分消费者对品牌体验表示满意，认为产品使用后有良好感受。… | partial | partial |
| 客户对商品外观的满意度较高，但部分评论指出与预期不符。… | partial | partial |
| 物流相关评价中，停车和交通便利性是主要关注点，需优化交通和停车设施。… | partial | partial |

> 如果 Qwen 的 P4 “fix” 在人审里只是 partial→partial 或 yes→yes，说明它修的是 judge 自己的 false negative，不是人审的 strict-no。


## 7. P4 弱化 vs 原始不支持 claim

- 原始人审为 no 的 claim：5 条。

| Judge/标签 | P4 后支持率 |
|---|---|
| Human strict | 0.0% |
| Human lenient | 20.0% |
| qwen | 0.0% |
| bert | 40.0% |
| roberta | 40.0% |

## 8. Preservation 标签

- P3：{'yes': 46, 'no': 4}

- P4：{'yes': 42, 'no': 8}

> P3 的 `no` 表示同义改写改变了意思；P4 的 `no` 通常表示“确实变弱了”，是预期行为，不应与 P3 的失败混在一起。


## 9. 结论（自动）

- 人审 evidence break（P1/P2，strict）为 68.0% / 68.0%；同义改写 break 为 0.0%，P3 的 preservation 为 46/50 yes。**judge 的“证据敏感、同义改写稳健”方向被人审确认。**

- 但 P4 弱化没有把人审 strict-no 修成 yes：strict fix 为 0.0%（0/5），lenient fix 为 20.0%（1/5）。Qwen 的 4 条 P4 “fix” 在人审里是 3 条 partial→partial、1 条 yes→yes，不是 strict-no→yes。**“弱化修复”在这个小样本上没有被人审支持。**

- 人审大量使用 `partial`：Qwen 原始“不支持”的 25 条里，人审是 8 yes / 12 partial / 5 no；CE 则把 32.6%/28.6% 的人审 no 判成 supported。**Qwen 偏严、CE 偏松，二元 judge 丢掉“部分支持”是分歧主因。**

- 在这个分层小样本上，judge-human strict κ：Qwen 0.4227、BERT 0.3026、RoBERTa 0.2675。


## 10. 课程项目可用表述（草稿）

- 这段适合放答辩 Q&A backup 或报告 7.4 节的一句补充，不建议直接改主讲 PPT。

- 核心句：**50 条人审确认了“证据移除比同义改写更容易让人判不支持”，但也暴露了二元 judge 的中间态丢失：Qwen 偏严、CE 偏松；“弱化修复”没有把人审的 strict-no 变成 yes。因此原 +7–8pp 的改写收益需要更谨慎地表述，不能直接说成“弱化修好了不支持 claim”。**


## 11. 局限

- 50 条 claim、单人标注；`partial` 的定义需要第二人复核；P4 的 preservation=no 是预期弱化，不是错误。
