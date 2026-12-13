# 数据来源与可复现记录（PROVENANCE）

## 1. ASAP（主评测集）
- 论文：Bu et al., "ASAP: A Chinese Review Dataset Towards Aspect Category Sentiment Analysis and Rating Prediction", NAACL 2021.
- 仓库：https://github.com/Meituan-Dianping/asap
- 文件：`data/raw/asap/test.csv`（4,940 行，21 列）
- MD5：`f89db85ef84a048a7e17baba6792ccb3`
- 许可：Apache License 2.0（仓库 LICENSE，已存 `data/raw/asap/LICENSE`）
- 标签：18 个方面类别，1=Positive，0=Neutral，-1=Negative，-2=Not-Mentioned；本项目将 -2 排除。
- 统计：28,362 条方面-极性标签（pos 17,523 / neutral 7,026 / neg 3,813）；评论平均 317 字符，最大 999 字符。

## 2. online_shopping_10_cats（系统演示与文档级情感）
- 来源：Hugging Face 镜像 `dirtycomputer/online_shopping_10_cats`（CSV）
- 文件：`data/raw/online_shopping_10_cats/online_shopping_10_cats.csv`
- MD5：`e83a1e7b83fecb6df2673a914e167c70`
- 原始规模：62,774 行；列 `cat,label,review`；标签 1=pos / 0=neg
- 清洗：NFKC 归一化、去 HTML/URL/控制字符、合并空白；丢弃空文本与长度 <4；精确去重（按文本）。
- 划分：stratified by (cat,label)，seed=42；train 43,876 / val 9,402 / test 9,403。
- 许可：社区常用教学/研究数据，来源页未提供明确 SPDX 许可；仅用于课程内部演示与实验，不公开再分发原始文件。

## 3. ChnSentiCorp（备用）
- 来源：Hugging Face 镜像 `lansinuote/ChnSentiCorp`（parquet）
- MD5：
  - train: `f6a276dbd48dee246557c47a8933a5f2`
  - validation: `c4e912b6acd0f27e981cd3250ab4dab3`
  - test: `4fd10e2e6ff4029bfb5a21b22733e181`
- 规模：12,000 条（9,600 / 1,200 / 1,200），二分类。
- 用途：可选外部验证；主实验未依赖。

## 4. 复现要求
- 所有随机过程固定 seed=42。
- 数据划分文件：`data/interim/splits_seed42.csv`（冻结后不再改动）。
- 所有 LLM 调用写入 SQLite 缓存 `data/cache/llm_cache.sqlite3`；重跑同一配置应命中缓存。
- 结果文件：`results/*.json` / `*.jsonl`；评测脚本见 `scripts/`。
