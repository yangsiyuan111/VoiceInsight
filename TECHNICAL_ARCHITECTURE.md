# VoiceInsight 技术架构（TECHNICAL_ARCHITECTURE）

## 1. 技术栈

| 层 | 技术 | 说明 |
|----|------|------|
| 语言 | Python 3.10+ | 统一环境，`requirements.txt` 锁版本 |
| UI | Streamlit | 单页多 Tab：数据管理 / 分析 / 洞察 / 报告 |
| 数据处理 | Pandas | CSV 读取、清洗、统计 |
| 传统 ML | Scikit-learn | TF-IDF + LogisticRegression |
| 深度模型 | PyTorch + Hugging Face Transformers | bert-base-chinese 等微调 |
| LLM | OpenAI 兼容接口的任意大模型 API | Prompt 分类 + ABSA 抽取 |
| 可视化 | Plotly | 情感分布、方面统计、痛点图 |
| 存储 | SQLite | 清洗后数据、预测结果、LLM 响应缓存 |
| 配置与密钥 | python-dotenv + 环境变量 | **API Key 永不写入代码** |

## 2. 总体架构图（文字版）

```
用户上传 CSV
      │
      ▼
┌──────────────┐     ┌───────────────────────────────┐
│ 1. 数据管理   │────▶│ SQLite: reviews（清洗后评论）   │
│ 上传/清洗/去重 │     └───────────────────────────────┘
└──────────────┘                  │
                                  ▼
              ┌───────────────────────────────────────┐
              │ 2. NLP 智能分析（可插拔后端）            │
              │  ┌─────────────┐ ┌──────┐ ┌────────┐  │
              │  │A TF-IDF+LR  │ │B BERT│ │C LLM   │  │
              │  └─────────────┘ └──────┘ └────────┘  │
              │        统一输出: {review_id, sentiment, │
              │                  aspects:[{aspect,     │
              │                  polarity, evidence}]} │
              └───────────────────────────────────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                           ▼
        ┌──────────────────┐        ┌──────────────────┐
        │ 3. 数据洞察       │        │ 4. AI 分析报告    │
        │ Plotly 统计可视化 │        │ LLM 汇总 + 证据   │
        └──────────────────┘        │ 引用（review_id） │
                                    └──────────────────┘
```

## 3. 各 NLP 任务之间的关系

```
文档级情感分类（A/B/C 三种方法同台对比）
        │  只给整条评论打极性：pos/neg/neutral
        │
        └──▶ 局限：一条评论"物流快但质量差"只会得到一个标签
                    │
                    ▼
ABSA 方面级分析（建立在分类能力之上）
        1) 维度识别：这条评论提到了哪些方面（质量/物流/价格/服务/外观）
        2) 观点对应：每个方面各自的极性
        3) 证据抽取：支撑判断的最短文本片段
```

- 情感分类是 ABSA 的能力子问题（ABSA 中每个 (方面, 观点) 对本质是一次局部情感判断）。
- 三种分类方法在**同一测试集、同一指标、同一随机种子**下对比，保证公平。
- ABSA 的评测以人工标注的小规模基准为准（见 RESEARCH_DESIGN.md 第 5 节）。
- AI 报告**只消费**结构化结果，不自行下结论，保证报告可追溯到数据。

## 4. 数据库设计（SQLite）

```sql
-- 原始与清洗后的评论
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id TEXT DEFAULT '',
    text TEXT NOT NULL,
    text_clean TEXT DEFAULT '',
    label_source TEXT DEFAULT '',   -- gold / predicted
    label TEXT DEFAULT '',          -- pos/neg/neutral
    split TEXT DEFAULT '',          -- train/val/test（gold 数据才填写）
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

-- 方面级分析结果
CREATE TABLE IF NOT EXISTS aspects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    review_id INTEGER NOT NULL,
    aspect TEXT NOT NULL,           -- 规范化维度名
    polarity TEXT NOT NULL,         -- pos/neg/neutral
    evidence TEXT DEFAULT '',       -- 原文证据片段
    model TEXT DEFAULT ''           -- 产出该结果的模型标识
);

-- LLM 响应缓存（key = 模型+prompt版本+输入哈希）
CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    response TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

-- 实验记录（保证可复现）
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    exp_name TEXT NOT NULL,
    model TEXT NOT NULL,
    config_json TEXT NOT NULL,      -- 超参、种子、数据版本
    metrics_json TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
```

## 5. 关键工程决策

### 5.1 API 密钥管理（强制）
- 所有密钥仅通过 `.env` 文件 / 系统环境变量读取，`.env` 加入 `.gitignore`
- 代码中统一入口：`config.py` 的 `get_llm_config()`，缺失时给出明确报错
- Streamlit 页面不提供任何输入密钥的功能

### 5.2 LLM 成本与可复现性控制
- 分类/抽取调用统一走 `llm_client.py`，自动读写 `llm_cache`
- Prompt 存放于 `prompts/` 目录并带版本号（如 `sentiment_v1.txt`）
- 请求参数固定 `temperature=0`，记录 model、prompt_version、输入哈希

### 5.3 模型可插拔设计
- 统一接口：`predict(texts) -> List[SentimentResult]`
- 三个实现类：`TfidfLRClassifier`、`BertClassifier`、`LlmClassifier`
- UI 下拉选择后端，业务代码不感知差异

### 5.4 CPU 优先策略
- BERT 微调提供 `--cpu-fallback`：默认 2 epoch、max_length=128、早停
- 提供小模型备选（如 ALBERT-Chinese-tiny）供算力不足时使用，并在实验报告中如实注明所用模型
- GPU 仅作为可选加速，所有实验必须能以纯 CPU 复跑

## 6. 项目文件结构（规划）

```
voiceinsight/
├── .env.example             # 密钥模板（不含真实密钥）
├── requirements.txt
├── README.md
├── data/
│   ├── raw/                 # 原始 CSV（git 忽略大文件）
│   ├── interim/             # 清洗中间产物
│   └── annotations/         # ABSA 人工标注
├── src/
│   ├── config.py            # 环境变量与路径配置
│   ├── data/
│   │   ├── loader.py        # CSV 读取与列映射
│   │   ├── cleaner.py       # 清洗、去重、缺失处理
│   │   └── stats.py         # 数据集统计
│   ├── models/
│   │   ├── base.py          # 分类器统一接口
│   │   ├── tfidf_lr.py
│   │   ├── bert_cls.py
│   │   ├── llm_cls.py
│   │   ├── llm_client.py    # API 调用 + 缓存
│   │   └── absa.py          # 方面级抽取
│   ├── analysis/
│   │   ├── insights.py      # 洞察统计
│   │   └── report.py        # AI 报告生成
│   └── db.py                # SQLite 访问
├── prompts/
│   ├── sentiment_v1.txt
│   └── absa_v1.txt
├── scripts/
│   ├── train_tfidf_lr.py    # 可独立复跑的实验脚本
│   ├── train_bert.py
│   ├── eval_llm.py
│   └── eval_absa.py
├── app/
│   └── streamlit_app.py     # 主界面（多 Tab）
├── tests/                   # 关键函数单元测试
├── results/                 # 指标 json、混淆矩阵、日志
├── docs/                    # 本系列文档
└── PROJECT_PLAN.md 等 5 份文档
```

## 7. 接口约定（模块间契约）

```python
# 情感分类统一输出
@dataclass
class SentimentResult:
    review_id: int
    label: str            # pos / neg / neutral
    confidence: float | None   # LLM 后端可为 None

# ABSA 统一输出
@dataclass
class AspectResult:
    review_id: int
    aspect: str           # 规范化维度
    polarity: str         # pos / neg / neutral
    evidence: str         # 原文片段
```

- 所有下游模块（洞察、报告、可视化）只依赖上述 dataclass，不直接接触具体模型
- 任何模型替换或新增，只需实现 `base.py` 接口
