# 服务器运行与目录维护说明（无敏感信息）

> 仅说明目录边界与常用检查命令；服务器登录信息、API key、私有地址不写入仓库。

## 1. 目录与边界

- 服务器项目根目录：`/home/jsjb/data/nlp_final/trustvoc`（独立 git 仓库，跟踪文件集合与公开 GitHub 仓库保持一致）。
- 服务器专属、**不进入 git / 不公开**的资产（`.gitignore` 覆盖）：
  - `data/raw/`、`data/interim/`、`data/cache/`：原始评论（ASAP / online_shopping_10_cats / ChnSentiCorp）、清洗中间文件、SQLite LLM 缓存；
  - `results/models/` 及 `results/gpu_upgrade/*/adapters/`：基础验证器、10 CE、3C RoBERTa、对抗验证器、LoRA/ORPO adapters（约 9.3GB）；
  - `results/fresh2/raw/`、`results/fresh2/bailian_raw/`、`results/fresh2/reports.json`、`results/fresh2/absa_full.jsonl`：Fresh2 原始生成/缓存；
  - `results/fresh2/e2e_baseline/{baseline_raw/,baseline_claims.jsonl,pipeline_claims_scored.jsonl}`：端到端基线原始生成；
  - `research/cra_pilot/data/audit_packages/`、`research/fresh2/audit_packages/`：盲审 HTML（含评论原文）与 `audit_key.json`；
  - 其他 `results/*.jsonl` 原始推理输出、`*.log`、`*.pid`、`*.bak`。
- 公开仓库保留：代码、脚本、文档、聚合 JSON/JSONL 汇总、人审标签 CSV、图表、报告/PPT；见 `docs/OPEN_SOURCE_MANIFEST.md`。

## 2. 服务与检查

- 本地 vLLM：`vllm-jiesujiban.service`（端口 8000，OpenAI 兼容；Qwen3-8B，关闭 thinking）。不要随意停止共享服务；GPU 任务前确认并恢复。
- 检查命令（项目根目录）：
  ```bash
  systemctl is-active vllm-jiesujiban.service
  curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/v1/models
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
  ```
- 项目 Python 环境：`/home/jsjb/data/miniconda3/envs/proj-env/bin/python`。
- 常用检查：
  ```bash
  python scripts/87_check_project.py
  python scripts/145_verify_headline_numbers.py
  pytest -q tests
  ```
- 外部百炼 API：仅通过环境变量 `DASHSCOPE_API_KEY`（及可选 `DASHSCOPE_BASE_URL`）传入，仓库不含 key。

## 3. 目录维护约定

- 原始/中间输出（新生成 JSONL、缓存、logs、pids）不提交；只把聚合结果 JSON、人审标签 CSV 与文档入库。
- 运行日志集中放 `logs/`；项目 `results/` 下不保留 `.pid` / `.bak` / 临时日志。
- 同步流程：本地仓库修改 → 运行 `87` + `145` + `pytest` → push GitHub → 同步到服务器仓库 → 服务器 `87` + 服务检查。
- 盲审包/标签新增：`scripts/136_make_blind_audit.py` / `148_make_baseline_audit.py` 生成；标签 CSV 入库到 `research/<...>/data/human_audit_*.csv`；HTML 与 key 留服务器。
