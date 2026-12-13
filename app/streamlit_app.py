"""VoiceInsight demo app: trustworthy aspect-level insights with evidence attribution.

Run: streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.absa.pipeline import analyze_review
from src.absa.taxonomy import describe_taxonomy, get_taxonomy
from src.config import RESULTS
from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category, load_pipeline_results

st.set_page_config(page_title="VoiceInsight", page_icon="🔍", layout="wide")

CATS = ["手机", "平板", "水果", "衣服", "书籍"]
CONFIG_MAP = {"单次抽取（无验证）": "single_pass", "抽取+验证+修复（完整）": "full"}


@st.cache_data
def load_jsonl(path: str) -> list[dict]:
    return load_pipeline_results(path)


@st.cache_data
def load_json(path: str):
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def highlight(text: str, evidence: str) -> str:
    if not evidence or evidence not in text:
        return text
    return text.replace(evidence, f"**:orange[{evidence}]**", 1)


def main() -> None:
    st.title("VoiceInsight · 可信客户之声分析")
    st.caption("抽取 → 验证 → 修复（多智能体）+ 证据归因 | Qwen3-8B 本地推理")

    with st.sidebar:
        st.header("设置")
        demo_mode = st.radio("运行方式", ["预计算结果（推荐演示）", "实时运行（少量样本）"])
        taxonomy_name = st.selectbox("方面体系", ["ecommerce"], format_func=lambda x: "电商 7+OTHER")
        pipeline_label = st.selectbox("分析方法", list(CONFIG_MAP))
        config = CONFIG_MAP[pipeline_label]
        sample_path = RESULTS / ("absa_ecommerce_full.jsonl" if config == "full"
                                 else "absa_ecommerce_single_pass.jsonl")
        if not sample_path.exists():
            sample_path = RESULTS / ("absa_full.jsonl" if config == "full" else "absa_single_pass.jsonl")
        st.caption(f"结果文件：{sample_path.name}")
        st.divider()
        st.markdown("**方面体系**")
        st.code(describe_taxonomy(get_taxonomy(taxonomy_name)), language=None)

    results = load_jsonl(str(sample_path)) if sample_path.exists() else []

    st.sidebar.divider()
    if demo_mode.startswith("实时"):
        st.sidebar.warning("实时模式会调用本地 vLLM，每条约 1-3 秒。")

    if results:
        df_all = pd.DataFrame([{"review_id": r["review_id"], "cat": r.get("cat", ""),
                                "text": r.get("text", ""),
                                "n_accepted": len(r.get("accepted", [])),
                                "n_rejected": len(r.get("rejected", []))} for r in results])
    else:
        df_all = pd.DataFrame()

    tab_data, tab_aspects, tab_verify, tab_report, tab_faithful, tab_bench = st.tabs(
        ["数据概览", "方面抽取与证据", "验证日志", "洞察报告", "Faithful Repair", "ASAP 基准结果"])

    with tab_data:
        left, right = st.columns([1, 2])
        with left:
            st.subheader("数据概况")
            if df_all.empty:
                st.info("当前没有可用的预计算结果，请先运行实验脚本。")
            else:
                st.metric("评论数", len(df_all))
                st.metric("抽取三元组（保留）", int(df_all["n_accepted"].sum()))
                st.metric("被拒绝三元组", int(df_all["n_rejected"].sum()))
                st.caption("当前为报告实验的 9 品类、882 条演示样本（约 100 条/品类）。")
                cat = st.selectbox("品类筛选", ["全部"] + CATS)
        with right:
            if not df_all.empty:
                chart_df = df_all.groupby("cat").size().reset_index(name="评论数")
                st.plotly_chart(px.bar(chart_df, x="cat", y="评论数", title="各品类评论数"),
                                width="stretch")

    with tab_aspects:
        st.subheader("方面抽取结果与原文证据线索")
        if not results:
            st.info("无预计算结果。")
        else:
            cat = st.selectbox("选择品类", CATS, key="asp_cat")
            rows = [r for r in results if r.get("cat") == cat]
            st.write(f"共 {len(rows)} 条评论；展示前 12 条。")
            for r in rows[:12]:
                with st.expander(f"{r['review_id']} · {len(r.get('accepted', []))} 个方面"):
                    txt = r.get("text", "")
                    triples = r.get("accepted", [])
                    shown = txt
                    for t in triples:
                        shown = highlight(shown, t["evidence"])
                    st.markdown(shown)
                    if triples:
                        st.dataframe(pd.DataFrame(triples), width="stretch", hide_index=True)
                    else:
                        st.caption("未抽取到方面（可能评论过于笼统）。")

    with tab_verify:
        st.subheader("验证智能体日志（拒绝原因）")
        rejected = []
        for r in results:
            for x in r.get("rejected", []):
                rejected.append({"review_id": r["review_id"], "cat": r.get("cat", ""),
                                 "aspect": x["triple"]["aspect"],
                                 "polarity": x["triple"]["polarity"],
                                 "evidence": x["triple"]["evidence"],
                                 "reason": x["reason"]})
        if rejected:
            st.metric("被验证器拒绝的三元组", len(rejected))
            st.dataframe(pd.DataFrame(rejected), width="stretch", hide_index=True)
        else:
            st.info("当前结果没有拒绝记录（单次抽取模式天然无验证）。")

    with tab_report:
        st.subheader("带证据引用的洞察报告")
        reports = load_json(RESULTS / "reports_2x2.json")
        if not reports:
            st.info("尚未生成报告，请先运行 scripts/11_generate_reports.py")
        else:
            cats_available = sorted({r["category"] for r in reports})
            cat = st.selectbox("品类", cats_available, key="rep_cat")
            conds = sorted({r["condition"] for r in reports})
            default_idx = conds.index("verified_cited") if "verified_cited" in conds else 0
            cond = st.selectbox("报告条件", conds, index=default_idx)
            sel = [r for r in reports if r["category"] == cat and r["condition"] == cond]
            if sel:
                rep = sel[0]
                st.caption(f"条件：{rep['condition']} · 输入评论 {rep['n_input_reviews']} 条 · claims {len(rep['claims'])} 条")
                search = st.text_input("按评论 id 反查引用（可选）")
                for i, c in enumerate(rep["claims"], 1):
                    st.markdown(f"**{i}. {c['claim']}**")
                    if c.get("review_ids"):
                        ids = c["review_ids"]
                        if search:
                            ids = [x for x in ids if search in x]
                        st.caption("引用：" + "、".join(f"`{x}`" for x in ids) if ids else "无匹配引用")
                    st.divider()
                with st.expander("原始 JSON"):
                    st.json(rep)
            repair = load_json(RESULTS / "report_repair_eval.json")
            if repair and cond == "verified_cited":
                st.subheader("claim 级核验 + 修复效果")
                rows = []
                for phase in ("before", "after"):
                    t = repair["summary"][phase]["__total__"]
                    rows.append({"阶段": phase, "claims": t["n"],
                                 "Grounded": round(t["grounded_rate"], 4),
                                 "引用支持率": round(t["attribution_rate"], 4)})
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                st.caption("未验证 70.2%→78.6%（7 修复/0 退化，p=0.0156）；验证 75.3%→78.8%（4/1，p=0.375）；合并 11/1，p=0.0063。")

    with tab_faithful:
        st.subheader("Faithful Repair：同一句 claim，三种修复动作")
        fr = load_json(RESULTS / "faithful_repair_bert.json")
        if not fr:
            st.info("尚未生成 faithful repair 结果，请先运行 scripts/40_eval_faithful_repair.py。")
        else:
            stats = fr.get("stats", {})
            details = fr.get("details", [])
            c1, c2, c3 = st.columns(3)
            c1.metric("LLM judge 原始", f"{stats['llm']['original']['rate']:.1%}")
            c2.metric("BERT judge 原始", f"{stats['ce']['original']['rate']:.1%}")
            c3.metric("Judge 一致性 κ", "0.103")
            st.caption("同一句 claim，只换引用时：LLM judge 43.8%，BERT judge 91.7%——结论取决于 judge。")
            picks = [r for r in details
                     if r.get("judge_llm", {}).get("ce_recite") != r.get("judge_ce", {}).get("ce_recite")]
            if not picks:
                picks = details[:10]
            options = {f"{i+1}. [{r['category']}] {r['claim'][:56]}": r
                       for i, r in enumerate(picks[:30])}
            key = st.selectbox("选择一条 claim（优先展示 judge 分歧）", list(options.keys()))
            r = options[key]
            st.markdown(f"**claim**：{r['claim']}")
            st.caption(f"品类：{r['category']} · 原始引用：{', '.join(r['review_ids'])}")
            rows = []
            for arm, label in [("original", "原始"), ("llm_recite", "LLM 重选引用"),
                               ("ce_recite", "CE 替换引用"), ("rewrite", "仅改写")]:
                if arm == "original" or arm == "rewrite":
                    ids = r["review_ids"]
                elif arm == "llm_recite":
                    ids = r.get("llm_recite_ids", [])
                else:
                    ids = r.get("ce_recite_ids", [])
                rows.append({
                    "干预": label,
                    "引用": ", ".join(ids) if ids else "（无）",
                    "LLM judge": "支持" if r["judge_llm"].get(arm) else "不支持",
                    "BERT judge": "支持" if r["judge_ce"].get(arm) else "不支持",
                    "BERT 引用精确率": round(r.get("ce_citation_precision", {}).get(arm, 0), 3),
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            if r.get("rewrite_claim") and r["rewrite_claim"] != r["claim"]:
                st.caption(f"仅改写后的 claim：{r['rewrite_claim']}")
            st.caption("CE 替换按构造选择 BERT 最高分候选，引用精确率 0.917 不是公平对比；引用增补 0.661 才是。")
            with st.expander("看聚合数字"):
                st.json(stats)

    with tab_bench:
        st.subheader("ASAP 基准（公开人工标注，n=4,940）")
        evals = sorted(RESULTS.glob("eval_absa_asap_*.json"))
        if not evals:
            st.info("尚未完成 ASAP 评测。")
        else:
            rows = []
            for f in evals:
                d = json.loads(f.read_text(encoding="utf-8"))
                rows.append({"配置": f.stem.replace("eval_absa_asap_", ""),
                             "方面 F1": round(d["aspect"]["f1"], 4),
                             "极性准确率": round(d["polarity_accuracy_on_matched"], 4),
                             "三元组 F1(宽松)": round(d["triple"]["loose_f1"], 4),
                             "证据合法率": None if d["evidence_substring_validity_rate"] is None
                                           else round(d["evidence_substring_validity_rate"], 4)})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.caption("证据合法率 = 预测 evidence 是否为原文连续子串（ASAP 无人工证据跨度，故用程序校验）。")


if __name__ == "__main__":
    main()
