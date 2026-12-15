"""Prepare a blind human audit for ORPO-generated repairs on B (50 claims).

Only changed ORPO outputs need new human labels; unchanged outputs reuse their
original B human labels (same protocol as the Rerank-Repair audit).  The audit
tool hides the method name and shows the original claim + cited reviews and the
candidate claim + cited reviews.  Raw review texts stay server-only.

Outputs (server-only; ignored by git):
  results/gpu_upgrade/dpo_repair/orpo_audit_summary.json
  results/gpu_upgrade/dpo_repair/orpo_audit_sample.json
  results/gpu_upgrade/dpo_repair/orpo_audit_sample.csv
  results/gpu_upgrade/dpo_repair/audit_tool_orpo.html
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RDIR = ROOT / "results/gpu_upgrade/dpo_repair"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
RAW = RDIR / "raw/dpo_b_generations_v2.jsonl"
OUT_SUMMARY = RDIR / "orpo_audit_summary.json"
OUT_SAMPLE = RDIR / "orpo_audit_sample.json"
OUT_CSV = RDIR / "orpo_audit_sample.csv"
OUT_HTML = RDIR / "audit_tool_orpo.html"
SEED = 20261215


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def esc(s: str) -> str:
    return (str(s or "").replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def main() -> None:
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    b_rows = [r for r in csv.DictReader(open(HUMAN_B, encoding="utf-8-sig"))
              if r["version"] == "original"]
    human_orig = {int(r["claim_id"]): (r.get("human_support") or "").strip().lower()
                  for r in b_rows}
    cat_by_id = {int(r["claim_id"]): r.get("category", "") for r in b_rows}
    b_ids = sorted(human_orig)
    gens = {int(g["claim_id"]): g for g in load_jsonl(RAW)}
    assert set(gens) == set(b_ids), (len(gens), len(b_ids))

    items, csv_rows = [], []
    for cid in b_ids:
        g = gens[cid]
        if not g.get("is_change") or not g["parsed"].get("valid"):
            continue
        c = claims[cid]
        pool = c["pool_by_id"]
        orig_ids = [str(x) for x in c.get("cited_ids", [])]
        cand_ids = [str(x) for x in g["parsed"].get("review_ids", [])]
        cand_claim = g["parsed"].get("claim", "")
        item = {
            "claim_id": cid,
            "category": cat_by_id.get(cid, c.get("category", "")),
            "original_claim": c["claim"],
            "original_review_ids": orig_ids,
            "original_cited_texts": [pool.get(r, {}).get("text", "") for r in orig_ids],
            "original_human_support": human_orig.get(cid, ""),
            "candidate": {
                "slot": "A",
                "cand_id": f"{cid}:orpo_seed42",
                "claim": cand_claim,
                "review_ids": cand_ids,
                "cited_texts": [pool.get(r, {}).get("text", "") for r in cand_ids],
                "action": "orpo_single_pass",
            },
        }
        items.append(item)
        csv_rows.append({
            "claim_id": cid,
            "category": item["category"],
            "slot": "A",
            "conditions": "orpo_seed42",
            "cand_id": f"{cid}:orpo_seed42",
            "claim": cand_claim,
            "review_ids": "|".join(cand_ids),
            "original_claim": c["claim"],
            "original_review_ids": "|".join(orig_ids),
            "original_human_support": human_orig.get(cid, ""),
            "human_support": "",
            "human_preserved": "",
            "notes": "",
        })

    rng = random.Random(SEED)
    rng.shuffle(items)
    # Re-derive CSV in the shuffled order so UI and CSV agree.
    csv_rows = []
    for it in items:
        c = it["candidate"]
        csv_rows.append({
            "claim_id": it["claim_id"], "category": it["category"], "slot": c["slot"],
            "conditions": "orpo_seed42", "cand_id": c["cand_id"], "claim": c["claim"],
            "review_ids": "|".join(c["review_ids"]), "original_claim": it["original_claim"],
            "original_review_ids": "|".join(it["original_review_ids"]),
            "original_human_support": it["original_human_support"],
            "human_support": "", "human_preserved": "", "notes": "",
        })

    payload = {
        "meta": {
            "title": "单次修复候选盲审（B，34 条改动）",
            "n_B_claims": len(b_ids),
            "n_changed": len(items),
            "n_judgments": len(items),
            "seed": SEED,
            "note": "Only changed ORPO outputs are audited; unchanged (16) reuse original B human labels. "
                    "Original human labels are hidden in UI and kept only in export metadata.",
        },
        "items": items,
    }
    OUT_SAMPLE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)

    summary = {
        "n_B_claims": len(b_ids),
        "n_changed": len(items),
        "n_unchanged": len(b_ids) - len(items),
        "n_judgments": len(items),
        "original_human_support_counts": dict(Counter(human_orig.values())),
        "note": "Fill via audit_tool_orpo.html, export CSV, then upload as human_audit_orpo_b.csv.",
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>{esc(payload['meta']['title'])}</title>
<style>
 :root {{ --bg:#f7f8fa; --line:#d6dbe3; --ink:#111827; --muted:#6b7280;
          --accent:#2563eb; --yes:#15803d; --part:#b45309; --no:#b91c1c; }}
 * {{ box-sizing:border-box; }}
 body {{ margin:0; background:var(--bg); color:var(--ink);
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; padding-bottom:80px; }}
 header {{ position:sticky; top:0; background:#fff; border-bottom:1px solid var(--line);
           padding:12px 20px; z-index:10; }}
 h1 {{ font-size:18px; margin:0 0 4px; }}
 .sub {{ color:var(--muted); font-size:13px; }}
 .bar {{ height:6px; background:#e5e7eb; border-radius:3px; margin-top:8px; overflow:hidden; }}
 #barfill {{ height:100%; width:0; background:var(--accent); transition:width .2s; }}
 main {{ max-width:980px; margin:0 auto; padding:18px 20px; }}
 .hint {{ background:#eff6ff; border:1px solid #bfdbfe; color:#1e3a8a; padding:8px 10px;
          border-radius:8px; font-size:13px; margin-bottom:12px; line-height:1.5; }}
 .claim {{ background:#fff; border:1px solid var(--line); border-radius:10px;
           padding:14px 16px; margin-bottom:12px; }}
 .claim h2 {{ font-size:13px; color:var(--muted); margin:0 0 6px; font-weight:600; }}
 .claim .text {{ font-size:17px; line-height:1.55; }}
 .reviews {{ margin-top:10px; font-size:13px; color:#374151; }}
 .reviews pre {{ white-space:pre-wrap; background:#f3f4f6; padding:8px; border-radius:6px;
                 font-family:inherit; font-size:12.5px; line-height:1.45; margin:6px 0; }}
 .card {{ background:#fff; border:1px solid var(--line); border-radius:10px;
          padding:12px 14px; margin:10px 0; }}
 .card h3 {{ font-size:13px; margin:0 0 6px; color:var(--accent); }}
 .card .claim-text {{ font-size:15px; line-height:1.5; margin-bottom:8px; }}
 .card .ids {{ font-size:12px; color:var(--muted); }}
 .btns {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; }}
 button {{ border:1px solid var(--line); background:#fff; border-radius:8px;
           padding:7px 12px; font-size:13px; cursor:pointer; }}
 button:hover {{ border-color:var(--accent); }}
 button.sel-yes {{ background:#dcfce7; border-color:var(--yes); color:var(--yes); font-weight:600; }}
 button.sel-part {{ background:#fef3c7; border-color:var(--part); color:var(--part); font-weight:600; }}
 button.sel-no {{ background:#fee2e2; border-color:var(--no); color:var(--no); font-weight:600; }}
 .preserve {{ margin-top:8px; font-size:13px; color:var(--muted); }}
 .nav {{ position:fixed; bottom:0; left:0; right:0; background:#fff; border-top:1px solid var(--line);
         padding:10px 20px; display:flex; gap:10px; justify-content:center; z-index:20; }}
 .nav button {{ padding:9px 18px; }}
 .note {{ width:100%; margin-top:10px; padding:8px; border:1px solid var(--line);
          border-radius:6px; font-family:inherit; font-size:13px; }}
</style></head>
<body>
<header>
  <h1>{esc(payload['meta']['title'])}</h1>
  <div class="sub" id="progress">0 / {len(items)} 判断</div>
  <div class="bar"><div id="barfill"></div></div>
</header>
<main>
  <div class="hint">
    每页是一条原始 claim（含原引用评论）和一个候选修复版本（含候选引用评论）。
    请判断“候选 claim 是否被它引用的评论支持”：支持 / 部分支持 / 不支持；
    并判断“候选是否保留了原 claim 的方面、极性和强度/范围”：保持 / 改变了（变弱、变强、换题都算改变）。
    原 claim 的人审标签不显示；结果自动保存在浏览器本地，完成后点“导出 CSV”。
  </div>
  <div id="app"></div>
  <div class="nav">
    <button id="prev">上一页</button>
    <button id="next">下一页</button>
    <button id="export">导出 CSV</button>
  </div>
</main>
<script>
const DATA = {data_json};
const STORE = "orpo_repair_audit_b_v1";
let state = JSON.parse(localStorage.getItem(STORE) || "{{}}");
let idx = 0;
function key(cid) {{ return String(cid); }}
function get(cid) {{ return state[key(cid)] || {{}}; }}
function set(cid, patch) {{
  state[key(cid)] = Object.assign({{}}, get(cid), patch);
  localStorage.setItem(STORE, JSON.stringify(state));
  renderProgress();
}}
function total() {{ return DATA.items.length; }}
function renderProgress() {{
  let n = 0;
  for (const it of DATA.items) if (get(it.claim_id).support) n++;
  document.getElementById("progress").textContent = n + " / " + total() + " 判断";
  document.getElementById("barfill").style.width = (100 * n / Math.max(total(), 1)) + "%";
}}
function esc(s) {{ return (s || "").replace(/[&<>"]/g, x => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[x])); }}
function render() {{
  const it = DATA.items[idx];
  const c = it.candidate;
  const lab = get(it.claim_id);
  const app = document.getElementById("app");
  let html = `<div class="claim">
    <h2>原始 claim · ${{esc(it.category)}} · id ${{it.claim_id}}</h2>
    <div class="text">${{esc(it.original_claim)}}</div>
    <div class="reviews"><details><summary>查看原引用评论（${{(it.original_review_ids||[]).length}} 条）</summary>
      ${{(it.original_cited_texts||[]).map((t,i)=>`<pre>[${{esc(it.original_review_ids[i])}}] ${{esc(t)}}</pre>`).join("")}}
    </details></div>
  </div>
  <div class="card">
    <h3>候选修复 A（方法已隐藏）</h3>
    <div class="claim-text">${{esc(c.claim)}}</div>
    <div class="ids">引用：${{esc((c.review_ids||[]).join(", ") || "（无）")}}</div>
    <details class="reviews" open><summary>查看候选引用评论原文（${{(c.review_ids||[]).length}} 条）</summary>
      ${{(c.cited_texts||[]).map((t,i)=>`<pre>[${{esc(c.review_ids[i])}}] ${{esc(t)}}</pre>`).join("")}}
    </details>
    <div class="btns">
      <button data-x="yes" class="${{lab.support==='yes'?'sel-yes':''}}">支持</button>
      <button data-x="partial" class="${{lab.support==='partial'?'sel-part':''}}">部分支持</button>
      <button data-x="no" class="${{lab.support==='no'?'sel-no':''}}">不支持</button>
    </div>
    <div class="preserve">是否保留原 claim 的方面/极性/强度：
      <button data-p="yes" class="${{lab.preserved==='yes'?'sel-yes':''}}">保持</button>
      <button data-p="no" class="${{lab.preserved==='no'?'sel-no':''}}">改变了</button>
    </div>
  </div>
  <textarea class="note" id="note" placeholder="备注（可选）">${{esc(lab.note || "")}}</textarea>`;
  app.innerHTML = html;
  document.querySelectorAll("button[data-x]").forEach(b => b.onclick = () => {{ set(it.claim_id, {{support: b.dataset.x}}); render(); }});
  document.querySelectorAll("button[data-p]").forEach(b => b.onclick = () => {{ set(it.claim_id, {{preserved: b.dataset.p}}); render(); }});
  document.getElementById("note").onchange = (e) => set(it.claim_id, {{note: e.target.value}});
  renderProgress();
}}
document.getElementById("prev").onclick = () => {{ if (idx > 0) {{ idx--; render(); }} }};
document.getElementById("next").onclick = () => {{ if (idx < DATA.items.length - 1) {{ idx++; render(); }} }};
document.getElementById("export").onclick = () => {{
  const rows = [["claim_id","category","slot","conditions","cand_id","claim","review_ids","original_claim","original_review_ids","original_human_support","human_support","human_preserved","notes"]];
  for (const it of DATA.items) {{
    const c = it.candidate;
    const lab = get(it.claim_id);
    rows.push([it.claim_id, it.category, c.slot, "orpo_seed42", c.cand_id, c.claim,
      (c.review_ids||[]).join("|"), it.original_claim, (it.original_review_ids||[]).join("|"),
      it.original_human_support, lab.support || "", lab.preserved || "", lab.note || ""]);
  }}
  const csv = rows.map(r => r.map(x => '"' + String(x).replace(/"/g, '""') + '"').join(",")).join("\\n");
  const blob = new Blob(["\\ufeff" + csv], {{type: "text/csv;charset=utf-8"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "human_audit_orpo_b.csv"; a.click();
}};
render();
</script></body></html>"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", OUT_SUMMARY, OUT_SAMPLE, OUT_CSV, OUT_HTML)


if __name__ == "__main__":
    main()
