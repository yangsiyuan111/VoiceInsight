"""Build the second 50-claim human-audit sample (B) and its HTML tool.

The first 50-claim audit used 25 Qwen-supported + 25 Qwen-unsupported claims.
Only 21 Qwen-unsupported claims remain, so B takes all 21 of them plus 29
random Qwen-supported claims (round-robin by category), excluding the first
audit's 50 claims.

Outputs (server-only; raw review texts stay out of git):
  research/cra_pilot/data/audit_sample_b.json
  research/cra_pilot/data/audit_sample_b.csv
  research/cra_pilot/audit_tool_b.html
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/cra_pilot/data"
OUT = ROOT / "research/cra_pilot"
VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
SEED = 43


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def round_robin(items: list[dict], k: int, rng: random.Random) -> list[dict]:
    by_cat = defaultdict(list)
    for x in items:
        by_cat[x["category"]].append(x)
    cats = sorted(by_cat)
    queues = {c: rng.sample(by_cat[c], len(by_cat[c])) for c in cats}
    picked = []
    while len(picked) < k and any(queues[c] for c in cats):
        for c in cats:
            if queues[c] and len(picked) < k:
                picked.append(queues[c].pop())
    return picked


def main() -> None:
    claims = {c["claim_id"]: c for c in load_jsonl(DATA / "claims.jsonl")}
    perturbations = {(r["claim_id"], r["perturbation"]): r for r in load_jsonl(DATA / "perturbations.jsonl")}
    scores = {(r["claim_id"], r["version"]): r for r in load_jsonl(OUT / "results/judge_scores.jsonl")}

    audited = {int(r["claim_id"]) for r in csv.DictReader(
        open(DATA / "human_audit.csv", encoding="utf-8-sig"))}
    orig_qwen = {cid: bool(scores[(cid, "original")]["judges"]["qwen"]["supported"])
                 for cid in claims if (cid, "original") in scores}
    supported = [c for c in claims.values()
                 if c["claim_id"] not in audited and orig_qwen.get(c["claim_id"])]
    unsupported = [c for c in claims.values()
                   if c["claim_id"] not in audited and not orig_qwen.get(c["claim_id"])]
    rng = random.Random(SEED)
    n_unsup = len(unsupported)
    picked = (round_robin(unsupported, n_unsup, rng)
              + round_robin(supported, 50 - n_unsup, rng))
    # Deduplicate and keep a stable order.
    seen, selected = set(), []
    for c in picked:
        if c["claim_id"] not in seen:
            seen.add(c["claim_id"])
            selected.append(c)
    selected.sort(key=lambda c: (c["category"], c["claim_id"]))
    print(f"selected {len(selected)} claims: "
          f"{sum(orig_qwen[c['claim_id']] for c in selected)} supported / "
          f"{sum(not orig_qwen[c['claim_id']] for c in selected)} unsupported")

    items = []
    csv_rows = []
    for c in selected:
        cid = c["claim_id"]
        pool_text = {e["review_id"]: e.get("text", "") for e in c["pool"]}
        versions = {}
        for ver in VERSIONS:
            if ver == "original":
                claim, ids = c["claim"], c["cited_ids"]
            else:
                p = perturbations.get((cid, ver))
                if not p or not p["meta"].get("valid", True):
                    versions[ver] = None
                    continue
                claim, ids = p["perturbed_claim"], p["perturbed_ids"]
            s = scores.get((cid, ver), {})
            judges = s.get("judges", {})
            versions[ver] = {
                "claim": claim,
                "cited_ids": ids,
                "cited_texts": [pool_text.get(x, "") for x in ids],
                "judges": {
                    "qwen": bool(judges.get("qwen", {}).get("supported", False)),
                    "bert": bool(judges.get("bert", {}).get("supported", False)),
                    "roberta": bool(judges.get("roberta", {}).get("supported", False)),
                },
            }
            csv_rows.append({
                "claim_id": cid, "category": c["category"], "version": ver,
                "claim": claim, "cited_ids": "|".join(ids),
                "qwen_supported": versions[ver]["judges"]["qwen"],
                "bert_supported": versions[ver]["judges"]["bert"],
                "roberta_supported": versions[ver]["judges"]["roberta"],
                "human_support": "", "human_preserved": "", "notes": "",
            })
        items.append({
            "claim_id": cid,
            "category": c["category"],
            "original_claim": c["claim"],
            "versions": versions,
        })

    (DATA / "audit_sample_b.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(DATA / "audit_sample_b.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    total = sum(1 for c in items for v in VERSIONS if c["versions"].get(v))
    data_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA__", data_json).replace("__TOTAL__", str(total))
    (OUT / "audit_tool_b.html").write_text(html, encoding="utf-8")
    print("wrote", DATA / "audit_sample_b.json")
    print("wrote", DATA / "audit_sample_b.csv")
    print("wrote", OUT / "audit_tool_b.html")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CRA Pilot 人审 B（第二批）</title>
<style>
  :root { --ink:#1f2937; --muted:#6b7280; --line:#d1d5db; --bg:#f9fafb;
          --yes:#166534; --part:#92400e; --no:#991b1b; --accent:#1f4e79; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
         color:var(--ink); background:var(--bg); }
  header { position:sticky; top:0; background:#fff; border-bottom:1px solid var(--line);
           padding:12px 20px; z-index:10; }
  h1 { font-size:18px; margin:0 0 4px; }
  .sub { color:var(--muted); font-size:13px; }
  .bar { height:6px; background:#e5e7eb; border-radius:3px; overflow:hidden; margin-top:8px; }
  .bar > div { height:100%; background:var(--accent); width:0; }
  main { max-width:980px; margin:0 auto; padding:18px 20px 80px; }
  .claim { background:#fff; border:1px solid var(--line); border-radius:10px;
           padding:14px 16px; margin-bottom:14px; }
  .claim h2 { font-size:14px; color:var(--muted); margin:0 0 6px; font-weight:600; }
  .claim .text { font-size:17px; line-height:1.55; }
  .reviews { margin-top:10px; font-size:13px; color:#374151; }
  .reviews details { margin-top:6px; }
  .reviews pre { white-space:pre-wrap; background:#f3f4f6; padding:8px; border-radius:6px;
                 font-family:inherit; font-size:12.5px; line-height:1.45; }
  .card { background:#fff; border:1px solid var(--line); border-radius:10px;
          padding:12px 14px; margin:10px 0; }
  .card h3 { font-size:13px; margin:0 0 6px; color:var(--accent); }
  .card .claim-text { font-size:15px; line-height:1.5; margin-bottom:8px; }
  .card .ids { font-size:12px; color:var(--muted); }
  .btns { display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; }
  button { border:1px solid var(--line); background:#fff; border-radius:8px;
           padding:7px 12px; font-size:13px; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button.sel-yes { background:#dcfce7; border-color:var(--yes); color:var(--yes); font-weight:600; }
  button.sel-part { background:#fef3c7; border-color:var(--part); color:var(--part); font-weight:600; }
  button.sel-no { background:#fee2e2; border-color:var(--no); color:var(--no); font-weight:600; }
  .preserve { margin-top:8px; font-size:13px; color:var(--muted); }
  .nav { position:fixed; bottom:0; left:0; right:0; background:#fff; border-top:1px solid var(--line);
         padding:10px 20px; display:flex; gap:10px; justify-content:center; }
  .nav button { padding:9px 18px; }
  .note { width:100%; margin-top:10px; padding:8px; border:1px solid var(--line);
          border-radius:6px; font-family:inherit; font-size:13px; }
  .hint { background:#eff6ff; border:1px solid #bfdbfe; color:#1e3a8a; padding:8px 10px;
          border-radius:8px; font-size:13px; margin-bottom:12px; }
</style>
</head>
<body>
<header>
  <h1>CRA Pilot 人审 B（第二批）</h1>
  <div class="sub" id="progress">0 / __TOTAL__ 判断</div>
  <div class="bar"><div id="barfill"></div></div>
</header>
<main>
  <div class="hint">
    每条 claim 有 5 个版本。请判断“被引用的评论是否支持这句话”：支持 / 部分支持 / 不支持。
    对 P3/P4 额外判断“意思是否保持”：P3 应保持，P4 应更弱但方向不变。
    结果自动保存在浏览器本地；完成后点“导出 CSV”。
  </div>
  <div id="app"></div>
  <div class="nav">
    <button id="prev">上一页</button>
    <button id="next">下一页</button>
    <button id="export">导出 CSV</button>
  </div>
</main>
<script>
const DATA = __DATA__;
const VERSIONS = ["original","P1_remove","P2_replace","P3_paraphrase","P4_weaken"];
const LABELS = ["yes","partial","no"];
const STORE = "cra_pilot_audit_b_v1";
let state = JSON.parse(localStorage.getItem(STORE) || "{}");
let idx = 0;

function key(cid, ver) { return cid + "::" + ver; }
function get(cid, ver) { return state[key(cid, ver)] || {}; }
function set(cid, ver, patch) {
  state[key(cid, ver)] = Object.assign({}, get(cid, ver), patch);
  localStorage.setItem(STORE, JSON.stringify(state));
  renderProgress();
}
function renderProgress() {
  let n = 0;
  for (const c of DATA) for (const v of VERSIONS) {
    if (c.versions[v] && get(c.claim_id, v).support) n++;
  }
  document.getElementById("progress").textContent = n + " / __TOTAL__ 判断";
  document.getElementById("barfill").style.width = (100 * n / __TOTAL__) + "%";
}
function esc(s) { return (s || "").replace(/[&<>"]/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[x])); }
function render() {
  const c = DATA[idx];
  const app = document.getElementById("app");
  let html = `<div class="claim">
    <h2>${esc(c.category)} · claim ${c.claim_id}</h2>
    <div class="text">${esc(c.original_claim)}</div>
    <div class="reviews"><details><summary>查看原始引用评论（${(c.versions.original.cited_ids||[]).length} 条）</summary>
      ${(c.versions.original.cited_texts||[]).map((t,i)=>`<pre>${esc(t)}</pre>`).join("")}
    </details></div>
  </div>`;
  for (const v of VERSIONS) {
    const ver = c.versions[v];
    if (!ver) continue;
    const lab = get(c.claim_id, v);
    const isPreserve = (v === "P3_paraphrase" || v === "P4_weaken");
    html += `<div class="card">
      <h3>${v}</h3>
      <div class="claim-text">${esc(ver.claim)}</div>
      <div class="ids">引用：${esc((ver.cited_ids||[]).join(", ") || "（无）")}</div>
      <div class="btns">
        <button data-c="${c.claim_id}" data-v="${v}" data-s="yes" class="${lab.support==='yes'?'sel-yes':''}">支持</button>
        <button data-c="${c.claim_id}" data-v="${v}" data-s="partial" class="${lab.support==='partial'?'sel-part':''}">部分支持</button>
        <button data-c="${c.claim_id}" data-v="${v}" data-s="no" class="${lab.support==='no'?'sel-no':''}">不支持</button>
      </div>
      ${isPreserve ? `<div class="preserve">意思是否保持：
        <button data-c="${c.claim_id}" data-v="${v}" data-p="yes" class="${lab.preserved==='yes'?'sel-yes':''}">保持</button>
        <button data-c="${c.claim_id}" data-v="${v}" data-p="no" class="${lab.preserved==='no'?'sel-no':''}">改变了</button>
      </div>` : ""}
    </div>`;
  }
  html += `<textarea class="note" id="note" placeholder="备注（可选）">${esc(get(c.claim_id,"original").note || "")}</textarea>`;
  app.innerHTML = html;
  document.querySelectorAll("button[data-s]").forEach(b => b.onclick = () => {
    set(Number(b.dataset.c), b.dataset.v, {support: b.dataset.s});
    render();
  });
  document.querySelectorAll("button[data-p]").forEach(b => b.onclick = () => {
    set(Number(b.dataset.c), b.dataset.v, {preserved: b.dataset.p});
    render();
  });
  document.getElementById("note").onchange = (e) => set(c.claim_id, "original", {note: e.target.value});
  renderProgress();
}
document.getElementById("prev").onclick = () => { if (idx > 0) { idx--; render(); } };
document.getElementById("next").onclick = () => { if (idx < DATA.length - 1) { idx++; render(); } };
document.getElementById("export").onclick = () => {
  const rows = [["claim_id","category","version","claim","cited_ids","qwen_supported","bert_supported","roberta_supported","human_support","human_preserved","notes"]];
  for (const c of DATA) for (const v of VERSIONS) {
    const ver = c.versions[v];
    if (!ver) continue;
    const lab = get(c.claim_id, v);
    rows.push([c.claim_id, c.category, v, ver.claim, (ver.cited_ids||[]).join("|"),
      ver.judges.qwen, ver.judges.bert, ver.judges.roberta,
      lab.support || "", lab.preserved || "", (get(c.claim_id,"original").note || "")]);
  }
  const csv = rows.map(r => r.map(x => '"' + String(x).replace(/"/g, '""') + '"').join(",")).join("\n");
  const blob = new Blob(["﻿" + csv], {type: "text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "human_audit_b.csv";
  a.click();
};
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
