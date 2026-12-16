"""Build the blind human-audit package for the closed-model end-to-end baselines.

Design (see docs/PREREGISTRATION_BASELINE_AUDIT.md):
  - 40 Fresh2 packs (stratified across 9 categories), seed 20261219.
  - Per pack, one cited claim from each of 4 sources: local_pipeline,
    deepseek-v4.1-flash-1214, qwen3.8-flash, kimi-k3.1-pro (seed 20261220).
  - 160 claims total; 4 claims per pack shown as anonymised claims A-D with
    shuffled order; source names and automatic judge predictions are hidden.
  - One support judgment per claim (支持/部分支持/不支持).

Outputs under research/fresh2/audit_packages/<name>/:
  audit_tool.html (contains raw review texts; server-only), audit_sample.csv,
  audit_key.json (slot -> source mapping; server-only), summary.json, README.md

Run from the repo root on the server:
  python scripts/148_make_baseline_audit.py --name baseline_primary
  python scripts/148_make_baseline_audit.py --name baseline_second
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/fresh2/fresh2_pack_manifest.json"
REVIEWS = ROOT / "data/interim/fresh2_reviews.csv"
BASELINE = ROOT / "results/fresh2/e2e_baseline/baseline_claims.jsonl"
PIPELINE = ROOT / "results/fresh2/e2e_baseline/pipeline_claims_scored.jsonl"
OUT_BASE = ROOT / "research/fresh2/audit_packages"
SOURCES = ["local_pipeline", "deepseek-v4.1-flash-1214", "qwen3.8-flash", "kimi-k3.1-pro"]
PACK_SEED = 20261219
CLAIM_SEED = 20261220
SHUFFLE_SEED = 20261221
N_PER_CAT = 4
N_EXTRA = 4


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def esc(s) -> str:
    return (str(s or "").replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>基线盲审 · __NAME__</title>
<style>
  :root{--ink:#1f2937;--muted:#6b7280;--line:#d1d5db;--bg:#f9fafb;--yes:#166534;--part:#92400e;--no:#991b1b;--accent:#1f4e79;}
  *{box-sizing:border-box} body{margin:0;font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;color:var(--ink);background:var(--bg)}
  header{position:sticky;top:0;background:#fff;border-bottom:1px solid var(--line);padding:12px 20px;z-index:10}
  h1{font-size:18px;margin:0 0 4px}.sub{color:var(--muted);font-size:13px}
  .bar{height:6px;background:#e5e7eb;border-radius:3px;overflow:hidden;margin-top:8px}.bar>div{height:100%;background:var(--accent);width:0}
  main{max-width:1000px;margin:0 auto;padding:18px 20px 90px}
  .hint{background:#eff6ff;border:1px solid #bfdbfe;color:#1e3a8a;padding:9px 11px;border-radius:8px;font-size:13px;margin-bottom:12px;line-height:1.55}
  .pack{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:14px}
  .pack h2{font-size:14px;color:var(--muted);margin:0 0 8px;font-weight:600}
  .card{border:1px solid var(--line);border-radius:8px;padding:10px 12px;margin:8px 0}
  .card h3{font-size:13px;margin:0 0 5px;color:var(--accent)}
  .claim-text{font-size:15px;line-height:1.5;margin-bottom:5px}.ids{font-size:12px;color:var(--muted)}
  details{margin-top:4px}.reviews pre{white-space:pre-wrap;background:#f3f4f6;padding:8px;border-radius:6px;font-family:inherit;font-size:12.5px;line-height:1.45}
  .btns{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
  button{border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 12px;font-size:13px;cursor:pointer}
  button:hover{border-color:var(--accent)}
  button.sel-yes{background:#dcfce7;border-color:var(--yes);color:var(--yes);font-weight:600}
  button.sel-part{background:#fef3c7;border-color:var(--part);color:var(--part);font-weight:600}
  button.sel-no{background:#fee2e2;border-color:var(--no);color:var(--no);font-weight:600}
  .nav{position:fixed;bottom:0;left:0;right:0;background:#fff;border-top:1px solid var(--line);padding:10px 20px;display:flex;gap:10px;justify-content:center;align-items:center;flex-wrap:wrap}
  .nav button{padding:9px 16px}.nav input{width:76px;padding:7px;border:1px solid var(--line);border-radius:6px}
  .note{width:100%;margin-top:6px;padding:7px;border:1px solid var(--line);border-radius:6px;font-family:inherit;font-size:13px}
  .pill{font-size:12px;color:var(--muted);margin-left:8px}
</style>
</head>
<body>
<header><h1>基线盲审 · __NAME__</h1><div class="sub" id="progress">0 / __NQ__ 判断</div><div class="bar"><div id="barfill"></div></div></header>
<main>
  <div class="hint">
    <b>怎么标：</b>每个 pack 有 4 条独立的 claim（匿名 A–D，顺序随机）。请对每条 claim 判断：<b>它引用的评论是否直接支持这句话</b>（支持 / 部分支持 / 不支持）。<br>
    引用评论可能较长，展开“查看引用评论原文”阅读；不要参考任何旧标签或来源。进度自动保存在本浏览器；完成后导出 CSV。
  </div>
  <div id="app"></div>
  <div class="nav">
    <button id="prev">上一页</button><input type="number" id="jump" min="1" max="__NPACKS__" placeholder="题号"><button id="jumpgo">跳转</button>
    <button id="next">下一页</button><button id="export">导出 CSV</button><span class="pill" id="savepill"></span>
  </div>
</main>
<script>
const DATA = __DATA__;
const NAME = "__NAME__";
const STORE = "baseline_audit_" + NAME;
const SLOTS = ["A","B","C","D"];
let state = JSON.parse(localStorage.getItem(STORE) || "{}");
let idx = 0;
function key(pid, slot){ return pid + "::" + slot; }
function get(pid, slot){ return state[key(pid, slot)] || {}; }
function set(pid, slot, patch){ state[key(pid, slot)] = Object.assign({}, get(pid, slot), patch); localStorage.setItem(STORE, JSON.stringify(state)); renderProgress(); }
function totalQ(){ return DATA.length * 4; }
function answeredQ(){ let n=0; for (const p of DATA) for (const c of p.claims) if (get(p.pack_id, c.slot).support) n++; return n; }
function renderProgress(){ const d=answeredQ(), t=totalQ(); document.getElementById("progress").textContent = d + " / " + t + " 判断"; document.getElementById("barfill").style.width = (100*d/Math.max(t,1)) + "%"; document.getElementById("savepill").textContent = "已自动保存"; }
function esc(s){ return (s || "").replace(/[&<>"]/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[x])); }
function render(){
  const p = DATA[idx]; document.getElementById("jump").value = idx + 1;
  let html = `<div class="pack"><h2>Pack ${idx+1} / ${DATA.length} · ${esc(p.category)}</h2>`;
  for (const c of p.claims) {
    const lab = get(p.pack_id, c.slot);
    html += `<div class="card"><h3>Claim ${c.slot}</h3>
      <div class="claim-text">${esc(c.claim)}</div>
      <div class="ids">引用：${esc(c.review_ids.join(", ") || "（无）")}</div>
      <details><summary>查看引用评论原文（${c.review_ids.length} 条）</summary>
        ${c.review_ids.map((rid,i) => `<pre>[${esc(rid)}] ${esc(c.cited_texts[i])}</pre>`).join("") || "<pre>（无引用）</pre>"}
      </details>
      <div class="btns">
        <button data-p="${p.pack_id}" data-s="${c.slot}" data-v="yes" class="${lab.support==='yes'?'sel-yes':''}">支持</button>
        <button data-p="${p.pack_id}" data-s="${c.slot}" data-v="partial" class="${lab.support==='partial'?'sel-part':''}">部分支持</button>
        <button data-p="${p.pack_id}" data-s="${c.slot}" data-v="no" class="${lab.support==='no'?'sel-no':''}">不支持</button>
      </div>
      <textarea class="note" data-p="${p.pack_id}" data-s="${c.slot}" placeholder="备注（可选）">${esc(lab.note || "")}</textarea>
    </div>`;
  }
  html += `</div>`;
  document.getElementById("app").innerHTML = html;
  document.querySelectorAll("button[data-v]").forEach(b => b.onclick = () => { set(b.dataset.p, b.dataset.s, {support: b.dataset.v}); render(); });
  document.querySelectorAll("textarea.note").forEach(t => t.onchange = () => { set(t.dataset.p, t.dataset.s, {note: t.value}); });
  renderProgress();
}
document.getElementById("prev").onclick = () => { if (idx > 0) { idx--; render(); } };
document.getElementById("next").onclick = () => { if (idx < DATA.length - 1) { idx++; render(); } };
document.getElementById("jumpgo").onclick = () => { const v = parseInt(document.getElementById("jump").value, 10); if (!isNaN(v) && v >= 1 && v <= DATA.length) { idx = v - 1; render(); } };
document.getElementById("export").onclick = () => {
  const d = answeredQ(), t = totalQ();
  if (d < t && !confirm("还有 " + (t - d) + " 个判断未完成，仍要导出吗？")) return;
  const rows = [["pack_id","category","slot","claim","cited_ids","human_support","notes"]];
  for (const p of DATA) for (const c of p.claims) {
    const lab = get(p.pack_id, c.slot);
    rows.push([p.pack_id, p.category, c.slot, c.claim, c.review_ids.join("|"), lab.support || "", lab.note || ""]);
  }
  const csv = rows.map(r => r.map(x => '"' + String(x).replace(/"/g, '""') + '"').join(",")).join("\n");
  const blob = new Blob(["﻿" + csv], {type:"text/csv;charset=utf-8"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = NAME + "_human_audit.csv"; a.click();
};
render();
</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="baseline_primary")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else OUT_BASE / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    packs = {p["pack_id"]: p for p in manifest["packs"]}
    by_cat = defaultdict(list)
    for p in manifest["packs"]:
        by_cat[p["category"]].append(p["pack_id"])
    rng = random.Random(PACK_SEED)
    for c in sorted(by_cat):
        rng.shuffle(by_cat[c])
    selected = []
    for c in sorted(by_cat):
        selected += by_cat[c][:N_PER_CAT]
        by_cat[c] = by_cat[c][N_PER_CAT:]
    leftovers = sorted(x for c in by_cat for x in by_cat[c])
    selected += rng.sample(leftovers, N_EXTRA)
    selected = sorted(selected)
    assert len(selected) == 40, len(selected)

    # Load review texts.
    import pandas as pd
    df = pd.read_csv(REVIEWS, dtype=str).fillna("")
    text_by_id = {r["review_id"]: r["review_text"] for r in df.to_dict("records")}

    # Load claims per (pack, source).
    claim_map = defaultdict(list)
    for r in load_jsonl(PIPELINE):
        claim_map[(r["pack_id"], "local_pipeline")].append(r)
    for r in load_jsonl(BASELINE):
        claim_map[(r["pack_id"], r["model"])].append(r)

    rng_claim = random.Random(CLAIM_SEED)
    rng_shuffle = random.Random(SHUFFLE_SEED)
    items, key_packs, csv_rows = [], [], []
    by_source = Counter()
    for pid in selected:
        p = packs[pid]
        chosen = []
        for src in SOURCES:
            pool = [c for c in claim_map.get((pid, src), []) if c.get("review_ids")]
            c = rng_claim.choice(pool)
            chosen.append((src, c))
            by_source[src] += 1
        rng_shuffle.shuffle(chosen)
        claims = []
        slots_map = {}
        for slot, (src, c) in zip(["A", "B", "C", "D"], chosen):
            ids = [str(x) for x in c["review_ids"]]
            claims.append({
                "slot": slot, "claim": c["claim"], "review_ids": ids,
                "cited_texts": [text_by_id.get(x, "") for x in ids],
            })
            slots_map[slot] = src
            csv_rows.append({"pack_id": pid, "category": p["category"], "slot": slot,
                             "claim": c["claim"], "cited_ids": "|".join(ids),
                             "human_support": "", "notes": ""})
        items.append({"pack_id": pid, "category": p["category"], "claims": claims})
        key_packs.append({"pack_id": pid, "category": p["category"], "slots": slots_map})

    data_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    nq = len(items) * 4
    html = (HTML_TEMPLATE.replace("__DATA__", data_json).replace("__NAME__", args.name)
            .replace("__NQ__", str(nq)).replace("__NPACKS__", str(len(items))))
    (out_dir / "audit_tool.html").write_text(html, encoding="utf-8")
    with open(out_dir / "audit_sample.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pack_id", "category", "slot", "claim", "cited_ids",
                                          "human_support", "notes"])
        w.writeheader(); w.writerows(csv_rows)
    key = {"name": args.name, "kind": "baseline_e2e", "seed_pack": PACK_SEED,
           "seed_claim": CLAIM_SEED, "seed_shuffle": SHUFFLE_SEED,
           "created": date.today().isoformat(), "n_packs": len(items), "n_claims": nq,
           "sources": SOURCES, "by_source": dict(by_source), "packs": key_packs}
    (out_dir / "audit_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: key[k] for k in ["name", "kind", "seed_pack", "seed_claim", "seed_shuffle",
                                   "created", "n_packs", "n_claims", "sources", "by_source"]}
    summary["pack_ids"] = selected
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = f"""# Blind baseline audit package: {args.name}

- 40 Fresh2 packs × 4 anonymised claims (A–D) = 160 claims / 160 judgments.
- Sources: local_pipeline, deepseek-v4.1-flash-1214, qwen3.8-flash, kimi-k3.1-pro
  (source hidden; 4 claims per pack shuffled).
- For each claim judge: 被引用的评论是否直接支持这句话（支持 / 部分支持 / 不支持）.
- Open `audit_tool.html` in a browser, progress autosaves; click 导出 CSV when done
  (file `{args.name}_human_audit.csv`). Time estimate ~1–1.5 h (160 claims).
- Do not edit `audit_key.json` (server-only slot→source mapping).
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
