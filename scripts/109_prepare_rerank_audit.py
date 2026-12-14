"""Prepare the Rerank-Repair human audit on audit B's 50 claims.

Selection is done with A-only 3C features (B never used to train the selector),
using the pre-registered primary selector (min over Qwen/CE/3C; hard drift
guards; original fallback), plus two pre-registered baselines:
  * single_shot  : old rewrite/recite candidate (faithful_repair_bert.json)
  * ce_argmax    : guarded CE-only best-of-N selector
Only conditions whose selected candidate differs from the original need new
human labels; unchanged conditions reuse the original B human label.

Outputs (server-side; raw review texts for audit stay server-only):
  results/gpu_upgrade/rerank_repair/b_selection_summary.json
  results/gpu_upgrade/rerank_repair/b_conditions.json
  results/gpu_upgrade/rerank_repair/b_audit_sample.json
  results/gpu_upgrade/rerank_repair/b_audit_sample.csv
  results/gpu_upgrade/rerank_repair/audit_tool_rerank.html
"""
from __future__ import annotations

import csv
import json
import random
import re
import sys
import importlib.util
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RDIR = ROOT / "results/gpu_upgrade/rerank_repair"
SCORED = RDIR / "scored_candidates_final.jsonl"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
OUT_SUMMARY = RDIR / "b_selection_summary.json"
OUT_CONDITIONS = RDIR / "b_conditions.json"
OUT_SAMPLE = RDIR / "b_audit_sample.json"
OUT_CSV = RDIR / "b_audit_sample.csv"
OUT_HTML = RDIR / "audit_tool_rerank.html"
SEED = 20261214

spec = importlib.util.spec_from_file_location("m107", ROOT / "scripts/107_select_rerank.py")
m107 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m107)

CONDITIONS = ["primary_rerank", "single_shot", "ce_argmax"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def esc(s: str) -> str:
    return (str(s or "").replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def main() -> None:
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    b_rows = [r for r in csv.DictReader(open(HUMAN_B, encoding="utf-8-sig"))
              if r["version"] == "original"]
    b_ids = sorted(int(r["claim_id"]) for r in b_rows)
    human_orig = {int(r["claim_id"]): (r.get("human_support") or "").strip().lower()
                  for r in b_rows}
    cat_by_id = {int(r["claim_id"]): r.get("category", "") for r in b_rows}

    rows = load_jsonl(SCORED)
    by = defaultdict(list)
    for r in rows:
        r = dict(r)
        r["three_p_yes"] = r.get("three_a_p_yes", 0.0)
        r["three_expected"] = r.get("three_a_expected", 0.0)
        by[int(r["claim_id"])].append(r)
    for cid, cs in by.items():
        orig = next(x for x in cs if x.get("action") == "original")
        for x in cs:
            x["_drift"] = m107.drift(orig["claim"], orig["review_ids"], x["claim"], x["review_ids"])

    # Select for each B claim and each condition.
    cond_rows = []
    selection_counts = {}
    for cond in CONDITIONS:
        picks = []
        for cid in b_ids:
            cs = by[cid]
            orig = next(x for x in cs if x.get("action") == "original")
            sel = m107.pick_selector(cs, cond)
            changed = m107.is_change(orig, sel)
            picks.append({
                "claim_id": cid, "category": cat_by_id.get(cid, claims[cid].get("category", "")),
                "selector": cond, "is_change": changed,
                "original_claim": orig["claim"], "original_ids": orig["review_ids"],
                "original_human_support": human_orig.get(cid, ""),
                "cand_id": sel.get("cand_id"), "action": sel.get("action"),
                "claim": sel.get("claim", ""), "review_ids": sel.get("review_ids", []),
                "qwen_supported": bool(sel.get("qwen_supported")),
                "ce_mean": sel.get("ce_mean"), "ce_min": sel.get("ce_min"),
                "three_p_yes": sel.get("three_p_yes"),
                "three_a_p_yes": sel.get("three_a_p_yes"),
                "guard_pass": sel.get("_drift", {}).get("guard_pass"),
                "weakening": sel.get("_drift", {}).get("weakening"),
                "strengthening": sel.get("_drift", {}).get("strengthening"),
                "aspect_ok": sel.get("_drift", {}).get("aspect_ok"),
                "numbers_ok": sel.get("_drift", {}).get("numbers_ok"),
                "len_ratio": sel.get("_drift", {}).get("len_ratio"),
                "reason": sel.get("reason", ""),
            })
        cond_rows.extend(picks)
        changed = [p for p in picks if p["is_change"]]
        selection_counts[cond] = {
            "n_claims": len(picks), "n_changed": len(changed),
            "changed_actions": dict(Counter(p["action"] for p in changed)),
            "changed_guard_violations": sum(1 for p in changed if not p["guard_pass"]),
            "changed_weakening": sum(1 for p in changed if p["weakening"]),
        }
        print(cond, selection_counts[cond], flush=True)

    OUT_CONDITIONS.write_text(json.dumps({
        "meta": {"note": "B claims only; selection uses A-only 3C; original labels from human_audit_b.csv"},
        "conditions": cond_rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build audit items: group changed candidates per claim, dedupe identical candidate text+ids.
    by_claim_cond = defaultdict(dict)
    for r in cond_rows:
        if r["is_change"]:
            by_claim_cond[r["claim_id"]][r["selector"]] = r

    rng = random.Random(SEED)
    audit_items = []
    audit_csv_rows = []
    for cid in b_ids:
        if cid not in by_claim_cond:
            continue
        c = claims[cid]
        pool = c["pool_by_id"]
        # dedupe identical candidate text+ids within a claim; keep mapping conditions
        uniq = []
        for cond in CONDITIONS:
            if cond not in by_claim_cond[cid]:
                continue
            r = by_claim_cond[cid][cond]
            key = (m107.norm(r["claim"]), tuple(sorted(r["review_ids"])))
            found = None
            for u in uniq:
                if u["key"] == key:
                    found = u
                    break
            if found:
                found["conditions"].append(cond)
            else:
                uniq.append({"key": key, "conditions": [cond], "row": r})
        rng.shuffle(uniq)
        cands = []
        for si, u in enumerate(uniq):
            slot = "ABCDEFG"[si]
            r = u["row"]
            cited_texts = [pool[str(rid)].get("text", "") if str(rid) in pool else "" for rid in r["review_ids"]]
            cands.append({
                "slot": slot,
                "conditions": u["conditions"],
                "cand_id": r["cand_id"],
                "claim": r["claim"],
                "review_ids": r["review_ids"],
                "cited_texts": cited_texts,
                "action": r["action"],
                "qwen_supported": r["qwen_supported"],
                "ce_mean": r["ce_mean"], "three_p_yes": r["three_p_yes"],
                "three_a_p_yes": r.get("three_a_p_yes"),
                "guard_pass": r["guard_pass"],
            })
            audit_csv_rows.append({
                "claim_id": cid, "category": cat_by_id.get(cid, ""), "slot": slot,
                "conditions": "|".join(u["conditions"]), "cand_id": r["cand_id"],
                "claim": r["claim"], "review_ids": "|".join(r["review_ids"]),
                "original_claim": r["original_claim"],
                "original_review_ids": "|".join(r["original_ids"]),
                "original_human_support": r["original_human_support"],
                "human_support": "", "human_preserved": "", "notes": "",
            })
        orig_texts = [pool[str(rid)].get("text", "") if str(rid) in pool else ""
                      for rid in c.get("cited_ids", [])]
        audit_items.append({
            "claim_id": cid,
            "category": cat_by_id.get(cid, c.get("category", "")),
            "original_claim": c["claim"],
            "original_review_ids": c.get("cited_ids", []),
            "original_cited_texts": orig_texts,
            "original_human_support": human_orig.get(cid, ""),
            "candidates": cands,
        })

    payload = {
        "meta": {
            "title": "Rerank-Repair 人审（B 外部 50 claims）",
            "claim_ids": b_ids,
            "n_claims": len(b_ids),
            "n_items_with_changes": len(audit_items),
            "n_judgments": len(audit_csv_rows),
            "conditions": CONDITIONS,
            "seed": SEED,
            "pre_registered_primary": "primary_rerank",
            "primary_endpoint": "strict human support (yes) + preserved on original strict-not-yes; compare with original B human labels; McNemar",
            "note": "Only changed candidates are audited; unchanged conditions reuse original B human_support. Candidate slots are shuffled and condition labels hidden in UI.",
        },
        "items": audit_items,
    }
    OUT_SAMPLE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_csv_rows)

    summary = {
        "n_B_claims": len(b_ids),
        "original_human_support_counts": dict(Counter(human_orig.values())),
        "selection_counts": selection_counts,
        "n_claims_with_any_change": len(audit_items),
        "n_audit_judgments_changed": len(audit_csv_rows),
        "conditions_per_changed_item": dict(Counter(
            len(c["conditions"]) for it in audit_items for c in it["candidates"])),
        "note": "Human labels in b_audit_sample.csv are blank; fill via audit_tool_rerank.html and export.",
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # HTML (adapted from the existing audit tool, but with hidden condition slots).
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
  <div class="sub" id="progress">0 / {len(audit_csv_rows)} 判断</div>
  <div class="bar"><div id="barfill"></div></div>
</header>
<main>
  <div class="hint">
    每页是一条原始 claim 和它被改写/改引用后的候选版本（候选 A/B/C，顺序已打乱，不显示方法名）。
    请判断“该候选 claim 是否被它引用的评论支持”：支持 / 部分支持 / 不支持；
    并判断“候选是否保留了原 claim 的方面、极性和强度（没有变弱/换题）”：保持 / 改变了。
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
const DATA = {json.dumps(payload, ensure_ascii=False)};
const STORE = "rerank_repair_audit_b_v1";
let state = JSON.parse(localStorage.getItem(STORE) || "{{}}");
let idx = 0;
function key(cid, slot) {{ return cid + "::" + slot; }}
function get(cid, slot) {{ return state[key(cid, slot)] || {{}}; }}
function set(cid, slot, patch) {{
  state[key(cid, slot)] = Object.assign({{}}, get(cid, slot), patch);
  localStorage.setItem(STORE, JSON.stringify(state));
  renderProgress();
}}
function total() {{ return DATA.items.reduce((n, it) => n + it.candidates.length, 0); }}
function renderProgress() {{
  let n = 0;
  for (const it of DATA.items) for (const c of it.candidates) {{
    if (get(it.claim_id, c.slot).support) n++;
  }}
  document.getElementById("progress").textContent = n + " / " + total() + " 判断";
  document.getElementById("barfill").style.width = (100 * n / Math.max(total(), 1)) + "%";
}}
function esc(s) {{ return (s || "").replace(/[&<>"]/g, x => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[x])); }}
function render() {{
  const it = DATA.items[idx];
  const app = document.getElementById("app");
  let html = `<div class="claim">
    <h2>${{esc(it.category)}} · claim ${{it.claim_id}}</h2>
    <div class="text">${{esc(it.original_claim)}}</div>
    <div class="reviews"><details><summary>查看原引用评论（${{(it.original_review_ids||[]).length}} 条）</summary>
      ${{(it.original_cited_texts||[]).map(t=>`<pre>${{esc(t)}}</pre>`).join("")}}
    </details></div>
  </div>`;
  for (const c of it.candidates) {{
    const lab = get(it.claim_id, c.slot);
    html += `<div class="card">
      <h3>候选 ${{c.slot}}</h3>
      <div class="claim-text">${{esc(c.claim)}}</div>
      <div class="ids">引用：${{esc((c.review_ids||[]).join(", ") || "（无）")}}</div>
      <details class="reviews"><summary>查看候选引用评论原文</summary>
        ${{(c.cited_texts||[]).map(t=>`<pre>${{esc(t)}}</pre>`).join("")}}
      </details>
      <div class="btns">
        <button data-c="${{it.claim_id}}" data-s="${{c.slot}}" data-x="yes" class="${{lab.support==='yes'?'sel-yes':''}}">支持</button>
        <button data-c="${{it.claim_id}}" data-s="${{c.slot}}" data-x="partial" class="${{lab.support==='partial'?'sel-part':''}}">部分支持</button>
        <button data-c="${{it.claim_id}}" data-s="${{c.slot}}" data-x="no" class="${{lab.support==='no'?'sel-no':''}}">不支持</button>
      </div>
      <div class="preserve">是否保留原 claim 的方面/极性/强度：
        <button data-c="${{it.claim_id}}" data-s="${{c.slot}}" data-p="yes" class="${{lab.preserved==='yes'?'sel-yes':''}}">保持</button>
        <button data-c="${{it.claim_id}}" data-s="${{c.slot}}" data-p="no" class="${{lab.preserved==='no'?'sel-no':''}}">改变了</button>
      </div>
    </div>`;
  }}
  html += `<textarea class="note" id="note" placeholder="备注（可选）">${{esc(get(it.claim_id,"note").note || "")}}</textarea>`;
  app.innerHTML = html;
  document.querySelectorAll("button[data-x]").forEach(b => b.onclick = () => {{
    set(Number(b.dataset.c), b.dataset.s, {{support: b.dataset.x}}); render();
  }});
  document.querySelectorAll("button[data-p]").forEach(b => b.onclick = () => {{
    set(Number(b.dataset.c), b.dataset.s, {{preserved: b.dataset.p}}); render();
  }});
  document.getElementById("note").onchange = (e) => set(it.claim_id, "note", {{note: e.target.value}});
  renderProgress();
}}
document.getElementById("prev").onclick = () => {{ if (idx > 0) {{ idx--; render(); }} }};
document.getElementById("next").onclick = () => {{ if (idx < DATA.items.length - 1) {{ idx++; render(); }} }};
document.getElementById("export").onclick = () => {{
  const rows = [["claim_id","category","slot","conditions","cand_id","claim","review_ids","original_claim","original_review_ids","original_human_support","human_support","human_preserved","notes"]];
  for (const it of DATA.items) for (const c of it.candidates) {{
    const lab = get(it.claim_id, c.slot);
    rows.push([it.claim_id, it.category, c.slot, (c.conditions||[]).join("|"), c.cand_id, c.claim,
      (c.review_ids||[]).join("|"), it.original_claim, (it.original_review_ids||[]).join("|"),
      it.original_human_support, lab.support || "", lab.preserved || "", get(it.claim_id,"note").note || ""]);
  }}
  const csv = rows.map(r => r.map(x => '"' + String(x).replace(/"/g, '""') + '"').join(",")).join("\\n");
  const blob = new Blob(["\\ufeff" + csv], {{type: "text/csv;charset=utf-8"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "human_audit_rerank_b.csv"; a.click();
}};
render();
</script></body></html>"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", OUT_CONDITIONS, OUT_SAMPLE, OUT_CSV, OUT_HTML)


if __name__ == "__main__":
    main()
