"""Prepare a fresh-claim blind audit for Rerank-Repair on the 69 unaudited
claims (P1 replication).

Selects 50 of the 69 remaining claims (stratified round-robin by category, seed
20261216).  For each claim, shows the original claim and the pre-registered
primary Rerank-Repair output as two unlabeled versions A/B in random order
(unchanged claims show one version).  The annotator labels support for each
version and whether the two versions preserve the same meaning; the mapping
of A/B to original/primary is hidden in the UI and stored only in the export.

Outputs (server-only; contain raw review texts):
  results/gpu_upgrade/rerank_repair/fresh_audit_summary.json
  results/gpu_upgrade/rerank_repair/fresh_audit_sample.json
  results/gpu_upgrade/rerank_repair/fresh_audit_sample.csv
  results/gpu_upgrade/rerank_repair/audit_tool_rerank_fresh.html
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/gpu_upgrade/rerank_repair"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
SELECTED = RDIR / "selected_per_claim.jsonl"
OUT_SUMMARY = RDIR / "fresh_audit_summary.json"
OUT_SAMPLE = RDIR / "fresh_audit_sample.json"
OUT_CSV = RDIR / "fresh_audit_sample.csv"
OUT_HTML = RDIR / "audit_tool_rerank_fresh.html"
SEED = 20261216
N_SAMPLE = 50


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def esc(s: str) -> str:
    return (str(s or "").replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def round_robin(items: list[dict], k: int, rng: random.Random) -> list[dict]:
    by = defaultdict(list)
    for x in items:
        by[x["category"]].append(x)
    cats = sorted(by)
    for c in cats:
        rng.shuffle(by[c])
    out = []
    while len(out) < k and any(by[c] for c in cats):
        for c in cats:
            if by[c] and len(out) < k:
                out.append(by[c].pop())
    return out


def main() -> None:
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    rows = {int(r["claim_id"]): r for r in load_jsonl(SELECTED)}
    rem = [{"claim_id": cid, "category": rows[cid].get("category", "")}
           for cid, r in rows.items() if r.get("is_remaining")]
    rng = random.Random(SEED)
    picked = round_robin(rem, N_SAMPLE, rng)
    picked_ids = [x["claim_id"] for x in picked]
    print("remaining", len(rem), "sampled", len(picked_ids),
          "cats", dict(Counter(x["category"] for x in picked)))

    items, csv_rows = [], []
    n_changed = 0
    for cid in picked_ids:
        c = claims[cid]
        r = rows[cid]
        pool = c["pool_by_id"]
        orig = {"claim": c["claim"], "review_ids": [str(x) for x in c.get("cited_ids", [])]}
        prim = {"claim": r["primary"]["claim"], "review_ids": [str(x) for x in r["primary"]["review_ids"]]}
        changed = bool(r.get("primary_is_change"))
        n_changed += int(changed)
        if changed:
            # randomize A/B; store hidden mapping
            if rng.random() < 0.5:
                slot_a, slot_b = orig, prim
                a_is_orig = True
            else:
                slot_a, slot_b = prim, orig
                a_is_orig = False
            versions = {"A": slot_a, "B": slot_b}
        else:
            slot_a = orig
            a_is_orig = True
            versions = {"A": slot_a, "B": None}

        def pack(v):
            if v is None:
                return None
            ids = [str(x) for x in v["review_ids"]]
            return {
                "claim": v["claim"], "review_ids": ids,
                "cited_texts": [pool.get(x, {}).get("text", "") for x in ids],
            }
        item = {
            "claim_id": cid, "category": rows[cid].get("category", c.get("category", "")),
            "changed": changed,
            "versions": {"A": pack(versions["A"]), "B": pack(versions["B"])},
            "a_is_original": a_is_orig,  # hidden in UI; used only in export
        }
        items.append(item)
        csv_rows.append({
            "claim_id": cid, "category": item["category"], "changed": changed,
            "a_is_original": a_is_orig,
            "claim_A": versions["A"]["claim"],
            "ids_A": "|".join(str(x) for x in versions["A"]["review_ids"]),
            "claim_B": versions["B"]["claim"] if versions["B"] else "",
            "ids_B": "|".join(str(x) for x in versions["B"]["review_ids"]) if versions["B"] else "",
            "human_support_A": "", "human_support_B": "",
            "human_preserved_pair": "", "notes": "",
        })

    payload = {
        "meta": {
            "title": "Rerank-Repair 新鲜 claim 盲审（50 条未人审 claim）",
            "n_remaining": len(rem), "n_sampled": len(items),
            "n_changed": n_changed, "n_unchanged": len(items) - n_changed,
            "seed": SEED,
            "note": "A/B order randomized; method hidden. For unchanged claims only one version shown. "
                    "Annotator labels support for each version and whether the two versions preserve the same meaning.",
        },
        "items": items,
    }
    OUT_SAMPLE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader(); w.writerows(csv_rows)
    summary = {
        "n_remaining": len(rem), "n_sampled": len(items),
        "n_changed": n_changed, "n_unchanged": len(items) - n_changed,
        "sampled_category_counts": dict(Counter(x["category"] for x in picked)),
        "note": "Only 50 of 69 remaining claims; same annotator; not a new corpus, but a held-out split not used in prior human audits.",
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
 main {{ max-width:1000px; margin:0 auto; padding:18px 20px; }}
 .hint {{ background:#eff6ff; border:1px solid #bfdbfe; color:#1e3a8a; padding:8px 10px;
          border-radius:8px; font-size:13px; margin-bottom:12px; line-height:1.5; }}
 .card {{ background:#fff; border:1px solid var(--line); border-radius:10px;
          padding:12px 14px; margin:10px 0; }}
 .card h3 {{ font-size:13px; margin:0 0 6px; color:var(--accent); }}
 .claim-text {{ font-size:15.5px; line-height:1.5; margin-bottom:8px; }}
 .ids {{ font-size:12px; color:var(--muted); }}
 .reviews pre {{ white-space:pre-wrap; background:#f3f4f6; padding:8px; border-radius:6px;
                 font-family:inherit; font-size:12.5px; line-height:1.45; margin:6px 0; }}
 .btns {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; }}
 button {{ border:1px solid var(--line); background:#fff; border-radius:8px;
           padding:7px 12px; font-size:13px; cursor:pointer; }}
 button:hover {{ border-color:var(--accent); }}
 button.sel-yes {{ background:#dcfce7; border-color:var(--yes); color:var(--yes); font-weight:600; }}
 button.sel-part {{ background:#fef3c7; border-color:var(--part); color:var(--part); font-weight:600; }}
 button.sel-no {{ background:#fee2e2; border-color:var(--no); color:var(--no); font-weight:600; }}
 .preserve {{ margin-top:10px; font-size:13px; color:#374151; }}
 .nav {{ position:fixed; bottom:0; left:0; right:0; background:#fff; border-top:1px solid var(--line);
         padding:10px 20px; display:flex; gap:10px; justify-content:center; z-index:20; }}
 .nav button {{ padding:9px 18px; }}
 .note {{ width:100%; margin-top:10px; padding:8px; border:1px solid var(--line);
          border-radius:6px; font-family:inherit; font-size:13px; }}
 .meta {{ color:var(--muted); font-size:13px; margin-bottom:6px; }}
</style></head>
<body>
<header>
  <h1>{esc(payload['meta']['title'])}</h1>
  <div class="sub" id="progress">0 / {len(items)} 条</div>
  <div class="bar"><div id="barfill"></div></div>
</header>
<main>
  <div class="hint">
    每条 claim 展示 1–2 个盲版本（A/B 顺序随机，不告诉你哪个是原版、哪个是修复版；未改动时只显示一个版本）。
    对每个版本判断“该 claim 是否被它引用的评论支持”：支持 / 部分支持 / 不支持。
    若有两个版本，再判断“两版是否保持相同含义（方面、极性、强度/范围未变）”：保持 / 改变。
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
const DATA = {data_json};
const STORE = "rerank_fresh_audit_v1";
let state = JSON.parse(localStorage.getItem(STORE) || "{{}}");
let idx = 0;
function get(cid) {{ return state[String(cid)] || {{}}; }}
function set(cid, patch) {{
  state[String(cid)] = Object.assign({{}}, get(cid), patch);
  localStorage.setItem(STORE, JSON.stringify(state));
  renderProgress();
}}
function esc(s) {{ return (s || "").replace(/[&<>"]/g, x => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[x])); }}
function total() {{ return DATA.items.length; }}
function isDone(it) {{
  const s = get(it.claim_id);
  if (it.changed) return s.supportA && s.supportB && s.preserved;
  return !!s.supportA;
}}
function renderProgress() {{
  let n = 0; for (const it of DATA.items) if (isDone(it)) n++;
  document.getElementById("progress").textContent = n + " / " + total() + " 条";
  document.getElementById("barfill").style.width = (100 * n / Math.max(total(), 1)) + "%";
}}
function card(it, slot) {{
  const v = it.versions[slot];
  const s = get(it.claim_id);
  const key = slot === "A" ? "supportA" : "supportB";
  return `<div class="card">
    <h3>版本 ${{slot}}</h3>
    <div class="claim-text">${{esc(v.claim)}}</div>
    <div class="ids">引用：${{esc((v.review_ids||[]).join(", ") || "（无）")}}</div>
    <details class="reviews" open><summary>查看该版本引用的评论原文（${{(v.review_ids||[]).length}} 条）</summary>
      ${{(v.cited_texts||[]).map((t,i)=>`<pre>[${{esc(v.review_ids[i])}}] ${{esc(t)}}</pre>`).join("")}}
    </details>
    <div class="btns">
      <button data-s="${{key}}" data-x="yes" class="${{s[key]==='yes'?'sel-yes':''}}">支持</button>
      <button data-s="${{key}}" data-x="partial" class="${{s[key]==='partial'?'sel-part':''}}">部分支持</button>
      <button data-s="${{key}}" data-x="no" class="${{s[key]==='no'?'sel-no':''}}">不支持</button>
    </div>
  </div>`;
}}
function render() {{
  const it = DATA.items[idx];
  const s = get(it.claim_id);
  let html = `<div class="meta">第 ${{idx+1}} / ${{total()}} 条 · ${{esc(it.category)}} · id ${{it.claim_id}}</div>`;
  html += card(it, "A");
  if (it.versions.B) html += card(it, "B");
  if (it.changed) {{
    html += `<div class="card preserve" style="margin-top:10px">
      <b>两版是否保持相同含义（方面、极性、强度/范围未变）？</b><br>
      <div class="btns">
        <button data-p="yes" class="${{s.preserved==='yes'?'sel-yes':''}}">保持</button>
        <button data-p="no" class="${{s.preserved==='no'?'sel-no':''}}">改变</button>
      </div>
    </div>`;
  }}
  html += `<textarea class="note" id="note" placeholder="备注（可选）">${{esc(s.note || "")}}</textarea>`;
  document.getElementById("app").innerHTML = html;
  document.querySelectorAll("button[data-x]").forEach(b => b.onclick = () => {{
    const p = {{}}; p[b.dataset.s] = b.dataset.x; set(it.claim_id, p); render();
  }});
  document.querySelectorAll("button[data-p]").forEach(b => b.onclick = () => {{ set(it.claim_id, {{preserved: b.dataset.p}}); render(); }});
  const note = document.getElementById("note");
  if (note) note.onchange = (e) => set(it.claim_id, {{note: e.target.value}});
  renderProgress();
}}
document.getElementById("prev").onclick = () => {{ if (idx > 0) {{ idx--; render(); }} }};
document.getElementById("next").onclick = () => {{ if (idx < DATA.items.length - 1) {{ idx++; render(); }} }};
document.getElementById("export").onclick = () => {{
  const rows = [["claim_id","category","changed","a_is_original","claim_A","ids_A","claim_B","ids_B","human_support_A","human_support_B","human_preserved_pair","notes"]];
  for (const it of DATA.items) {{
    const s = get(it.claim_id);
    const A = it.versions.A, B = it.versions.B;
    rows.push([it.claim_id, it.category, it.changed, it.a_is_original,
      A.claim, (A.review_ids||[]).join("|"),
      B ? B.claim : "", B ? (B.review_ids||[]).join("|") : "",
      s.supportA || "", s.supportB || "", s.preserved || "", s.note || ""]);
  }}
  const csv = rows.map(r => r.map(x => '"' + String(x).replace(/"/g, '""') + '"').join(",")).join("\\n");
  const blob = new Blob(["\\ufeff" + csv], {{type: "text/csv;charset=utf-8"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "human_audit_rerank_fresh.csv"; a.click();
}};
render();
</script></body></html>"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", OUT_SUMMARY, OUT_SAMPLE, OUT_CSV, OUT_HTML)


if __name__ == "__main__":
    main()
