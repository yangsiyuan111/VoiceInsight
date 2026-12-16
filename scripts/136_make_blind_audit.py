"""Build a blind 5-version human-audit package (HTML tool + CSV template + key).

Designed for two purposes:
  1. second independent annotator on the existing A/B audit claims (IAA);
  2. full census audit of the 69 cited claims not covered by A/B;
  3. blind audit of a Fresh2 confirmation sample.

Blinding:
  - The annotator sees the original claim plus four anonymous versions
    `版本 1` .. `版本 4` in a per-claim random order.  Version identities
    (P1_remove / P2_replace / P3_paraphrase / P4_weaken), judge predictions and
    the first annotator's labels are NOT embedded in the HTML.
  - The slot -> version mapping is written only to `audit_key.json` on the
    server, and the exported CSV uses the anonymous slots.  The analysis script
    joins the two via `audit_key.json`.
  - `human_preserved` is asked only when the version text differs from the
    original claim (normally P3_paraphrase / P4_weaken).

Outputs under research/<source>/.../audit_packages/<name>/:
  audit_tool.html    standalone annotation UI (contains review texts; server-only)
  audit_sample.csv   blank CSV template (claim text + cited ids; server-only)
  audit_key.json     hidden slot -> version mapping + metadata (server-only)
  summary.json       counts only (safe to commit)
  README.md          instructions for the annotator

Run from the repo root on the server, e.g.:
  python scripts/136_make_blind_audit.py --source cra --mode ab --name second_ab
  python scripts/136_make_blind_audit.py --source cra --mode remaining --name census_remaining
  python scripts/136_make_blind_audit.py --source fresh2 --mode sample --n-claims 100 \
      --seed 20261218 --name fresh2_primary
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
VERSIONS = ["P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
SLOTS = ["v1", "v2", "v3", "v4", "v5"]  # v1..v4 used; v5 reserved

SOURCE_DIRS = {
    "cra": {
        "claims": ROOT / "research/cra_pilot/data/claims.jsonl",
        "perturbations": ROOT / "research/cra_pilot/data/perturbations.jsonl",
        "out": ROOT / "research/cra_pilot/data/audit_packages",
        "a_candidates": [ROOT / "research/cra_pilot/data/human_audit.csv",
                         ROOT / "research/cra_pilot/human_audit.csv"],
        "b_candidates": [ROOT / "research/cra_pilot/data/human_audit_b.csv",
                         ROOT / "research/cra_pilot/human_audit_b.csv"],
    },
    "fresh2": {
        "claims": ROOT / "research/fresh2/data/claims.jsonl",
        "perturbations": ROOT / "research/fresh2/data/perturbations.jsonl",
        "out": ROOT / "research/fresh2/audit_packages",
        "a_candidates": [],
        "b_candidates": [],
    },
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def find_first(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def claim_ids_from_csv(path: Path | None) -> set[int]:
    if not path:
        return set()
    out = set()
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                out.add(int(r["claim_id"]))
            except Exception:  # noqa: BLE001
                pass
    return out


def round_robin(items: list[dict], k: int, rng: random.Random, key_fields=("category",)) -> list[dict]:
    by = defaultdict(list)
    for x in items:
        by[tuple(str(x.get(f, "")) for f in key_fields)].append(x)
    keys = sorted(by)
    for kk in keys:
        rng.shuffle(by[kk])
    out = []
    while len(out) < k and any(by[kk] for kk in keys):
        for kk in keys:
            if by[kk] and len(out) < k:
                out.append(by[kk].pop())
    return out


def esc(s: str) -> str:
    return (str(s or "").replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>盲审工具 · __NAME__</title>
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
  main { max-width:1000px; margin:0 auto; padding:18px 20px 90px; }
  .hint { background:#eff6ff; border:1px solid #bfdbfe; color:#1e3a8a; padding:9px 11px;
          border-radius:8px; font-size:13px; margin-bottom:12px; line-height:1.55; }
  .claim { background:#fff; border:1px solid var(--line); border-radius:10px;
           padding:14px 16px; margin-bottom:14px; }
  .claim h2 { font-size:14px; color:var(--muted); margin:0 0 6px; font-weight:600; }
  .claim .text { font-size:17px; line-height:1.55; }
  .reviews { margin-top:8px; font-size:13px; color:#374151; }
  .reviews details { margin-top:6px; }
  .reviews pre { white-space:pre-wrap; background:#f3f4f6; padding:8px; border-radius:6px;
                 font-family:inherit; font-size:12.5px; line-height:1.45; }
  .card { background:#fff; border:1px solid var(--line); border-radius:10px;
          padding:12px 14px; margin:10px 0; }
  .card h3 { font-size:13px; margin:0 0 6px; color:var(--accent); }
  .card .claim-text { font-size:15px; line-height:1.5; margin-bottom:6px; }
  .card .ids { font-size:12px; color:var(--muted); }
  .btns { display:flex; gap:8px; flex-wrap:wrap; margin-top:8px; }
  button { border:1px solid var(--line); background:#fff; border-radius:8px;
           padding:7px 12px; font-size:13px; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button.sel-yes { background:#dcfce7; border-color:var(--yes); color:var(--yes); font-weight:600; }
  button.sel-part { background:#fef3c7; border-color:var(--part); color:var(--part); font-weight:600; }
  button.sel-no { background:#fee2e2; border-color:var(--no); color:var(--no); font-weight:600; }
  .preserve { margin-top:8px; padding-top:6px; border-top:1px dashed var(--line); font-size:13px; color:var(--muted); }
  .preserve .q { margin-bottom:5px; }
  .nav { position:fixed; bottom:0; left:0; right:0; background:#fff; border-top:1px solid var(--line);
         padding:10px 20px; display:flex; gap:10px; justify-content:center; align-items:center; flex-wrap:wrap; }
  .nav button { padding:9px 16px; }
  .nav input[type=number] { width:76px; padding:7px; border:1px solid var(--line); border-radius:6px; }
  .note { width:100%; margin-top:10px; padding:8px; border:1px solid var(--line);
          border-radius:6px; font-family:inherit; font-size:13px; }
  .pill { font-size:12px; color:var(--muted); margin-left:8px; }
</style>
</head>
<body>
<header>
  <h1>盲审工具 · __NAME__</h1>
  <div class="sub" id="progress">0 / __NQ__ 判断</div>
  <div class="bar"><div id="barfill"></div></div>
</header>
<main>
  <div class="hint">
    <b>怎么标：</b>每条 claim 有一个“原始版本”和四个带引用变动的版本（匿名“版本 1–4”，顺序随机，不显示来源）。<br>
    1) 对每个版本判断：<b>被引用的评论是否直接支持这句话</b>（支持 / 部分支持 / 不支持）。若“没有引用”，通常判不支持，除非你认为纯 claim 无需引用也成立（按“部分支持”或“不支持”均可，请在备注说明）。<br>
    2) 对措辞与原句不同的版本，再判断：<b>意思是否保持</b>（方面与正负方向不变、没有凭空添加或歪曲信息；把结论说得更保守/更弱仍算“保持”；换了方面、改了方向或歪曲了信息算“改变了”）。<br>
    进度自动保存在本浏览器；换电脑/清缓存前请先导出 CSV。
  </div>
  <div id="app"></div>
  <div class="nav">
    <button id="prev">上一页</button>
    <input type="number" id="jump" min="1" max="__NCLAIMS__" placeholder="题号">
    <button id="jumpgo">跳转</button>
    <button id="next">下一页</button>
    <button id="export">导出 CSV</button>
    <span class="pill" id="savepill"></span>
  </div>
</main>
<script>
const DATA = __DATA__;
const NAME = "__NAME__";
const STORE = "blind_audit_" + NAME;
let state = JSON.parse(localStorage.getItem(STORE) || "{}");
let idx = 0;

function key(cid, itemKey) { return cid + "::" + itemKey; }
function get(cid, itemKey) { return state[key(cid, itemKey)] || {}; }
function set(cid, itemKey, patch) {
  state[key(cid, itemKey)] = Object.assign({}, get(cid, itemKey), patch);
  localStorage.setItem(STORE, JSON.stringify(state));
  renderProgress();
}
function totalQuestions() {
  let n = 0;
  for (const c of DATA) for (const it of c.items) { n++; if (it.needs_preserved) n++; }
  return n;
}
function answeredQuestions() {
  let n = 0;
  for (const c of DATA) for (const it of c.items) {
    const lab = get(c.claim_id, it.key);
    if (lab.support) n++;
    if (it.needs_preserved && lab.preserved) n++;
  }
  return n;
}
function renderProgress() {
  const tot = totalQuestions(), done = answeredQuestions();
  document.getElementById("progress").textContent = done + " / " + tot + " 判断";
  document.getElementById("barfill").style.width = (100 * done / Math.max(tot, 1)) + "%";
  document.getElementById("savepill").textContent = "已自动保存";
}
function esc(s) { return (s || "").replace(/[&<>"]/g, x => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[x])); }
function render() {
  const c = DATA[idx];
  document.getElementById("jump").value = idx + 1;
  const app = document.getElementById("app");
  let html = `<div class="claim">
    <h2>${esc(c.category)} · claim ${c.claim_id}（第 ${idx + 1} / ${DATA.length} 题）</h2>
    <div class="text">原始版本：${esc(c.original_claim)}</div>
    <div class="ids">原始引用：${esc((c.original_ids || []).join(", ") || "（无）")}</div>
  </div>`;
  for (const it of c.items) {
    const lab = get(c.claim_id, it.key);
    const label = it.key === "original" ? "原始版本" : it.label;
    html += `<div class="card">
      <h3>${esc(label)}</h3>
      <div class="claim-text">${esc(it.claim)}</div>
      <div class="ids">引用：${esc((it.ids || []).join(", ") || "（无）")}</div>
      <div class="reviews"><details><summary>查看引用评论原文（${(it.texts || []).length} 条）</summary>
        ${(it.texts || []).map((t, i) => `<pre>[${esc((it.ids || [])[i] || "")}] ${esc(t)}</pre>`).join("") || "<pre>（无引用）</pre>"}
      </details></div>
      <div class="btns">
        <button data-ck="${c.claim_id}" data-k="${it.key}" data-s="yes" class="${lab.support === 'yes' ? 'sel-yes' : ''}">支持</button>
        <button data-ck="${c.claim_id}" data-k="${it.key}" data-s="partial" class="${lab.support === 'partial' ? 'sel-part' : ''}">部分支持</button>
        <button data-ck="${c.claim_id}" data-k="${it.key}" data-s="no" class="${lab.support === 'no' ? 'sel-no' : ''}">不支持</button>
      </div>
      ${it.needs_preserved ? `<div class="preserve">
        <div class="q">与原始版本相比，这段改写的<b>意思是否保持</b>？</div>
        <div class="btns">
          <button data-ck="${c.claim_id}" data-k="${it.key}" data-p="yes" class="${lab.preserved === 'yes' ? 'sel-yes' : ''}">保持</button>
          <button data-ck="${c.claim_id}" data-k="${it.key}" data-p="no" class="${lab.preserved === 'no' ? 'sel-no' : ''}">改变了</button>
        </div>
      </div>` : ""}
    </div>`;
  }
  html += `<textarea class="note" id="note" placeholder="备注（可选）">${esc(get(c.claim_id, "original").note || "")}</textarea>`;
  app.innerHTML = html;
  document.querySelectorAll("button[data-s]").forEach(b => b.onclick = () => {
    set(Number(b.dataset.ck), b.dataset.k, {support: b.dataset.s});
    render();
  });
  document.querySelectorAll("button[data-p]").forEach(b => b.onclick = () => {
    set(Number(b.dataset.ck), b.dataset.k, {preserved: b.dataset.p});
    render();
  });
  document.getElementById("note").onchange = (e) => {
    state[key(c.claim_id, "original")] = Object.assign({}, get(c.claim_id, "original"), {note: e.target.value});
    localStorage.setItem(STORE, JSON.stringify(state));
  };
  renderProgress();
}
document.getElementById("prev").onclick = () => { if (idx > 0) { idx--; render(); } };
document.getElementById("next").onclick = () => { if (idx < DATA.length - 1) { idx++; render(); } };
document.getElementById("jumpgo").onclick = () => {
  const v = parseInt(document.getElementById("jump").value, 10);
  if (!isNaN(v) && v >= 1 && v <= DATA.length) { idx = v - 1; render(); }
};
document.getElementById("export").onclick = () => {
  const tot = totalQuestions(), done = answeredQuestions();
  if (done < tot && !confirm("还有 " + (tot - done) + " 个判断未完成，仍要导出吗？")) return;
  const rows = [["claim_id", "category", "slot", "claim", "cited_ids", "human_support", "human_preserved", "notes"]];
  for (const c of DATA) {
    const note = get(c.claim_id, "original").note || "";
    for (const it of c.items) {
      const lab = get(c.claim_id, it.key);
      rows.push([c.claim_id, c.category, it.key, it.claim, (it.ids || []).join("|"),
        lab.support || "", it.needs_preserved ? (lab.preserved || "") : "", note]);
    }
  }
  const csv = rows.map(r => r.map(x => '"' + String(x).replace(/"/g, '""') + '"').join(",")).join("\n");
  const blob = new Blob(["﻿" + csv], {type: "text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = NAME + "_human_audit.csv";
  a.click();
};
render();
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["cra", "fresh2"], default="cra")
    ap.add_argument("--mode", choices=["ab", "remaining", "sample", "all"], default="ab")
    ap.add_argument("--name", default="")
    ap.add_argument("--n-claims", type=int, default=0, help="0 = all eligible")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--exclude-key", default="", help="audit_key.json whose claims should be excluded (e.g. already-audited subset)")
    args = ap.parse_args()

    cfg = SOURCE_DIRS[args.source]
    claims_path: Path = cfg["claims"]
    pert_path: Path = cfg["perturbations"]
    out_base: Path = Path(args.out_dir) if args.out_dir else cfg["out"]
    name = args.name or f"{args.source}_{args.mode}"
    out_dir = out_base / name
    out_dir.mkdir(parents=True, exist_ok=True)

    claims = {int(c["claim_id"]): c for c in load_jsonl(claims_path)}
    perts = {(int(r["claim_id"]), r["perturbation"]): r for r in load_jsonl(pert_path)}

    a_path = find_first(cfg["a_candidates"])
    b_path = find_first(cfg["b_candidates"])
    a_ids = claim_ids_from_csv(a_path)
    b_ids = claim_ids_from_csv(b_path)

    if args.mode == "ab":
        eligible = [claims[cid] for cid in sorted((a_ids | b_ids) & set(claims))]
        for c in eligible:
            c["_batch"] = "A" if c["claim_id"] in a_ids else "B"
    elif args.mode == "remaining":
        rem = set(claims) - a_ids - b_ids
        eligible = [claims[cid] for cid in sorted(rem)]
    else:  # sample / all
        eligible = [claims[cid] for cid in sorted(claims)]

    if args.exclude_key:
        ex_key = json.loads(Path(args.exclude_key).read_text(encoding="utf-8"))
        ex_ids = {int(c["claim_id"]) for c in ex_key.get("claims", [])}
        before = len(eligible)
        eligible = [c for c in eligible if int(c["claim_id"]) not in ex_ids]
        print(f"excluded {before - len(eligible)} claims via {args.exclude_key}")

    rng = random.Random(args.seed)
    if args.n_claims and args.n_claims < len(eligible):
        if args.mode == "ab":
            # balance A/B batches by sampling proportionally via (batch, category) groups
            picked = round_robin([{**c, "category": f'{c.get("_batch","")}:{c["category"]}'} for c in eligible],
                                 args.n_claims, rng)
            picked = [{**c, "category": c["category"].split(":", 1)[1]} for c in picked]
        else:
            picked = round_robin([dict(c) for c in eligible], args.n_claims, rng)
    else:
        picked = [dict(c) for c in eligible]
    picked.sort(key=lambda c: (c.get("_batch", ""), c["category"], c["claim_id"]))
    print(f"source={args.source} mode={args.mode} eligible={len(eligible)} picked={len(picked)}")
    if not picked:
        raise SystemExit("no claims selected")

    items, key_claims, csv_rows = [], [], []
    n_rows = n_pres = 0
    n_omitted = 0
    for c in picked:
        cid = int(c["claim_id"])
        pool = {str(e["review_id"]): e for e in c.get("pool", [])}
        orig_claim = c["claim"]
        orig_ids = [str(x) for x in c.get("cited_ids", [])]

        def pack(slot: str, claim: str, ids: list[str], key: str, needs_pres: bool) -> dict:
            label = "原始版本" if key == "original" else f"版本 {SLOTS.index(key) + 1}"
            return {
                "key": key, "slot": key, "label": label,
                "claim": claim, "ids": ids,
                "texts": [pool.get(x, {}).get("text", "") for x in ids],
                "needs_preserved": needs_pres,
            }

        item_list = [pack("original", orig_claim, orig_ids, "original", False)]
        slots = {}
        # Determine valid perturbation versions.
        valid = []
        omitted = []
        for ver in VERSIONS:
            r = perts.get((cid, ver))
            if not r or not bool(r.get("meta", {}).get("valid", True)):
                omitted.append(ver)
                n_omitted += 1
                continue
            valid.append((ver, r))
        n_slots = len(valid)
        slot_names = SLOTS[:n_slots]
        rng.shuffle(valid)
        for slot, (ver, r) in zip(slot_names, valid):
            claim_txt = r.get("perturbed_claim", orig_claim)
            ids = [str(x) for x in r.get("perturbed_ids", [])]
            needs_pres = claim_txt.strip() != orig_claim.strip()
            item_list.append(pack(slot, claim_txt, ids, slot, needs_pres))
            slots[slot] = ver

        items.append({
            "claim_id": cid, "category": c["category"],
            "original_claim": orig_claim, "original_ids": orig_ids,
            "items": item_list,
        })
        key_claims.append({
            "claim_id": cid, "category": c["category"],
            "batch": c.get("_batch", ""),
            "slots": slots, "slots_inverse": {v: k for k, v in slots.items()},
            "omitted_versions": omitted,
            "needs_preserved": {it["key"]: it["needs_preserved"] for it in item_list if it["key"] != "original"},
        })
        for it in item_list:
            csv_rows.append({
                "claim_id": cid, "category": c["category"], "slot": it["key"],
                "claim": it["claim"], "cited_ids": "|".join(it["ids"]),
                "human_support": "", "human_preserved": "", "notes": "",
            })
            n_rows += 1
            n_pres += int(it["needs_preserved"])

    data_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    nq = n_rows + n_pres
    html = (HTML_TEMPLATE.replace("__DATA__", data_json).replace("__NAME__", name)
            .replace("__NQ__", str(nq)).replace("__NCLAIMS__", str(len(items))))
    (out_dir / "audit_tool.html").write_text(html, encoding="utf-8")

    with open(out_dir / "audit_sample.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["claim_id", "category", "slot", "claim", "cited_ids",
                                          "human_support", "human_preserved", "notes"])
        w.writeheader()
        w.writerows(csv_rows)

    key = {
        "name": name, "source": args.source, "mode": args.mode, "seed": args.seed,
        "created": date.today().isoformat(),
        "n_claims": len(items), "n_rows": n_rows, "n_preserve_questions": n_pres,
        "n_questions_total": nq, "n_omitted_versions": n_omitted,
        "claims": key_claims,
    }
    (out_dir / "audit_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "name": name, "source": args.source, "mode": args.mode, "seed": args.seed,
        "created": date.today().isoformat(),
        "n_claims": len(items), "n_rows": n_rows, "n_preserve_questions": n_pres,
        "n_questions_total": nq, "n_omitted_versions": n_omitted,
        "by_batch": dict(Counter(c.get("_batch", "") for c in picked)),
        "by_category": dict(Counter(c["category"] for c in picked)),
        "claim_ids": [int(c["claim_id"]) for c in picked],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = f"""# Blind audit package: {name}

- Source: `{args.source}` / mode `{args.mode}` / seed `{args.seed}` / created {date.today().isoformat()}
- Claims: **{len(items)}**; version rows: **{n_rows}**; preserved questions: **{n_pres}**
- Total judgments (support + preserved): **{nq}**
- Omitted invalid perturbation rows: {n_omitted}

## How to annotate

1. Open `audit_tool.html` in a modern browser (Chrome / Edge). No network needed.
2. For each claim: read the original claim and its cited reviews, then label each
   version (原始版本 + 匿名版本 1–4):
   - `支持 / 部分支持 / 不支持`: do the cited reviews directly support this claim?
   - For versions whose wording differs from the original: `保持 / 改变了`
     (aspect and polarity unchanged, no fabricated/distorted content; more
     conservative/weaker wording still counts as 保持).
3. Progress is autosaved in browser localStorage. Click **导出 CSV** when done
   (or to save an intermediate copy). The export is named `{name}_human_audit.csv`.
4. Send the exported CSV back; do not edit `audit_key.json` (server-side only).
5. Time estimate: ~{nq * 22 / 3600:.1f}–{nq * 36 / 3600:.1f} hours
   (about 20–35 s per judgment; 500 judgments ≈ 3–5 hours).

## Blind rule

Version identities (P1–P4), judge predictions and existing labels are not shown.
The slot→version mapping lives only in `audit_key.json` on the server.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    print(json.dumps({k: summary[k] for k in ["name", "n_claims", "n_rows", "n_preserve_questions",
                                               "n_questions_total", "by_batch", "by_category"]},
                     ensure_ascii=False, indent=2))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
