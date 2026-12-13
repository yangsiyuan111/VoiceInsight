"""Per-aspect precision/recall/F1 from an ABSA eval JSON (uses per_aspect tp/fp/fn)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "results/eval_absa_asap_full.json"
    d = json.load(open(path, encoding="utf-8"))
    rows = []
    for aspect, c in d["per_aspect"].items():
        p = c["tp"] / max(c["tp"] + c["fp"], 1)
        r = c["tp"] / max(c["tp"] + c["fn"], 1)
        f1 = 2 * p * r / max(p + r, 1e-12)
        rows.append((aspect, c["tp"], c["fp"], c["fn"], p, r, f1))
    rows.sort(key=lambda x: -x[6])
    print(f"# {path}")
    print("| aspect | TP | FP | FN | P | R | F1 |")
    print("|---|---|---|---|---|---|---|")
    for a, tp, fp, fn, p, r, f1 in rows:
        print(f"| {a} | {tp} | {fp} | {fn} | {p:.3f} | {r:.3f} | {f1:.3f} |")


if __name__ == "__main__":
    main()
