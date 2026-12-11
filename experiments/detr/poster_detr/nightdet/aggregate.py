"""Seed aggregation: one table per metric, mean +- std over seeds for each method x budget, plus the gain over the
YOLO baseline at the same budget and whether it beats seed variation (|gain| > 2 x pooled std, the proposal's bar)."""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict

from .baselines import parse_run
from .config import p

HEADLINE = ["night_AP", "night_AP50", "night_APs", "day_AP", "day_night_gap_AP", "night_glare_fp_per_img", "e2e_fps"]


def collect(cfg) -> list[dict]:
    rows = []
    for fam in ("yolo", "rfdetr", "dfine"):
        d = p(cfg, "runs") / fam
        if not d.exists():
            continue
        for rd in sorted(d.iterdir()):
            m = rd / "eval" / "metrics.json"
            if m.exists():
                r = json.loads(m.read_text())
                r.update(parse_run(rd.name))
                rows.append(r)
    return rows


def _ms(v):
    v = [x for x in v if isinstance(x, (int, float)) and not math.isnan(x)]
    if not v:
        return float("nan"), float("nan"), 0
    mu = sum(v) / len(v)
    sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return mu, sd, len(v)


def aggregate(cfg) -> dict:
    rows = collect(cfg)
    out_dir = p(cfg, "runs") / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("[aggregate] no evaluated runs yet")
        return {}
    keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and k not in ("budget", "seed")})
    with open(out_dir / "all_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "method", "budget", "seed"] + keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("method"), r.get("budget"))].append(r)
    summary = []
    for (m, b), rs in sorted(groups.items(), key=lambda x: (x[0][1], str(x[0][0]))):
        s = {"method": m, "budget": b, "n_seeds": len(rs)}
        for k in keys:
            mu, sd, n = _ms([r.get(k) for r in rs])
            s[k + "_mean"], s[k + "_std"] = mu, sd
        summary.append(s)
    for s in summary:                                # gain over the YOLO baseline at the same budget
        base = next((x for x in summary if x["method"] == "baseline" and x["budget"] == s["budget"]), None)
        for k in ("night_AP", "day_AP", "day_night_gap_AP"):
            if base and not math.isnan(s.get(k + "_mean", float("nan"))):
                g = s[k + "_mean"] - base[k + "_mean"]
                pooled = math.sqrt((s[k + "_std"] ** 2 + base[k + "_std"] ** 2) / 2)
                s[k + "_gain"] = g
                s[k + "_beats_seed_var"] = bool(abs(g) > 2 * pooled and s["n_seeds"] > 1 and base["n_seeds"] > 1)
    fields = list(summary[0].keys())
    for s in summary:
        for k in s:
            if k not in fields:
                fields.append(k)
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    lines = ["| method | budget | seeds | " + " | ".join(HEADLINE) + " | night AP gain |",
             "|---|---|---|" + "---|" * len(HEADLINE) + "---|"]
    for s in summary:
        cells = []
        for k in HEADLINE:
            mu, sd = s.get(k + "_mean", float("nan")), s.get(k + "_std", float("nan"))
            cells.append("" if math.isnan(mu) else f"{mu:.2f} ± {sd:.2f}")
        g = s.get("night_AP_gain")
        gain = "" if g is None else f"{g:+.2f}{' *' if s.get('night_AP_beats_seed_var') else ''}"
        lines.append(f"| {s['method']} | {s['budget']}% | {s['n_seeds']} | " + " | ".join(cells) + f" | {gain} |")
    lines.append("\n`*` = gain larger than 2x the pooled seed std (the proposal's success bar).")
    q1 = [s for s in summary if s["method"] in ("baseline", "rfdetr_nano", "dfine_s")]
    if q1:                                            # Q1: day-night gap of the three baseline detectors
        lines += ["", "### Q1: day-night gap of the baseline detectors", "",
                  "| detector | budget | seeds | day AP | night AP | gap (day - night) | night/day |", "|---|---|---|---|---|---|---|"]
        for s in q1:
            f = lambda k: "" if math.isnan(s.get(k + "_mean", float("nan"))) else f"{s[k + '_mean']:.2f} ± {s[k + '_std']:.2f}"
            name = {"baseline": "YOLO26-S"}.get(s["method"], s["method"])
            lines.append(f"| {name} | {s['budget']}% | {s['n_seeds']} | {f('day_AP')} | {f('night_AP')} | "
                         f"{f('day_night_gap_AP')} | {f('night_day_ratio')} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[aggregate] {len(rows)} runs -> {out_dir}")
    return {"rows": len(rows), "summary": summary}
