#!/usr/bin/env python3
"""Build the SPEC-07 Step-0 cost, ABBA, and offline EVICT report."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

DOMAINS = {
    "code": ("p1_code_explain", "p2_code_refactor", "p3_code_bugfind", "p4_code_extend"),
    "ja": ("p5_ja_chat", "p6_ja_chat"),
    "en": ("p7_en_reason", "p8_en_reason"),
}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ms_step(row: dict) -> float | None:
    if not row.get("valid", True) or not row.get("steps") or not row.get("decode_s"):
        return None
    return 1000.0 * float(row["decode_s"]) / int(row["steps"])


def cost_curve(cost_dir: Path) -> dict:
    rows = load_jsonl(cost_dir / "runs.jsonl")
    out = {}
    for n in range(2, 9):
        mode = f"fixed{n}"
        vals = [x for x in (ms_step(r) for r in rows if r["mode"] == mode) if x is not None]
        als = [float(r["avg_tok_step"]) for r in rows if r["mode"] == mode and r.get("avg_tok_step")]
        if not vals:
            continue
        rep1 = [x for x in (ms_step(r) for r in rows if r["mode"] == mode and int(r.get("rep", 0)) >= 1)
                if x is not None]
        out[n] = {
            "runs": len(vals), "mean_ms_step": statistics.fmean(vals), "median_ms_step": statistics.median(vals),
            "stdev_ms_step": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "min_ms_step": min(vals), "max_ms_step": max(vals),
            "median_ms_step_discarding_rep0": statistics.median(rep1) if rep1 else statistics.median(vals),
            "mean_al": statistics.fmean(als) if als else None,
        }
    return out


def cost_value(row: dict) -> float:
    return float(row.get("median_ms_step_discarding_rep0") or row["median_ms_step"])


def interp_cost(n: float, curve: dict) -> float:
    xs = sorted(int(k) for k in curve)
    if not xs:
        return 1.0
    if n <= xs[0]:
        return cost_value(curve[xs[0]])
    if n >= xs[-1]:
        return cost_value(curve[xs[-1]])
    for a, b in zip(xs, xs[1:]):
        if a <= n <= b:
            fa = cost_value(curve[a])
            fb = cost_value(curve[b])
            return fa + (n - a) * (fb - fa) / (b - a)
    return cost_value(curve[xs[-1]])


def load_diag_records(diag_dir: Path) -> list[dict]:
    rows = []
    for path in sorted((diag_dir / "runs").glob("*.diag.jsonl")):
        prompt = "unknown"
        for known in sorted({p for ps in DOMAINS.values() for p in ps}, key=len, reverse=True):
            if f"__{known}__" in path.name:
                prompt = known
                break
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row["_prompt"] = prompt
                rows.append(row)
    return rows


def regression_scale(rows: list[dict], pred_key: str, actual_key: str) -> float:
    xy = xx = 0.0
    for r in rows:
        x = max(0.0, float(r.get(pred_key, 1.0)) - 1.0)
        y = max(0.0, float(r.get(actual_key, 0.0)))
        xy += x * y
        xx += x * x
    return xy / xx if xx > 0 else 1.0


def adjusted_expected(raw: float, scale: float) -> float:
    return 1.0 + scale * max(0.0, raw - 1.0)


def choose_eval(row: dict, curve: dict, scale: float, min_nodes: int = 1, allow_n1: bool = True,
                all_nodes: bool = False) -> dict:
    expected_by_n = {int(n): float(e) for n, e in zip(row.get("eval_nodes", []), row.get("eval_expected", []))}
    cost_by_n = {int(n): float(c) for n, c in zip(row.get("eval_nodes", []), row.get("eval_cost", []))}
    if all_nodes:
        for n in (3, 5, 7):
            if n not in expected_by_n and n - 1 in expected_by_n and n + 1 in expected_by_n:
                expected_by_n[n] = 0.5 * (expected_by_n[n - 1] + expected_by_n[n + 1])
    best = None
    for n, expected in sorted(expected_by_n.items()):
        if n != 1 and n < min_nodes:
            continue
        if n == 1 and not allow_n1:
            continue
        cost = cost_by_n.get(n, 1.0) if n == 1 else interp_cost(n, curve)
        score = adjusted_expected(float(expected), scale) / cost
        item = {"nodes": n, "expected": adjusted_expected(float(expected), scale), "cost": cost, "score": score}
        if best is None or score > best["score"]:
            best = item
    if best is None:
        return choose_eval(row, curve, scale, 1, allow_n1, all_nodes)
    return best


def offline_model(rows: list[dict], curve: dict) -> dict:
    if not rows:
        return {}
    selected_scale = regression_scale(rows, "selected_expected", "accepted_drafts")
    oracle_scale = regression_scale(rows, "oracle_expected", "oracle_accepted")
    scale = oracle_scale if math.isfinite(oracle_scale) and oracle_scale > 0 else 1.0

    def fixed8_score(r: dict, scale_value: float) -> float | None:
        for n, expected in zip(r.get("eval_nodes", []), r.get("eval_expected", [])):
            if int(n) == 8:
                return adjusted_expected(float(expected), scale_value) / interp_cost(8, curve)
        return None

    def one(scale_value: float, min_nodes: int = 1, allow_n1: bool = True, all_nodes: bool = False) -> dict:
        base_scores = []
        best_scores = []
        fixed_scores = []
        hist = {}
        deltas = []
        fixed_deltas = []
        for r in rows:
            sel_n = int(r.get("selected_nodes", 0))
            sel_cost = interp_cost(sel_n, curve) if sel_n != 1 else float(r.get("selected_cost") or 1.0)
            base = adjusted_expected(float(r.get("selected_expected", 1.0)), scale_value) / sel_cost
            best = choose_eval(r, curve, scale_value, min_nodes, allow_n1, all_nodes)
            fixed = fixed8_score(r, scale_value)
            base_scores.append(base)
            best_scores.append(best["score"])
            if fixed is not None:
                fixed_scores.append(fixed)
                fixed_deltas.append(best["score"] / fixed - 1.0 if fixed > 0 else 0.0)
            hist[best["nodes"]] = hist.get(best["nodes"], 0) + 1
            deltas.append(best["score"] / base - 1.0 if base > 0 else 0.0)
        mean_base = statistics.fmean(base_scores)
        mean_best = statistics.fmean(best_scores)
        mean_fixed = statistics.fmean(fixed_scores) if fixed_scores else 0.0
        return {
            "mean_current_score_under_measured_cost": mean_base,
            "mean_best_score_under_measured_cost": mean_best,
            "mean_fixed8_score_under_measured_cost": mean_fixed,
            "predicted_gain_pct": 100.0 * (mean_best / mean_base - 1.0) if mean_base else 0.0,
            "predicted_gain_vs_fixed8_pct": 100.0 * (mean_best / mean_fixed - 1.0) if mean_fixed else 0.0,
            "mean_per_round_gain_pct": 100.0 * statistics.fmean(deltas),
            "mean_per_round_gain_vs_fixed8_pct": 100.0 * statistics.fmean(fixed_deltas) if fixed_deltas else 0.0,
            "choice_hist": {str(k): hist[k] for k in sorted(hist)},
        }

    variants = {
        "raw": one(1.0),
        "oracle_calibrated": one(scale),
        "min4_calibrated": one(scale, 4),
        "min6_calibrated": one(scale, 6),
        "min8_calibrated": one(scale, 8),
        "min8_no_n1_calibrated": one(scale, 8, False),
        "measured_all_calibrated": one(scale, 1, True, True),
    }
    realization = {
        "selected_expected_mean": statistics.fmean(float(r.get("selected_expected", 0.0)) for r in rows),
        "selected_actual_total_mean": statistics.fmean(float(r.get("accepted_drafts", 0)) + 1.0 for r in rows),
        "oracle_expected_mean": statistics.fmean(float(r.get("oracle_expected", 0.0)) for r in rows),
        "oracle_actual_total_mean": statistics.fmean(float(r.get("oracle_accepted", 0)) + 1.0 for r in rows),
        "selected_draft_regression_scale": selected_scale,
        "oracle_draft_regression_scale": oracle_scale,
    }
    return {"scale_used": scale, "realization": realization, "variants": variants}


def abba_report(abba_dir: Path) -> dict:
    path = abba_dir / "summary.json"
    if not path.exists():
        return {}
    s = json.loads(path.read_text(encoding="utf-8"))
    out = {"parity": s.get("parity"), "overall": {}, "domains": {}}
    raw_rows = load_jsonl(abba_dir / "runs.jsonl")
    paired = []
    prompts = sorted({r["prompt"] for r in raw_rows if r["mode"] in ("fixed8", "evict")})
    for prompt in prompts:
        for rep in sorted({int(r["rep"]) for r in raw_rows if r["prompt"] == prompt and r["mode"] == "fixed8"}):
            f = next((r for r in raw_rows if r["prompt"] == prompt and r["mode"] == "fixed8" and int(r["rep"]) == rep), None)
            e = next((r for r in raw_rows if r["prompt"] == prompt and r["mode"] == "evict" and int(r["rep"]) == rep), None)
            if f and e and f.get("decode_tps") and e.get("decode_tps"):
                paired.append({"prompt": prompt, "rep": rep,
                               "evict_vs_fixed8_toks_pct": 100.0 * (float(e["decode_tps"]) / float(f["decode_tps"]) - 1.0)})
    if paired:
        vals = [row["evict_vs_fixed8_toks_pct"] for row in paired]
        out["paired"] = {"count": len(vals), "mean_toks_pct": statistics.fmean(vals),
                         "median_toks_pct": statistics.median(vals),
                         "min_toks_pct": min(vals), "max_toks_pct": max(vals), "cells": paired}
        measured = [row for row in paired if row["rep"] >= 1]
        if measured:
            vals = [row["evict_vs_fixed8_toks_pct"] for row in measured]
            out["paired_discarding_rep0"] = {"count": len(vals), "mean_toks_pct": statistics.fmean(vals),
                                             "median_toks_pct": statistics.median(vals),
                                             "min_toks_pct": min(vals), "max_toks_pct": max(vals),
                                             "cells": measured}
    def pooled_without_rep0(mode: str) -> dict:
        rows = [r for r in raw_rows if r["mode"] == mode and int(r.get("rep", 0)) >= 1 and r.get("valid", True)]
        tok = sum(int(r.get("decode_tok") or 0) for r in rows)
        sec = sum(float(r.get("decode_s") or 0.0) for r in rows)
        steps = sum(int(r.get("steps") or 0) for r in rows)
        acc = sum(int(r.get("accepted") or 0) for r in rows)
        return {"runs": len(rows), "tokens": tok, "decode_s": sec, "tok_s": tok / sec if sec else None,
                "al": (acc + steps) / steps if steps else None,
                "ms_step": 1000.0 * sec / steps if steps else None}
    f_no0 = pooled_without_rep0("fixed8")
    e_no0 = pooled_without_rep0("evict")
    if f_no0["runs"] and e_no0["runs"]:
        out["overall_discarding_rep0"] = {"fixed8": f_no0, "evict": e_no0,
            "evict_vs_fixed8_toks_pct": 100.0 * (e_no0["tok_s"] / f_no0["tok_s"] - 1.0) if f_no0.get("tok_s") else None}
    modes = s.get("modes", {})
    if "fixed8" in modes and "evict" in modes:
        for key in ("overall",):
            f = modes["fixed8"][key]
            e = modes["evict"][key]
            out[key] = {
                "fixed8": f, "evict": e,
                "evict_vs_fixed8_toks_pct": 100.0 * (e["tok_s"] / f["tok_s"] - 1.0) if f.get("tok_s") else None,
                "evict_vs_fixed8_ms_step_pct": 100.0 * (e["ms_step"] / f["ms_step"] - 1.0) if f.get("ms_step") else None,
                "al_delta": e.get("al") - f.get("al") if e.get("al") and f.get("al") else None,
            }
        for domain, modes_row in s.get("domains", {}).items():
            if "fixed8" not in modes_row or "evict" not in modes_row:
                continue
            f = modes_row["fixed8"]
            e = modes_row["evict"]
            out["domains"][domain] = {
                "fixed8_tok_s": f.get("tok_s"), "evict_tok_s": e.get("tok_s"),
                "evict_vs_fixed8_toks_pct": 100.0 * (e["tok_s"] / f["tok_s"] - 1.0) if f.get("tok_s") else None,
                "fixed8_al": f.get("al"), "evict_al": e.get("al"),
                "evict_mean_selected_n": e.get("mean_selected_n"),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cost", type=Path, required=True)
    ap.add_argument("--abba", type=Path, required=True)
    ap.add_argument("--diag", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    curve = cost_curve(args.cost)
    rows = load_diag_records(args.diag)
    model = offline_model(rows, curve)
    measured_costs = {n: round(interp_cost(n, curve), 6) for n in range(2, 9)}
    report = {
        "cost_curve": {str(k): v for k, v in curve.items()},
        "abba": abba_report(args.abba),
        "diag_records": len(rows),
        "offline_model": model,
        "recommended_env": {
            "UKA_TREE_EVICT_MODE": "measured-all" if model.get("variants", {}).get("measured_all_calibrated", {}).get("predicted_gain_pct", 0.0) > model.get("variants", {}).get("oracle_calibrated", {}).get("predicted_gain_pct", 0.0) else "measured",
            "UKA_TREE_EVICT_COST_N2": f"{measured_costs[2]:.3f}",
            "UKA_TREE_EVICT_COST_N3": f"{measured_costs[3]:.3f}",
            "UKA_TREE_EVICT_COST_N4": f"{measured_costs[4]:.3f}",
            "UKA_TREE_EVICT_COST_N5": f"{measured_costs[5]:.3f}",
            "UKA_TREE_EVICT_COST_N6": f"{measured_costs[6]:.3f}",
            "UKA_TREE_EVICT_COST_N7": f"{measured_costs[7]:.3f}",
            "UKA_TREE_EVICT_COST_N8": f"{measured_costs[8]:.3f}",
            "UKA_TREE_EVICT_EXPECT_SCALE": f"{model.get('scale_used', 1.0):.4f}" if model else "1.0",
        } if measured_costs else {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("T_step(N) median ms/step:")
    for n in sorted(curve):
        row = curve[n]
        print(f"  N={n}: median {row['median_ms_step']:.3f} ms, rep>=1 {row['median_ms_step_discarding_rep0']:.3f} ms "
              f"(spread {row['min_ms_step']:.3f}..{row['max_ms_step']:.3f}, AL {row['mean_al']:.3f})")
    overall = report["abba"].get("overall", {})
    if overall:
        print(f"ABBA EVICT vs fixed8 tok/s: {overall['evict_vs_fixed8_toks_pct']:+.2f}% "
              f"(ms/step {overall['evict_vs_fixed8_ms_step_pct']:+.2f}%, AL delta {overall['al_delta']:+.3f})")
        paired = report["abba"].get("paired")
        if paired:
            print(f"paired cells: mean {paired['mean_toks_pct']:+.2f}%, median {paired['median_toks_pct']:+.2f}%, "
                  f"range {paired['min_toks_pct']:+.2f}%..{paired['max_toks_pct']:+.2f}%")
        paired0 = report["abba"].get("paired_discarding_rep0")
        overall0 = report["abba"].get("overall_discarding_rep0")
        if paired0 and overall0:
            print(f"rep>=1 pooled EVICT vs fixed8: {overall0['evict_vs_fixed8_toks_pct']:+.2f}% "
                  f"(paired mean {paired0['mean_toks_pct']:+.2f}%, median {paired0['median_toks_pct']:+.2f}%)")
    model = report["offline_model"]
    if model:
        print(f"oracle calibration scale: {model['scale_used']:.4f}")
        for name, row in model["variants"].items():
            print(f"offline {name}: gain/current {row['predicted_gain_pct']:+.2f}% gain/fixed8 {row['predicted_gain_vs_fixed8_pct']:+.2f}% choices={row['choice_hist']}")
    if report.get("recommended_env"):
        print("recommended env:", " ".join(f"{k}={v}" for k, v in report["recommended_env"].items()))
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
