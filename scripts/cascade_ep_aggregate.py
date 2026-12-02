#!/usr/bin/env python3
"""Aggregate round-robin cascade prefill strict-bench artifacts."""

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    chunks = sys.argv[2].split() if len(sys.argv) > 2 else ["2", "4"]
    configs = ["linear"] + [f"cascade{n}" for n in chunks]
    rounds = sorted(root.glob("round[0-9]*"))
    pre_re = re.compile(r"Prefill:\s*(\d+) tok in\s*([\d.]+) s\s*\(([\d.]+) tok/s\)")
    stats_marker = "\n\n=== Uka Stats ===\n"
    rows = []
    for rd in rounds:
        for line in (rd / "runs.jsonl").read_text().splitlines():
            r = json.loads(line)
            text = Path(r["stdout_path"]).read_text(encoding="utf-8", errors="replace")
            m = pre_re.search(text)
            r["prefill_s_exact"] = float(m.group(2)) if m else None
            gen = text.split(stats_marker, 1)[0].encode()
            r["gen_exact_sha256"] = hashlib.sha256(gen).hexdigest()
            r["gen_exact_bytes"] = len(gen)
            r["round"] = rd.name
            rows.append(r)

    by = {c: [r for r in rows if r["config"] == c] for c in configs}
    exact_texts = {c: [] for c in configs}
    for c in configs:
        for r in sorted(by[c], key=lambda x: x["round"]):
            text = Path(r["stdout_path"]).read_text(encoding="utf-8", errors="replace")
            exact_texts[c].append(text.split(stats_marker, 1)[0].encode())
    base = exact_texts["linear"][0]
    parity = {}
    for c in configs:
        parity[c] = {
            "all_rounds_identical_within_config": len(set(exact_texts[c])) == 1,
            "byte_exact_vs_linear": all(x == base for x in exact_texts[c]),
            "sha256": hashlib.sha256(exact_texts[c][0]).hexdigest() if exact_texts[c] else None,
            "bytes": len(exact_texts[c][0]) if exact_texts[c] else 0,
        }

    def med(vals):
        vals = [v for v in vals if v is not None]
        return statistics.median(vals) if vals else None

    def fmt_vals(rs, key):
        return [r[key] for r in sorted(rs, key=lambda x: x["round"])]

    summary = {}
    for c in configs:
        rs = sorted(by[c], key=lambda x: x["round"])
        summary[c] = {
            "rounds": len(rs), "all_ok": all(r["ok"] for r in rs),
            "prefill_tok": med([r["prefill_tok"] for r in rs]),
            "prefill_s_values": fmt_vals(rs, "prefill_s_exact"),
            "prefill_s_med": med([r["prefill_s_exact"] for r in rs]),
            "prefill_tps_values": fmt_vals(rs, "prefill_tps"),
            "prefill_tps_med": med([r["prefill_tps"] for r in rs]),
            "decode_tps_values": fmt_vals(rs, "decode_tps"),
            "decode_tps_med": med([r["decode_tps"] for r in rs]),
            "decode_s_values": fmt_vals(rs, "decode_s"),
            "decode_tok_values": fmt_vals(rs, "decode_tok"),
            "wall_s_values": fmt_vals(rs, "wall_s"),
            "gen_sha_values": fmt_vals(rs, "gen_exact_sha256"),
        }
    base_pf = summary["linear"]["prefill_tps_med"]
    base_dec = summary["linear"]["decode_tps_med"]
    for c in configs:
        summary[c]["prefill_pct_of_linear"] = 100.0 * summary[c]["prefill_tps_med"] / base_pf
        summary[c]["decode_pct_of_linear"] = 100.0 * summary[c]["decode_tps_med"] / base_dec

    token_files = {}
    token_parity = {}
    base_ids = (root / "token-ids-linear.txt").read_bytes()
    for c in configs:
        b = (root / f"token-ids-{c}.txt").read_bytes()
        token_files[c] = {"sha256": hashlib.sha256(b).hexdigest(),
                          "bytes": len(b), "lines": len(b.splitlines())}
        token_parity[c] = b == base_ids

    profiles = {}
    for c in configs:
        lines = (root / f"profile-{c}.log").read_text(errors="replace").splitlines()
        profiles[c] = [x for x in lines if x.startswith("[pf-prof]")
                       or x.startswith("Prefill:") or x.startswith("Decode")]

    out = {"summary": summary, "parity": parity, "token_files": token_files,
           "token_id_byte_exact_vs_linear": token_parity, "profiles": profiles,
           "round_report_pass": {
               rd.name: "# uka strict bench — PASS" in (rd / "report.md").read_text()
               for rd in rounds}}
    (root / "aggregate.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))

    lines = ["# cascade EP microbatch GPU validation aggregate", ""]
    lines.append("| config | prefill tok/s med (rounds) | prefill s med (rounds) | speed vs linear | decode tok/s med (rounds) | decode vs linear | text byte parity | token IDs byte parity |")
    lines.append("|---|---:|---:|---:|---:|---:|---|---|")
    for c in configs:
        s = summary[c]
        pfrounds = ", ".join(f"{v:.1f}" for v in s["prefill_tps_values"])
        psrounds = ", ".join(f"{v:.3f}" for v in s["prefill_s_values"])
        dr = ", ".join(f"{v:.2f}" for v in s["decode_tps_values"])
        text_ok = parity[c]["byte_exact_vs_linear"] and parity[c]["all_rounds_identical_within_config"]
        lines.append(
            f"| {c} | {s['prefill_tps_med']:.1f} ({pfrounds}) | "
            f"{s['prefill_s_med']:.3f} ({psrounds}) | "
            f"{s['prefill_pct_of_linear']:.1f}% | {s['decode_tps_med']:.2f} ({dr}) | "
            f"{s['decode_pct_of_linear']:.1f}% | {'PASS' if text_ok else 'FAIL'} | "
            f"{'PASS' if token_parity[c] else 'FAIL'} |")
    lines += ["", "## profiler lines", ""]
    for c in configs:
        lines.append(f"### {c}")
        lines.append("```text")
        lines.extend(profiles[c])
        lines.append("```")
    lines += ["", f"generated-text sha256: {parity['linear']['sha256']}",
              f"token-id sha256 linear: {token_files['linear']['sha256']}"]
    (root / "aggregate-report.md").write_text("\n".join(lines) + "\n")
    print((root / "aggregate-report.md").read_text())
    print("ROUND_PASS", out["round_report_pass"])
    print("TOKEN_PARITY", token_parity)
    return 0 if all(out["round_report_pass"].values()) and all(token_parity.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
