#!/usr/bin/env python3
"""Human-only promotion of a uka-check baseline proposal.

Run this on a host terminal (NEVER inside an agent box). It:

  * refuses to run when AGENT_ENV or T3_AGENT_SANDBOX_PROFILE is set, or
    when stdin/stdout are not a TTY — approval is a human act;
  * prints the proposal's full meta, every prompt's complete gen_text, and
    the bound hot-expert profile (path + sha256 + placement fingerprint);
  * requires typing exactly "approve";
  * then atomically promotes
        uka-check-baseline/v1.proposed.json -> uka-check-baseline/v1.json
    and writes the approval anchor {sha256(v1.json), approved_utc} — the
    file the merge gate checks sha256(v1.json) against before treating
    parity as authoritative;
  * reminds you to commit v1.json on main.

The agent-side counterpart is `uka_check.py --propose-baseline`, which may
only write v1.proposed.json. This script is the single point where bytes a
human has actually read become the canonical baseline.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

BASELINE_DIR = "uka-check-baseline"
CANON = "v1.json"
PROPOSED = "v1.proposed.json"
DEFAULT_ANCHOR = str(
    (Path(os.environ["XDG_CONFIG_HOME"]) / "uka" / "baseline-approved")
    if os.environ.get("XDG_CONFIG_HOME")
    else (Path.home() / ".config" / "uka" / "baseline-approved"))

REFUSAL_AGENT = (
    "refusing to run: AGENT_ENV / T3_AGENT_SANDBOX_PROFILE is set — "
    "baseline approval must come from a human on a host terminal")
REFUSAL_TTY = (
    "refusing to run: stdin/stdout is not a TTY — approval requires an "
    "interactive human")


def refuse(msg: str) -> int:
    print(f"[approve] {msg}", file=sys.stderr)
    return 2


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=None,
                    help="repo root (default: parent of this script)")
    ap.add_argument("--anchor", default=os.environ.get(
                        "UKA_BASELINE_ANCHOR", DEFAULT_ANCHOR),
                    help="approval anchor path")
    ap.add_argument("--yes-proposed", default=None, metavar="FILE",
                    help="proposal path (default <repo>/" + BASELINE_DIR
                         + "/" + PROPOSED + ")")
    args = ap.parse_args()

    if os.environ.get("AGENT_ENV") or os.environ.get(
            "T3_AGENT_SANDBOX_PROFILE"):
        return refuse(REFUSAL_AGENT)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return refuse(REFUSAL_TTY)

    repo = (Path(args.repo).resolve() if args.repo
            else Path(__file__).resolve().parent.parent)
    proposed = (Path(args.yes_proposed).resolve() if args.yes_proposed
                else repo / BASELINE_DIR / PROPOSED)
    canon = proposed.parent / CANON
    anchor = Path(args.anchor)

    if not proposed.is_file():
        return refuse(f"no proposal at {proposed} — run "
                      "uka_check.py --full --propose-baseline first")
    try:
        raw = proposed.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return refuse(f"proposal unreadable: {e}")
    if doc.get("format") != "uka-check-baseline/v1" or not isinstance(
            doc.get("results"), dict):
        return refuse("proposal is not a uka-check-baseline/v1 document")
    if doc.get("meta", {}).get("human_approved"):
        return refuse("proposal meta claims human_approved already — "
                      "agent-written baselines must never claim approval")

    meta = doc.get("meta") or {}
    sha = hashlib.sha256(raw).hexdigest()

    print("=" * 72)
    print("BASELINE APPROVAL REVIEW — read the outputs before typing 'approve'")
    print("=" * 72)
    for k in ("git_commit", "git_branch", "created_utc", "reason",
              "bin", "model", "n_tokens", "temp", "seed"):
        print(f"  meta.{k:24s} {meta.get(k)}")
    for k in ("uka_args", "target_args", "forced_env",
              "stripped_inherited_env"):
        print(f"  meta.{k:24s} {json.dumps(meta.get(k), ensure_ascii=False)}")
    print(f"  meta.profile             {meta.get('profile')}")
    print(f"  meta.profile_sha256      {meta.get('profile_sha256')}")
    print(f"  meta.placement_fingerprint {meta.get('placement_fingerprint')}")
    print("-" * 72)
    for pname in sorted(doc["results"]):
        r = doc["results"][pname]
        print(f"### {pname}: {r.get('decode_tok')} tok "
              f"sha256={r.get('gen_sha256')} spec={r.get('spec_tag')} "
              f"steps={r.get('steps')} accepted={r.get('accepted')}")
        print(f"    prompt: {(meta.get('prompts') or {}).get(pname)}")
        print("    --- generated text ---")
        print(r.get("gen_text", ""))
        print("    --- end ---")
    print("-" * 72)
    print(f"promote : {proposed}")
    print(f"      ->  {canon}")
    print(f"anchor  : {anchor} <- sha256 {sha}")
    print("-" * 72)
    try:
        typed = input("Type 'approve' to promote this baseline: ")
    except EOFError:
        return refuse("no input (EOF)")
    if typed.strip() != "approve":
        return refuse(f"got {typed.strip()!r}, not 'approve' — nothing done")

    # Atomic promote: rename the proposal onto the canonical path, then
    # anchor the exact bytes that became canonical.
    os.replace(proposed, canon)
    canon_sha = hashlib.sha256(canon.read_bytes()).hexdigest()
    if canon_sha != sha:
        return refuse("internal error: promoted bytes changed")
    anchor_doc = {
        "baseline": str(canon),
        "sha256": canon_sha,
        "approved_utc": datetime.datetime.now(datetime.timezone.utc)
                        .strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    anchor.parent.mkdir(parents=True, exist_ok=True)
    tmp = anchor.with_name(anchor.name + ".tmp")
    tmp.write_text(json.dumps(anchor_doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, anchor)
    print(f"[approve] {canon} is now the canonical baseline")
    print(f"[approve] anchor written: {anchor}")
    print("[approve] next: git add uka-check-baseline/v1.json && "
          "git commit   (on main)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
