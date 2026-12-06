#!/usr/bin/env python3
"""GPU smoke test for B=1 speculative decode transitioning into a plain batch."""

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from e2e_multi_session_gpu import ARTIFACTS, BINARY, EXL3, MODEL, PROMPTS, Server, chat_payload, post_json


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    prompts = [PROMPTS[0], PROMPTS[1]]
    max_tokens = [96, 64]
    dflash = os.environ.get("UKA_E2E_DFLASH2", str(Path.home() / "models" / "dflash2"))
    with Server(4, ["--dflash2", dflash, "--dflash2-drafts", "7", "--tree-spec", "8"], log_name="server-spec-transition.log") as server:
        references = []
        for prompt, count in zip(prompts, max_tokens):
            response = post_json(server.base, chat_payload(prompt, count))
            references.append((response["choices"][0]["message"]["content"], response["token_ids"]))

        held = []

        def first():
            held.append(post_json(server.base, chat_payload(prompts[0], max_tokens[0])))

        thread = threading.Thread(target=first)
        start = time.monotonic()
        thread.start()
        time.sleep(0.30)
        second = post_json(server.base, chat_payload(prompts[1], max_tokens[1]))
        thread.join(timeout=30)
        elapsed = time.monotonic() - start
        assert len(held) == 1
        responses = [held[0], second]

    rows = []
    exact = True
    for i, response in enumerate(responses):
        text = response["choices"][0]["message"]["content"]
        ids = response["token_ids"]
        row_exact = text == references[i][0] and ids == references[i][1]
        exact &= row_exact
        rows.append({
            "prompt_index": i,
            "exact": row_exact,
            "tokens": ids,
            "text": text,
            "timings": response["timings"],
        })
    result = {
        "exact": exact,
        "overlap_wall_seconds": elapsed,
        "rows": rows,
        "references": [{"tokens": ids, "text": text} for text, ids in references],
    }
    out = ARTIFACTS / "spec-transition-results.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"exact": exact, "artifacts": str(out),
                      "decode_tps": [row["timings"]["tok_per_sec"] for row in rows]}, indent=2))
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
