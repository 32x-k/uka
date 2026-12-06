#!/usr/bin/env python3
"""GPU E2E harness for the multi-session HTTP server."""

import concurrent.futures
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = Path(os.environ.get("UKA_E2E_ARTIFACTS", "/path/to/work/multi-session-http"))
MODEL = os.environ.get("UKA_E2E_MODEL", str(Path.home() / "models" / "UD-Q4_K_XL"))
EXL3 = os.environ.get("UKA_E2E_EXL3", str(Path.home() / "models" / "Qwen3.8-Flash-Next-exl3"))
BINARY = os.environ.get("UKA_E2E_BINARY", str(ROOT / "build-hip" / "uka"))

PROMPTS = [
    "List seven practical uses for a telescope.",
    "冬の京都を舞台にした短い物語を書いてください。",
    "Explain how a stable merge sort works and walk through an example.",
    "Two trains leave different cities at noon. What information is needed to calculate when they meet?",
]
MAX_TOKENS = [48, 56, 40, 64]


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_health(base, proc, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(base + "/health", timeout=2):
                return
        except urllib.error.URLError:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode}")
            time.sleep(0.2)
    raise TimeoutError("server did not become healthy")


def request(base, endpoint, payload, timeout=180):
    req = urllib.request.Request(
        base + endpoint,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode()


def chat_payload(prompt, max_tokens, **extra):
    return {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "return_token_ids": True,
        **extra,
    }


def post_json(base, payload):
    return json.loads(request(base, "/v1/chat/completions", payload))


def parse_sse(body):
    events = body.strip().split("\n\n")
    assert events[-1] == "data: [DONE]", body[-500:]
    chunks = [json.loads(event.removeprefix("data: ")) for event in events[:-1]]
    text = "".join(
        chunk["choices"][0].get("delta", {}).get("content", "") or chunk["choices"][0].get("text", "")
        for chunk in chunks
    )
    return text, chunks


def run_concurrent(base, payloads, streaming=False, endpoint="/v1/chat/completions"):
    barrier = threading.Barrier(len(payloads))

    def one(payload):
        barrier.wait()
        body = request(base, endpoint, payload)
        return parse_sse(body) if streaming else json.loads(body)

    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(len(payloads)) as pool:
        results = list(pool.map(one, payloads))
    elapsed = time.monotonic() - start
    return results, elapsed


class Server:
    def __init__(self, max_batch, extra_args=None, log_name=None):
        self.max_batch = max_batch
        self.extra_args = list(extra_args or [])
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.log_path = ARTIFACTS / (log_name or f"server-maxbatch{max_batch}.log")
        self.proc = None

    def __enter__(self):
        args = [
            BINARY,
            "-m", MODEL,
            "--exl3", EXL3,
            "--kv-int8",
            "--hot-uniform",
            "--hot-experts", "320",
            "--max-seq", "4096",
            *self.extra_args,
            "--serve", f"127.0.0.1:{self.port}",
            "--max-batch-size", str(self.max_batch),
            "-n", "128",
        ]
        env = {
            **os.environ,
            "UKA_CKPT_AUTOSAVE": "0",
            "UKA_PREFIX_CHECKPOINT": "0",
        }
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(args, cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        wait_health(self.base, self.proc)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.log.close()


def completion_parts(response):
    return response["choices"][0]["message"]["content"], response.get("token_ids", [])


def verify_batch(base, references, indices, streaming=False):
    payloads = [
        chat_payload(PROMPTS[i], MAX_TOKENS[i], stream=True) if streaming else chat_payload(PROMPTS[i], MAX_TOKENS[i])
        for i in indices
    ]
    started = time.monotonic()
    results, elapsed = run_concurrent(base, payloads, streaming)
    rows = []
    ok = True
    for pos, (i, result) in enumerate(zip(indices, results)):
        ref_text, ref_ids = references[i]
        if streaming:
            text, chunks = result
            ids = chunks[-1].get("token_ids", [])
            finish = chunks[-1]["choices"][0]["finish_reason"]
        else:
            text, ids = completion_parts(result)
            finish = result["choices"][0]["finish_reason"]
        exact_text = text == ref_text
        exact_ids = ids == ref_ids
        ok &= exact_text and exact_ids
        rows.append({
            "prompt_index": i,
            "finish_reason": finish,
            "completion_tokens": len(ids),
            "text_exact": exact_text,
            "token_ids_exact": exact_ids,
            "tokens": ids if not streaming else None,
            "text": text,
        })
    total_tokens = sum(MAX_TOKENS[i] for i in indices)
    return {
        "width": len(indices),
        "streaming": streaming,
        "exact": ok,
        "wall_seconds": elapsed,
        "aggregate_tokens": total_tokens,
        "aggregate_tok_per_sec_wall": total_tokens / elapsed,
        "results": rows,
    }


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    summary = {"model": MODEL, "exl3": EXL3, "max_tokens": MAX_TOKENS, "prompts": PROMPTS}

    with Server(4) as server:
        base = server.base
        references = []
        sequential_start = time.monotonic()
        reference_rows = []
        for i, prompt in enumerate(PROMPTS):
            response = post_json(base, chat_payload(prompt, MAX_TOKENS[i]))
            text, ids = completion_parts(response)
            assert len(ids) == MAX_TOKENS[i], (i, len(ids), response)
            references.append((text, ids))
            reference_rows.append({
                "prompt_index": i,
                "tokens": ids,
                "text": text,
                "timings": response["timings"],
                "usage": response["usage"],
            })
        sequential_elapsed = time.monotonic() - sequential_start
        summary["b4_isolated_sequential"] = {
            "wall_seconds": sequential_elapsed,
            "aggregate_tok_per_sec_wall": sum(MAX_TOKENS) / sequential_elapsed,
            "rows": reference_rows,
        }

        batches = {}
        for width in (2, 4):
            batches[f"b{width}_nonstream"] = verify_batch(base, references, list(range(width)), False)
            batches[f"b{width}_stream"] = verify_batch(base, references, list(range(width)), True)

        completion_prompts = [
            "Once upon a time in Kyoto,",
            "Explain merge sort step by step:",
        ]
        completion_refs = []
        for i, prompt in enumerate(completion_prompts):
            response = json.loads(request(base, "/v1/completions", {
                "prompt": prompt,
                "max_tokens": 40,
                "temperature": 0,
                "return_token_ids": True,
            }))
            completion_refs.append((response["choices"][0]["text"], response["token_ids"]))
        completion_results, completion_elapsed = run_concurrent(base, [
            {"prompt": prompt, "max_tokens": 40, "temperature": 0, "return_token_ids": True}
            for prompt in completion_prompts
        ], endpoint="/v1/completions")
        completion_exact = True
        completion_rows = []
        for i, response in enumerate(completion_results):
            text = response["choices"][0]["text"]
            ids = response["token_ids"]
            exact = text == completion_refs[i][0] and ids == completion_refs[i][1]
            completion_exact &= exact
            completion_rows.append({
                "prompt_index": i,
                "exact": exact,
                "tokens": ids,
                "text": text,
                "timings": response["timings"],
            })
        batches["b2_completions_nonstream"] = {
            "width": 2,
            "streaming": False,
            "exact": completion_exact,
            "wall_seconds": completion_elapsed,
            "aggregate_tokens": 80,
            "aggregate_tok_per_sec_wall": 80 / completion_elapsed,
            "results": completion_rows,
        }
        completion_stream_results, completion_stream_elapsed = run_concurrent(base, [
            {"prompt": prompt, "max_tokens": 40, "temperature": 0, "stream": True, "return_token_ids": True}
            for prompt in completion_prompts
        ], streaming=True, endpoint="/v1/completions")
        completion_stream_exact = all(
            result[0] == completion_refs[i][0] and result[1][-1].get("token_ids", []) == completion_refs[i][1]
            for i, result in enumerate(completion_stream_results)
        )
        batches["b2_completions_stream"] = {
            "width": 2,
            "streaming": True,
            "exact": completion_stream_exact,
            "wall_seconds": completion_stream_elapsed,
            "aggregate_tokens": 80,
            "aggregate_tok_per_sec_wall": 80 / completion_stream_elapsed,
            "results": [
                {
                    "prompt_index": i,
                    "exact": result[0] == completion_refs[i][0] and result[1][-1].get("token_ids", []) == completion_refs[i][1],
                    "token_ids_exact": result[1][-1].get("token_ids", []) == completion_refs[i][1],
                    "text": result[0],
                }
                for i, result in enumerate(completion_stream_results)
            ],
        }
        summary["max_batch4"] = batches

        single = post_json(base, chat_payload(PROMPTS[0], 32))
        summary["max_batch4_single"] = {
            "text": completion_parts(single)[0],
            "token_ids": completion_parts(single)[1],
            "timings": single["timings"],
        }

    with Server(1) as server:
        baseline = post_json(server.base, chat_payload(PROMPTS[0], 32))
        baseline_text, baseline_ids = completion_parts(baseline)
        summary["max_batch1_single"] = {
            "text": baseline_text,
            "token_ids": baseline_ids,
            "timings": baseline["timings"],
        }
        summary["single_fallback_exact"] = (
            baseline_ids == summary["max_batch4_single"]["token_ids"] and
            baseline_text == summary["max_batch4_single"]["text"]
        )

    summary["all_exact"] = (
        summary["single_fallback_exact"] and
        all(batch["exact"] for batch in summary["max_batch4"].values())
    )
    out = ARTIFACTS / "e2e-results.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "all_exact": summary["all_exact"],
        "single_fallback_exact": summary["single_fallback_exact"],
        "b2_nonstream": summary["max_batch4"]["b2_nonstream"]["aggregate_tok_per_sec_wall"],
        "b4_nonstream": summary["max_batch4"]["b4_nonstream"]["aggregate_tok_per_sec_wall"],
        "sequential": summary["b4_isolated_sequential"]["aggregate_tok_per_sec_wall"],
        "artifacts": str(out),
    }, ensure_ascii=False, indent=2))
    return 0 if summary["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
