#!/usr/bin/env python3
"""Run with: python3 scripts/test_server_batch_cpu.py FIXTURE TOKENIZER_GGUF."""

import concurrent.futures
import contextlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request


@contextlib.contextmanager
def server(fixture, model, max_batch, delay_ms=30):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    fd, stats_path = tempfile.mkstemp(prefix="uka-batch-stats-")
    os.close(fd)
    os.unlink(stats_path)
    env = {
        **os.environ,
        "UKA_CKPT_AUTOSAVE": "0",
        "UKA_HTTP_MAX_BATCH": str(max_batch),
        "UKA_FIXTURE_DECODE_DELAY_MS": str(delay_ms),
        "UKA_FIXTURE_PREFILL_DELAY_MS": str(delay_ms),
        "UKA_FIXTURE_BATCH_STATS": stats_path,
    }
    with subprocess.Popen([fixture, model, str(port)], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, env=env) as proc:
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    with urllib.request.urlopen(base + "/health", timeout=1):
                        break
                except urllib.error.URLError:
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            yield base, stats_path
        finally:
            proc.terminate()
            proc.wait(timeout=5)
            if os.path.exists(stats_path):
                os.unlink(stats_path)


def request(base, endpoint, payload):
    req = urllib.request.Request(
        base + endpoint,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=15) as response:
        return response.read().decode()


def chat_payload(prompt, max_tokens, **extra):
    return {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        **extra,
    }


def run_concurrent(base, items, endpoint="/v1/chat/completions"):
    barrier = threading.Barrier(len(items))

    def one(item):
        barrier.wait()
        return json.loads(request(base, endpoint, item))

    with concurrent.futures.ThreadPoolExecutor(len(items)) as pool:
        return list(pool.map(one, items))


def read_widths(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [int(line) for line in f if line.strip()]


def test_concurrent_batch(fixture, model):
    with server(fixture, model, 4, delay_ms=80) as (base, stats_path):
        max_tokens = [2, 3, 4, 4]
        responses = run_concurrent(base, [
            chat_payload(f"Hello {i}", max_tokens[i]) for i in range(4)
        ])
        assert len(responses) == 4
        for i, response in enumerate(responses):
            choice = response["choices"][0]
            assert choice["finish_reason"] == "length"
            assert response["usage"]["completion_tokens"] == max_tokens[i]
            assert choice["message"]["content"] == "ABCD"[:max_tokens[i]]
        widths = read_widths(stats_path)
        assert widths and max(widths) == 4, widths

        streaming = [
            chat_payload("Stream one", 3, stream=True, return_token_ids=True),
            chat_payload("Stream two", 2, stream=True, return_token_ids=True),
        ]
        barrier = threading.Barrier(2)

        def stream_one(payload):
            barrier.wait()
            return request(base, "/v1/chat/completions", payload)

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            bodies = list(pool.map(stream_one, streaming))
        for body, expected in zip(bodies, ["ABC", "AB"]):
            events = body.strip().split("\n\n")
            assert events[-1] == "data: [DONE]"
            text = "".join(
                json.loads(event.removeprefix("data: "))["choices"][0]["delta"].get("content", "")
                for event in events[:-2]
            )
            final = json.loads(events[-2].removeprefix("data: "))
            assert text == expected
            assert final["choices"][0]["finish_reason"] == "length"
            assert len(final["token_ids"]) == len(expected)
        widths = read_widths(stats_path)
        assert max(widths) == 4 and any(width >= 2 for width in widths), widths

        stopped = run_concurrent(base, [
            chat_payload("Stop here", 4, stop="C"),
            chat_payload("No stop", 4),
        ])
        assert stopped[0]["choices"][0]["message"]["content"] == "AB"
        assert stopped[0]["choices"][0]["finish_reason"] == "stop"
        assert stopped[1]["choices"][0]["message"]["content"] == "ABCD"
        assert stopped[1]["choices"][0]["finish_reason"] == "length"

        mixed = run_concurrent(base, [
            chat_payload("Greedy one", 2),
            chat_payload("Sampled", 2, temperature=0.7, top_p=0.8, top_k=20, seed=123),
            chat_payload("Greedy two", 2),
        ])
        assert all(response["choices"][0]["message"]["content"] == "AB" for response in mixed)

        barrier = threading.Barrier(2)

        def cancel_stream():
            barrier.wait()
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps(chat_payload("Cancel me", 4, stream=True)).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15) as response:
                response.read(1)

        def survivor():
            barrier.wait()
            return json.loads(request(base, "/v1/chat/completions", chat_payload("Survivor", 4)))

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            cancelled = pool.submit(cancel_stream)
            survived = pool.submit(survivor)
            cancelled.result(timeout=15)
            survivor_response = survived.result(timeout=15)
        assert survivor_response["choices"][0]["message"]["content"] == "ABCD"
        assert survivor_response["choices"][0]["finish_reason"] == "length"

        completion = json.loads(request(base, "/v1/completions", {
            "prompt": "Plain prompt",
            "max_tokens": 3,
        }))
        assert completion["object"] == "text_completion"
        assert completion["choices"][0]["text"] == "ABC"
        assert completion["usage"]["completion_tokens"] == 3
    print("PASS concurrent B=4, streaming, cancellation, independent sampling/stop/max_tokens, /v1/completions")


def test_single_fallback(fixture, model):
    with server(fixture, model, 1, delay_ms=15) as (base, stats_path):
        responses = run_concurrent(base, [
            chat_payload("Fallback one", 2),
            chat_payload("Fallback two", 2),
        ])
        assert all(response["choices"][0]["message"]["content"] == "AB" for response in responses)
        assert not read_widths(stats_path)
    print("PASS max_batch=1 serialized fallback")


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    test_concurrent_batch(sys.argv[1], sys.argv[2])
    test_single_fallback(sys.argv[1], sys.argv[2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
