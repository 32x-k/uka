#!/usr/bin/env python3
"""Run with: python3 scripts/test_server_cpu.py FIXTURE TOKENIZER_GGUF [BASELINE_FIXTURE]."""

import contextlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


@contextlib.contextmanager
def server(fixture, model, extra_env=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = {**os.environ, "UKA_CKPT_AUTOSAVE": "0", **(extra_env or {})}
    stderr_parts = []
    with tempfile.TemporaryFile() as stderr_file:
        with subprocess.Popen([fixture, model, str(port)], stdout=subprocess.PIPE,
                              stderr=stderr_file, text=True, env=env) as proc:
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
                yield base, proc.stdout, proc, stderr_parts
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                stderr_file.seek(0)
                stderr_parts.append(stderr_file.read().decode(errors="replace"))


def complete(base, **options):
    payload = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 1, **options}
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return response.read().decode()


def read_ids(stdout):
    line = stdout.readline()
    assert line.strip(), "missing prompt token IDs"
    return list(map(int, line.split()))


def test(fixture, model, baseline=None):
    if baseline:
        with server(baseline, model) as (base, stdout, _proc, _stderr_parts):
            read_ids(stdout)
            read_ids(stdout)
            complete(base)
            legacy_ids = read_ids(stdout)

    with server(fixture, model) as (base, stdout, proc, stderr_parts):
        on_ids, off_ids = read_ids(stdout), read_ids(stdout)
        assert off_ids != on_ids
        if baseline:
            assert on_ids == legacy_ids, (on_ids, legacy_ids)

        with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
            models = json.loads(response.read().decode())
        assert models["object"] == "list"
        assert len(models["data"]) == 1
        model_info = models["data"][0]
        assert model_info["id"] == "qwen3.8-flash-next"
        assert model_info["object"] == "model"
        assert model_info["owned_by"] == "uka"
        assert isinstance(model_info["context_length"], int) and model_info["context_length"] > 0
        assert model_info["backend"] in {"gguf", "exl3"}
        assert "bpw" in model_info
        assert model_info["bpw"] is None or model_info["bpw"] > 0
        print(f"PASS /v1/models observability fields: {model_info}")
        cases = [
            ("default", {}, on_ids),
            ("enable_thinking=false", {"chat_template_kwargs": {"enable_thinking": False}}, off_ids),
            ("reasoning_effort=none", {"reasoning_effort": "none"}, off_ids),
            ("enable_thinking=true", {"chat_template_kwargs": {"enable_thinking": True}}, on_ids),
            ("either field disables thinking",
             {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "none"}, off_ids),
            ("ignore invalid field types",
             {"chat_template_kwargs": {"enable_thinking": "false"}, "reasoning_effort": False}, on_ids),
            ("ignore invalid kwargs type", {"chat_template_kwargs": []}, on_ids),
        ]
        for name, options, expected in cases:
            response = json.loads(complete(base, **options))
            actual = read_ids(stdout)
            assert actual == expected, (name, actual, expected)
            assert response["usage"]["prompt_tokens"] == len(actual)
            print(f"PASS {name}: {actual}")

        for options, expect_usage in [
            ({}, False),
            ({"stream_options": {"include_usage": True}}, True),
            ({"stream_options": {"include_usage": False}}, False),
            ({"stream_options": {"include_usage": "true"}}, False),
        ]:
            body = complete(base, stream=True, **options)
            assert read_ids(stdout) == on_ids
            events = body.strip().split("\n\n")
            assert events[-1] == "data: [DONE]"
            chunks = [json.loads(event.removeprefix("data: ")) for event in events[:-1]]
            assert chunks[0]["choices"][0]["delta"]["content"] == "A"
            assert all("timings" not in chunk and "usage" not in chunk for chunk in chunks[:-1])
            final = chunks[-1]
            assert final["choices"][0]["finish_reason"] == "length"
            timings = final["timings"]
            spec_counters = {"spec_steps", "spec_drafts", "spec_accepted"}
            numeric_keys = {
                "prefill_ms", "decode_ms", "tok_per_sec", "cache_hit_tokens",
                "new_prefill_tokens", "cache_hit_rate", *spec_counters,
            }
            assert set(timings) == {*numeric_keys, "cache_miss_reason", "cache_first_diff_pos"}
            assert all(timings[key] == 0 for key in spec_counters)
            assert all(isinstance(timings[key], (int, float)) and timings[key] >= 0 for key in numeric_keys)
            assert timings["cache_hit_tokens"] == 2
            assert timings["new_prefill_tokens"] == len(on_ids) - 2
            assert abs(timings["cache_hit_rate"] - 2 / len(on_ids)) < 1e-6
            assert timings["cache_miss_reason"] == "none"
            assert timings["cache_first_diff_pos"] is None
            assert ("usage" in final) == expect_usage
            if expect_usage:
                assert final["usage"] == {"prompt_tokens": len(on_ids), "completion_tokens": 1,
                                          "total_tokens": len(on_ids) + 1,
                                          "prompt_tokens_details": {
                                              "cached_tokens": timings["cache_hit_tokens"],
                                          }}
            print(f"PASS final SSE chunk {options}: timings{', usage' if expect_usage else ''}")

    stderr = stderr_parts[0]
    start_pattern = (
        r"\[uka-server\] #\d+ POST /v1/chat/completions start \| "
        r"prompt=(\d+) \(cache_hit=(\d+)\) \| new_prefill=(\d+)"
    )
    start_match = re.search(start_pattern, stderr)
    assert start_match, stderr
    assert [int(group) for group in start_match.groups()] == [len(on_ids), 2, len(on_ids) - 2]
    print("PASS request start log: id, prompt tokens, cache hit")

    progress_env = {
        "UKA_FIXTURE_PREFILL_DELAY_MS": "24",
        "UKA_PREFILL_LOG_INTERVAL_MS": "1",
    }
    with server(fixture, model, progress_env) as (base, stdout, proc, stderr_parts):
        read_ids(stdout)
        read_ids(stdout)
        complete(base)
        read_ids(stdout)
    stderr = stderr_parts[0]
    start_match = re.search(start_pattern, stderr)
    assert start_match, stderr
    progress_lines = re.findall(
        r"\[uka-server\] #\d+ prefill progress \| prefill=(\d+)/(\d+) tokens \| elapsed=", stderr
    )
    assert len(progress_lines) >= 2, stderr
    processed_values = [int(processed) for processed, _total in progress_lines]
    assert processed_values == sorted(processed_values)
    assert all(0 < processed <= int(start_match.group(3)) for processed in processed_values)
    assert all(int(total) == int(start_match.group(3)) for _processed, total in progress_lines)
    print(f"PASS prefill progress logs: {len(progress_lines)} periodic entries")


if __name__ == "__main__":
    test(*sys.argv[1:])
