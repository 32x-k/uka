#!/usr/bin/env python3
"""Run with: python3 scripts/test_server_cache_observer_cpu.py FIXTURE TOKENIZER_GGUF."""

import contextlib
import json
import math
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


@contextlib.contextmanager
def server(fixture, model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "UKA_CKPT_AUTOSAVE": "0",
        "UKA_FIXTURE_CACHE_MODE": "stateful",
        "UKA_HTTP_MAX_BATCH": "1",
    }
    with subprocess.Popen([fixture, model, str(port)], stdout=subprocess.PIPE,
                          text=True, env=env) as proc:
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
            yield base, proc.stdout
        finally:
            proc.terminate()
            proc.wait(timeout=5)


def read_ids(stdout):
    line = stdout.readline()
    assert line.strip(), "missing prompt token IDs"
    return list(map(int, line.split()))


def post_chat(base, messages, **extra):
    payload = {"messages": messages, "max_tokens": 1, **extra}
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.loads(response.read().decode())


def get_cache(base):
    with urllib.request.urlopen(base + "/v1/runtime/cache", timeout=5) as response:
        return json.loads(response.read().decode())


def common_prefix_len(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def assert_cache_endpoint_shape(snapshot):
    assert set(snapshot) == {"live", "ram_checkpoint_store", "nvme_checkpoint_disk"}
    live = snapshot["live"]
    assert live["tokens"] == live["kv_tokens"] == live["gdn_tokens"]
    assert all(isinstance(live[key], int) and live[key] >= 0 for key in live)
    ram = snapshot["ram_checkpoint_store"]
    assert set(ram) == {"slots", "bytes", "max_slots", "max_bytes"}
    assert all(isinstance(ram[key], int) and ram[key] >= 0 for key in ram)
    disk = snapshot["nvme_checkpoint_disk"]
    assert set(disk) == {"enabled", "entries", "bytes", "budget_bytes"}
    assert isinstance(disk["enabled"], bool)
    assert all(isinstance(disk[key], int) and disk[key] >= 0
               for key in ("entries", "bytes", "budget_bytes"))


def assert_timing(timings, hit, prompt_len, reason, first_diff):
    assert timings["cache_hit_tokens"] == hit
    assert timings["new_prefill_tokens"] == prompt_len - hit
    assert math.isclose(timings["cache_hit_rate"], hit / prompt_len, rel_tol=1e-6)
    assert timings["cache_miss_reason"] == reason
    assert timings["cache_first_diff_pos"] == first_diff


def test(fixture, model):
    with server(fixture, model) as (base, stdout):
        read_ids(stdout)  # reference encoding with thinking enabled
        read_ids(stdout)  # reference encoding with thinking disabled

        initial = get_cache(base)
        assert_cache_endpoint_shape(initial)
        assert initial["live"]["tokens"] == 0
        assert initial["ram_checkpoint_store"]["slots"] == 0
        assert initial["nvme_checkpoint_disk"] == {
            "enabled": False, "entries": 0, "bytes": 0, "budget_bytes": 0,
        }
        print("PASS runtime cache endpoint initial schema")

        first_response = post_chat(
            base,
            [{"role": "user", "content": "Hello"}],
            checkpoint_key="observer-first",
        )
        first_ids = read_ids(stdout)
        assert_timing(first_response["timings"], 0, len(first_ids), "cold", None)
        after_first = get_cache(base)
        assert_cache_endpoint_shape(after_first)
        assert after_first["live"]["tokens"] == len(first_ids)
        assert after_first["ram_checkpoint_store"]["slots"] == 1
        assert after_first["ram_checkpoint_store"]["bytes"] == len(first_ids) * 4
        print("PASS cold cache telemetry and RAM checkpoint occupancy")

        second_messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "Next"},
        ]
        second_response = post_chat(base, second_messages)
        second_ids = read_ids(stdout)
        assert second_ids[:len(first_ids)] == first_ids
        assert_timing(second_response["timings"], len(first_ids), len(second_ids),
                      "none", len(first_ids))
        print("PASS live-prefix reuse telemetry")

        third_response = post_chat(base, [{"role": "user", "content": "Goodbye"}])
        third_ids = read_ids(stdout)
        overlap = common_prefix_len(second_ids, third_ids)
        assert overlap > 0 and overlap < len(third_ids)
        assert_timing(third_response["timings"], 0, len(third_ids),
                      "prefix_mismatch", overlap)
        final = get_cache(base)
        assert_cache_endpoint_shape(final)
        assert final["live"]["tokens"] == len(third_ids)
        assert final["ram_checkpoint_store"]["slots"] == 1
        print("PASS prefix mismatch first-diff telemetry and final runtime cache snapshot")


if __name__ == "__main__":
    test(*sys.argv[1:])
