#!/usr/bin/env python3
"""Run with: python3 scripts/test_server_cache_observer_cpu.py FIXTURE TOKENIZER_GGUF."""

import contextlib
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


@contextlib.contextmanager
def server(fixture, model, extra_env=None):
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
    for key in (
        "UKA_PREFIX_CHECKPOINT_SLOTS",
        "UKA_CKPT_MAX_SLOTS",
        "UKA_PREFIX_CHECKPOINT_MAX_MB",
        "UKA_CKPT_MAX_MB",
        "UKA_PREFIX_CHECKPOINT",
        "UKA_PREFIX_CHECKPOINT_POST_DECODE",
        "UKA_PREFIX_CHECKPOINT_DECODE",
    ):
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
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


def post_chat_stream_final(base, messages, **extra):
    payload = {
        "messages": messages,
        "max_tokens": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        body = response.read().decode()
    events = body.strip().split("\n\n")
    assert events[-1] == "data: [DONE]"
    chunks = [json.loads(event.removeprefix("data: ")) for event in events[:-1]]
    final = chunks[-1]
    assert final["choices"][0]["finish_reason"] == "length"
    assert "usage" in final
    return final


def get_cache(base):
    with urllib.request.urlopen(base + "/v1/runtime/cache", timeout=5) as response:
        return json.loads(response.read().decode())


def wait_for_ram_checkpoint(base, slots, token_len=None, timeout=2.0):
    deadline = time.monotonic() + timeout
    while True:
        ram = get_cache(base)["ram_checkpoint_store"]
        if ram["slots"] == slots and (token_len is None or ram["bytes"] == token_len * 4):
            return ram
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out waiting for RAM checkpoint slots={slots}: {ram}")
        time.sleep(0.01)


def delete_cache(base):
    req = urllib.request.Request(base + "/v1/runtime/cache", method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as err:
        raw = err.read().decode()
        return err.code, json.loads(raw) if raw else {}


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
    assert set(ram) == {"slots", "bytes", "max_slots", "max_bytes", "hits", "protected_slots"}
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


def assert_usage(usage, prompt_len, completion_tokens, cached_tokens):
    assert usage["prompt_tokens"] == prompt_len
    assert usage["completion_tokens"] == completion_tokens
    assert usage["total_tokens"] == prompt_len + completion_tokens
    assert usage["prompt_tokens_details"] == {"cached_tokens": cached_tokens}


def test(fixture, model):
    with server(fixture, model, {"UKA_FIXTURE_DECODE_DELAY_MS": "250"}) as (base, stdout):
        read_ids(stdout)  # reference encoding with thinking enabled
        read_ids(stdout)  # reference encoding with thinking disabled

        initial = get_cache(base)
        assert_cache_endpoint_shape(initial)
        assert initial["live"]["tokens"] == 0
        assert initial["ram_checkpoint_store"]["slots"] == 0
        assert initial["ram_checkpoint_store"]["max_slots"] == 32
        assert initial["ram_checkpoint_store"]["hits"] == 0
        assert initial["ram_checkpoint_store"]["protected_slots"] == 0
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
        assert_usage(first_response["usage"], len(first_ids), 1, 0)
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
        assert_usage(second_response["usage"], len(second_ids), 1, len(first_ids))
        print("PASS live-prefix reuse telemetry")

        third_response = post_chat(base, [{"role": "user", "content": "Goodbye"}])
        third_ids = read_ids(stdout)
        overlap = common_prefix_len(second_ids, third_ids)
        assert overlap > 0 and overlap < len(third_ids)
        assert_timing(third_response["timings"], 0, len(third_ids),
                      "prefix_mismatch", overlap)
        assert_usage(third_response["usage"], len(third_ids), 1, 0)
        final = get_cache(base)
        assert_cache_endpoint_shape(final)
        assert final["live"]["tokens"] == len(third_ids)
        assert final["ram_checkpoint_store"]["slots"] == 1
        print("PASS prefix mismatch first-diff telemetry and final runtime cache snapshot")

        status, cleared = delete_cache(base)
        assert status == 200, (status, cleared)
        assert cleared["status"] == "cleared"
        released = cleared["released"]
        assert released["live_tokens"] == len(third_ids)
        assert released["ram_slots"] == 1
        assert released["ram_bytes"] == len(first_ids) * 4
        assert released["disk_entries"] == 0 and released["disk_bytes"] == 0
        assert released["slots"] == 1
        assert released["bytes"] == len(first_ids) * 4
        remaining = cleared["remaining"]
        assert_cache_endpoint_shape(remaining)
        assert remaining["live"]["tokens"] == 0
        assert remaining["ram_checkpoint_store"]["slots"] == 0
        assert remaining["ram_checkpoint_store"]["bytes"] == 0
        after_delete = get_cache(base)
        assert after_delete["live"]["tokens"] == 0
        assert after_delete["ram_checkpoint_store"]["slots"] == 0
        assert after_delete["ram_checkpoint_store"]["bytes"] == 0
        print("PASS DELETE runtime cache releases live and checkpoint state")

        cold_response = post_chat(base, [{"role": "user", "content": "Goodbye"}])
        cold_ids = read_ids(stdout)
        assert cold_ids == third_ids
        assert_timing(cold_response["timings"], 0, len(cold_ids), "cold", None)
        assert_usage(cold_response["usage"], len(cold_ids), 1, 0)
        print("PASS first request after DELETE is a cold cache miss")

        in_flight = {}
        def run_long_request():
            try:
                in_flight["response"] = post_chat(
                    base,
                    [{"role": "user", "content": "Long running"}],
                    max_tokens=3,
                    checkpoint_key="observer-in-flight",
                )
            except Exception as exc:
                in_flight["error"] = exc

        worker = threading.Thread(target=run_long_request)
        worker.start()
        long_ids = read_ids(stdout)
        assert long_ids
        status, conflict = delete_cache(base)
        assert status == 409, (status, conflict)
        assert "in flight" in conflict["error"]["message"]
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert "error" not in in_flight, in_flight["error"]
        assert in_flight["response"]["usage"]["completion_tokens"] == 3
        during_after = get_cache(base)
        assert during_after["live"]["tokens"] > len(long_ids)
        assert during_after["ram_checkpoint_store"]["slots"] == 1
        print("PASS DELETE during in-flight inference returns 409 without corrupting the job")

        status, final_clear = delete_cache(base)
        assert status == 200, (status, final_clear)
        assert get_cache(base)["ram_checkpoint_store"]["slots"] == 0
        print("PASS runtime cache can be cleared after in-flight job completion")

        stream_cold_final = post_chat_stream_final(
            base,
            [{"role": "user", "content": "Stream Hello"}],
        )
        stream_cold_ids = read_ids(stdout)
        assert stream_cold_final["timings"]["cache_hit_tokens"] == 0
        assert_usage(stream_cold_final["usage"], len(stream_cold_ids), 1, 0)
        print("PASS streaming cold-miss usage reports zero cached tokens")

        stream_hit_messages = [
            {"role": "user", "content": "Stream Hello"},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "Stream Next"},
        ]
        stream_hit_final = post_chat_stream_final(base, stream_hit_messages)
        stream_hit_ids = read_ids(stdout)
        assert stream_hit_ids[:len(stream_cold_ids)] == stream_cold_ids
        stream_hit = stream_hit_final["timings"]["cache_hit_tokens"]
        assert stream_hit > 0
        assert_usage(stream_hit_final["usage"], len(stream_hit_ids), 1, stream_hit)
        print("PASS streaming prefix-hit usage reports cached tokens")


def test_checkpoint_hit_stats(fixture, model):
    with server(fixture, model) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        messages = [{"role": "user", "content": "Hello"}]
        first_response = post_chat(base, messages, checkpoint_key="shared-root")
        first_ids = read_ids(stdout)
        assert first_response["timings"]["cache_hit_tokens"] == 0
        assert get_cache(base)["ram_checkpoint_store"]["hits"] == 0

        for content in ("Goodbye", "Another branch"):
            post_chat(base, [{"role": "user", "content": content}])
            read_ids(stdout)
            repeat_response = post_chat(base, messages)
            repeat_ids = read_ids(stdout)
            assert repeat_ids == first_ids
            assert_timing(repeat_response["timings"], len(first_ids), len(first_ids), "none", None)
            assert_usage(repeat_response["usage"], len(first_ids), 1, len(first_ids))

        ram = get_cache(base)["ram_checkpoint_store"]
        assert ram["hits"] == 2
        assert ram["protected_slots"] == 1
        print("PASS checkpoint restore hits update runtime statistics and protection")


def test_fixed_system_prefix_boundary(fixture, model):
    extra_env = {
        "UKA_PREFIX_CHECKPOINT": "1",
    }
    with server(fixture, model, extra_env) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        system_message = {
            "role": "system",
            "content": "Stable Pi instructions for compaction reuse. Keep this fixed across sessions.",
        }
        first_messages = [system_message, {"role": "user", "content": "original history that will be compacted"}]
        first_response = post_chat(base, first_messages)
        first_ids = read_ids(stdout)
        assert first_response["timings"]["cache_hit_tokens"] == 0
        ram_after_first = get_cache(base)["ram_checkpoint_store"]
        assert ram_after_first["slots"] == 2
        print("PASS fixed system boundary and post-prefill checkpoints coexist")

        compacted_messages = [system_message, {"role": "user", "content": "summary of replaced history"}]
        compacted_response = post_chat(base, compacted_messages)
        compacted_ids = read_ids(stdout)
        hit = compacted_response["timings"]["cache_hit_tokens"]
        assert 0 < hit < len(compacted_ids)
        assert hit < 1024
        assert compacted_ids[:hit] == first_ids[:hit]
        assert hit < common_prefix_len(first_ids, compacted_ids)
        assert_timing(compacted_response["timings"], hit, len(compacted_ids), "none", hit)
        print("PASS non-aligned fixed system prefix survives compaction rewrite")


def test_post_decode_checkpoint_reuse(fixture, model):
    extra_env = {
        "UKA_PREFIX_CHECKPOINT": "1",
        "UKA_FIXTURE_OUTPUT": "A",
    }
    with server(fixture, model, extra_env) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        messages = [{"role": "user", "content": "Hello"}]
        first_response = post_chat(base, messages, max_tokens=4, return_token_ids=True)
        first_ids = read_ids(stdout)
        generated_ids = first_response["token_ids"]
        assert generated_ids
        committed_len = len(first_ids) + len(generated_ids)
        ram_after_first = wait_for_ram_checkpoint(base, 1, committed_len)
        assert ram_after_first["slots"] == 1
        assert ram_after_first["bytes"] == committed_len * 4
        print("PASS post-decode checkpoint replaces redundant post-prefill tail")

        post_chat(base, [{"role": "user", "content": "unrelated branch"}])
        read_ids(stdout)
        continuation_messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "Next"},
        ]
        continuation_response = post_chat(base, continuation_messages)
        continuation_ids = read_ids(stdout)
        assert continuation_ids[:committed_len] == (first_ids + generated_ids)
        assert_timing(continuation_response["timings"], committed_len, len(continuation_ids),
                      "none", committed_len)
        print("PASS post-decode checkpoint is reused after live-state divergence")


def test_post_decode_checkpoint_opt_out(fixture, model):
    extra_env = {
        "UKA_PREFIX_CHECKPOINT": "1",
        "UKA_PREFIX_CHECKPOINT_POST_DECODE": "0",
        "UKA_FIXTURE_OUTPUT": "A",
    }
    with server(fixture, model, extra_env) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        response = post_chat(base, [{"role": "user", "content": "Hello"}], max_tokens=4)
        ids = read_ids(stdout)
        assert response["usage"]["completion_tokens"] == 1
        ram = get_cache(base)["ram_checkpoint_store"]
        assert ram["slots"] == 1
        assert ram["bytes"] == len(ids) * 4
        print("PASS post-decode checkpoint opt-out retains only post-prefill state")


def test_slot_override_and_branch_compaction(fixture, model):
    extra_env = {
        "UKA_PREFIX_CHECKPOINT": "1",
        "UKA_PREFIX_CHECKPOINT_SLOTS": "5",
    }
    with server(fixture, model, extra_env) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        initial = get_cache(base)["ram_checkpoint_store"]
        assert initial["max_slots"] == 5

        messages = [{"role": "user", "content": "Hello"}]
        post_chat(base, messages)
        first_ids = read_ids(stdout)
        assert get_cache(base)["ram_checkpoint_store"]["slots"] == 1

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "Next"},
        ]
        post_chat(base, messages)
        second_ids = read_ids(stdout)
        assert second_ids[:len(first_ids)] == first_ids
        ram_after_second = get_cache(base)["ram_checkpoint_store"]
        assert ram_after_second["slots"] == 1
        assert ram_after_second["bytes"] == len(second_ids) * 4

        messages += [
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "Third"},
        ]
        post_chat(base, messages)
        third_ids = read_ids(stdout)
        ram_after_third = get_cache(base)["ram_checkpoint_store"]
        assert ram_after_third["slots"] == 1
        assert ram_after_third["bytes"] == len(third_ids) * 4
        print("PASS slot override and auto same-branch checkpoint compaction")


if __name__ == "__main__":
    test(*sys.argv[1:])
    test_checkpoint_hit_stats(*sys.argv[1:])
    test_fixed_system_prefix_boundary(*sys.argv[1:])
    test_post_decode_checkpoint_reuse(*sys.argv[1:])
    test_post_decode_checkpoint_opt_out(*sys.argv[1:])
    test_slot_override_and_branch_compaction(*sys.argv[1:])
