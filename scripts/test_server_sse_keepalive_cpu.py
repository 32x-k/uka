#!/usr/bin/env python3
"""Run with: python3 scripts/test_server_sse_keepalive_cpu.py FIXTURE TOKENIZER_GGUF."""

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


@contextlib.contextmanager
def server(fixture, model, prefill_delay_ms):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "UKA_CKPT_AUTOSAVE": "0",
        "UKA_HTTP_MAX_BATCH": "1",
        "UKA_FIXTURE_PREFILL_DELAY_MS": str(prefill_delay_ms),
        "UKA_SSE_KEEPALIVE_MS": "100",
    }
    with subprocess.Popen([fixture, model, str(port)], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, env=env) as proc:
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
            yield base, proc
        finally:
            proc.terminate()
            proc.wait(timeout=5)


def stream_request(base):
    payload = {
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 1,
        "stream": True,
    }
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=45)


def read_stream(response):
    started = time.monotonic()
    raw = bytearray()
    data_lines = []
    pre_data_keepalives = []
    post_data_keepalives = 0
    first_data_elapsed = None
    while True:
        line = response.readline()
        if not line:
            break
        elapsed = time.monotonic() - started
        raw.extend(line)
        if line == b": keepalive\n":
            if first_data_elapsed is None:
                pre_data_keepalives.append(elapsed)
            else:
                post_data_keepalives += 1
        elif line.startswith(b"data: "):
            if first_data_elapsed is None:
                first_data_elapsed = elapsed
            data_lines.append(line)
    return bytes(raw), data_lines, pre_data_keepalives, post_data_keepalives, first_data_elapsed


def parse_data_lines(data_lines):
    content = ""
    finish_reasons = []
    done = False
    for line in data_lines:
        event = line.decode().strip()
        if event == "data: [DONE]":
            done = True
            continue
        chunk = json.loads(event.removeprefix("data: "))
        choice = chunk["choices"][0]
        content += choice["delta"].get("content", "")
        if choice["finish_reason"] is not None:
            finish_reasons.append(choice["finish_reason"])
    return content, finish_reasons, done


def test_long_prefill_keepalive(fixture, model):
    with server(fixture, model, 30000) as (base, _):
        request_started = time.monotonic()
        with stream_request(base) as response:
            header_elapsed = time.monotonic() - request_started
            raw, data_lines, pre_data_keepalives, post_data_keepalives, first_data_elapsed = read_stream(response)

        assert header_elapsed < 2, header_elapsed
        assert len(pre_data_keepalives) >= 2, pre_data_keepalives
        assert pre_data_keepalives[0] < 2, pre_data_keepalives
        assert first_data_elapsed is not None and first_data_elapsed >= 25, first_data_elapsed
        assert post_data_keepalives == 0, post_data_keepalives

        first_data_pos = raw.find(b"data: {")
        assert first_data_pos >= 0, raw
        assert raw[:first_data_pos].count(b": keepalive\n\n") >= 2, raw[:first_data_pos]
        assert raw[first_data_pos:].count(b": keepalive") == 0, raw[first_data_pos:]

        content, finish_reasons, done = parse_data_lines(data_lines)
        assert content == "A", content
        assert finish_reasons == ["length"], finish_reasons
        assert done
    print("PASS 30s prefill emits multiple pre-token SSE keepalive comments without content pollution")


def test_disconnect_before_first_token(fixture, model):
    with server(fixture, model, 1000) as (base, proc):
        response = stream_request(base)
        try:
            assert response.readline() == b": keepalive\n"
        finally:
            response.close()
        time.sleep(1.5)
        assert proc.poll() is None

        payload = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 1}
        req = urllib.request.Request(base + "/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as followup:
            body = json.loads(followup.read().decode())
        assert body["choices"][0]["message"]["content"] == "A"
        assert proc.poll() is None
    print("PASS client disconnect before first token closes cleanly and server remains usable")


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    test_long_prefill_keepalive(sys.argv[1], sys.argv[2])
    test_disconnect_before_first_token(sys.argv[1], sys.argv[2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
