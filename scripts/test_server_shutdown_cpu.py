#!/usr/bin/env python3
"""Run with: python3 scripts/test_server_shutdown_cpu.py FIXTURE TOKENIZER_GGUF."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def start_server(fixture, model, extra_env=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {
        **os.environ,
        "UKA_CKPT_AUTOSAVE": "0",
        "UKA_HTTP_MAX_BATCH": "1",
        **(extra_env or {}),
    }
    proc = subprocess.Popen(
        [fixture, model, str(port)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 15
    while True:
        try:
            with urllib.request.urlopen(base + "/health", timeout=1):
                break
        except urllib.error.URLError:
            if proc.poll() is not None or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)
    return proc, base


def read_fixture_header(proc):
    for _ in range(2):
        line = proc.stdout.readline()
        assert line.strip(), "missing fixture tokenizer reference IDs"


def streaming_request(base, max_tokens=100):
    payload = {
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=10)


def terminate_and_verify(proc, timeout=5.0):
    started = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    try:
        returncode = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise AssertionError(f"SIGTERM shutdown exceeded {timeout:.1f}s")
    elapsed = time.monotonic() - started
    assert elapsed < timeout, elapsed
    assert returncode == 0, returncode
    stderr = proc.stderr.read()
    assert "[uka-server] Shutdown complete (signal=SIGTERM" in stderr, stderr
    return elapsed, stderr


def test_streaming_sigterm(fixture, model):
    proc = None
    response = None
    queued_response = None
    try:
        proc, base = start_server(
            fixture, model, {"UKA_FIXTURE_DECODE_DELAY_MS": "250"}
        )
        read_fixture_header(proc)
        response = streaming_request(base)
        first = response.readline()
        assert first.startswith(b"data: {"), first
        first_chunk = json.loads(first.decode().removeprefix("data: "))
        assert first_chunk["choices"][0]["finish_reason"] is None
        queued_response = streaming_request(base)
        elapsed, stderr = terminate_and_verify(proc)
        assert "scheduler=stopped" in stderr, stderr
    finally:
        if queued_response is not None:
            queued_response.close()
        if response is not None:
            response.close()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
    print(f"PASS active plus queued streaming generations SIGTERM exit cleanly in {elapsed:.3f}s")


def test_long_prefill_sigterm(fixture, model):
    proc = None
    response = None
    try:
        proc, base = start_server(
            fixture, model, {"UKA_FIXTURE_PREFILL_DELAY_MS": "30000"}
        )
        read_fixture_header(proc)
        response = streaming_request(base, max_tokens=1)
        time.sleep(0.2)
        elapsed, stderr = terminate_and_verify(proc)
        assert "scheduler=still-draining" in stderr, stderr
    finally:
        if response is not None:
            response.close()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
    print(f"PASS long in-flight prefill SIGTERM exits cleanly in {elapsed:.3f}s")


def test_partial_requests_sigint(fixture, model):
    proc, base = start_server(fixture, model, {
        "UKA_FIXTURE_HOLD_AFTER_RETURN": "1",
        "UKA_FIXTURE_DECODE_DELAY_MS": "250",
    })
    clients = []
    try:
        read_fixture_header(proc)
        address = ("127.0.0.1", int(base.rsplit(":", 1)[1]))
        for _ in range(8):
            client = socket.create_connection(address, timeout=5)
            clients.append(client)
            client.sendall(b"POST /v1/completions HTTP/1.1\r\nContent-Length: 99\r\n\r\n{")
        # The later request proves the accept loop has passed all partial reads.
        with streaming_request(base) as active:
            assert active.readline().startswith(b"data: {")
            with streaming_request(base):
                proc.send_signal(signal.SIGINT)
                for client in clients:
                    assert client.recv(1) == b"", "partial request still open"
                assert proc.poll() is None
                proc.stdin.write("\n")
                proc.stdin.flush()
                assert proc.wait(timeout=5) == 0
                assert "signal=SIGINT, scheduler=stopped" in proc.stderr.read()
    finally:
        for client in clients:
            client.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    test_partial_requests_sigint(sys.argv[1], sys.argv[2])
    test_streaming_sigterm(sys.argv[1], sys.argv[2])
    test_long_prefill_sigterm(sys.argv[1], sys.argv[2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
