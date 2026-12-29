#!/usr/bin/env python3
"""Run with: python3 scripts/test_server_security_cpu.py FIXTURE TOKENIZER_GGUF."""

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


@contextlib.contextmanager
def server(fixture, model, extra_env=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = {**os.environ, "UKA_CKPT_AUTOSAVE": "0", "UKA_HTTP_MAX_BATCH": "1"}
    if extra_env:
        env.update(extra_env)
    with subprocess.Popen([fixture, model, str(port)], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, env=env) as proc:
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


def request(base, endpoint, payload=None, method=None):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(base + endpoint, data=data, headers=headers,
                                 method=method or ("POST" if payload is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            return response.status, response.headers, response.read().decode()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read().decode()


def chat_payload(content, **extra):
    return {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
        **extra,
    }


def image_payload(url):
    return chat_payload([{"type": "image_url", "image_url": {"url": url}}])


def read_ids(stdout):
    line = stdout.readline()
    assert line.strip(), "missing prompt token IDs"
    return list(map(int, line.split()))


def assert_no_wildcard_cors(headers, label):
    for name in ("Access-Control-Allow-Origin", "Access-Control-Allow-Headers", "Access-Control-Allow-Methods"):
        assert headers.get(name) is None, (label, name, headers)


def test_image_url_policy(fixture, model):
    rejected = [
        "/etc/passwd",
        "../secret.png",
        "file:///etc/passwd",
        "http://127.0.0.1/image.png",
        "https://example.com/image.png",
    ]
    with server(fixture, model, {"UKA_FIXTURE_VISION": "1"}) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        for url in rejected:
            status, _, body = request(base, "/v1/chat/completions", image_payload(url))
            assert status == 400, (url, status, body)
            assert "inline base64 data URI" in body, (url, body)
            print(f"PASS reject image_url {url.split(':', 1)[0]}")

        valid = "data:image/png;base64,iVBORw0KGgo="
        status, _, body = request(base, "/v1/chat/completions", image_payload(valid))
        assert status == 200, (status, body)
        ids = read_ids(stdout)
        assert 248053 in ids and 248056 in ids and 248054 in ids, ids
        print("PASS accept inline base64 image data URI")


def test_cors_headers(fixture, model):
    with server(fixture, model) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)

        status, headers, _ = request(base, "/health")
        assert status == 200
        assert_no_wildcard_cors(headers, "GET /health")
        status, headers, _ = request(base, "/v1/health")
        assert status == 200
        assert_no_wildcard_cors(headers, "GET /v1/health")

        status, headers, _ = request(base, "/v1/chat/completions", chat_payload("Hello"))
        assert status == 200
        assert_no_wildcard_cors(headers, "JSON chat response")
        read_ids(stdout)

        status, headers, body = request(base, "/v1/chat/completions", chat_payload("Hello", stream=True))
        assert status == 200
        assert body.strip().endswith("data: [DONE]")
        assert_no_wildcard_cors(headers, "SSE chat response")
        read_ids(stdout)

        status, headers, _ = request(base, "/v1/chat/completions", method="OPTIONS")
        assert status == 204
        assert_no_wildcard_cors(headers, "OPTIONS preflight")
        print("PASS no wildcard CORS on JSON, SSE, and preflight responses")


def nested_payload(depth):
    payload = chat_payload("Hello")
    current = payload
    for _ in range(depth):
        current["nested"] = {}
        current = current["nested"]
    return payload


def test_json_nesting_depth_limit(fixture, model):
    with server(fixture, model) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)

        status, _, body = request(base, "/v1/chat/completions", nested_payload(63))
        assert status == 200, (status, body)
        read_ids(stdout)

        status, _, body = request(base, "/v1/chat/completions", nested_payload(64))
        assert status == 400, (status, body)
        assert "Invalid JSON body" in body, body
        print("PASS deeply nested JSON rejected with HTTP 400")


def read_raw_response(sock):
    response = b""
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            return response
        response += chunk


def test_concurrent_connection_cap(fixture, model):
    with server(fixture, model) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        parsed = urllib.parse.urlsplit(base)
        held = []
        try:
            for _ in range(32):
                sock = socket.create_connection((parsed.hostname, parsed.port), timeout=3)
                sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n")
                held.append(sock)

            with socket.create_connection((parsed.hostname, parsed.port), timeout=3) as probe:
                probe.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                response = read_raw_response(probe)
            assert response.startswith(b"HTTP/1.1 503 Service Unavailable"), response
        finally:
            for sock in held:
                sock.close()
        print("PASS concurrent connection cap returns HTTP 503")


def test_invalid_bind_host_fails_closed(fixture, model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {
        **os.environ,
        "UKA_CKPT_AUTOSAVE": "0",
        "UKA_FIXTURE_BIND_HOST": "not-a-numeric-ipv4-address",
    }
    with subprocess.Popen([fixture, model, str(port)], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, env=env) as proc:
        try:
            rc = proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
            raise AssertionError("invalid bind host did not terminate the server")
        _, stderr = proc.communicate()
        assert rc != 0, (rc, stderr)
        assert "invalid bind host" in stderr, stderr
    print("PASS invalid bind host fails closed")


def test(fixture, model):
    test_image_url_policy(fixture, model)
    test_cors_headers(fixture, model)
    test_json_nesting_depth_limit(fixture, model)
    test_concurrent_connection_cap(fixture, model)
    test_invalid_bind_host_fails_closed(fixture, model)


if __name__ == "__main__":
    test(*sys.argv[1:])
