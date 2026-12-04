#!/usr/bin/env python3
"""Run with: python3 scripts/test_translate_sidecar_cpu.py FIXTURE TOKENIZER_GGUF."""

import contextlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


CODE_BLOCK = '```python\nprint("x")\n```\n'
SCRIPT_OUTPUT = (
    "Here is code.\n"
    + CODE_BLOCK
    + "Done.\n"
)
EXPECTED_TRANSLATED_OUTPUT = (
    "これはコードです。\n"
    + CODE_BLOCK
    + "完了です。\n"
)

TRANSLATIONS = {
    ("Japanese", "English", "説明して。"): "Explain this.",
    ("Japanese", "English", "結果を教えて。"): "Tell me the result.",
    ("Japanese", "English", "時間がかかる"): "This takes time.",
    ("English", "Japanese", "Here is code."): "これはコードです。",
    ("English", "Japanese", "Done."): "完了です。",
}


class MockTranslateHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        if self.path.endswith("/chat/completions"):
            prompt = payload["messages"][0]["content"]
        else:
            prompt = payload["prompt"]
        match = re.search(
            r"<\|plamo:op\|>input lang=(Japanese|English)\n(.*?)\n<\|plamo:op\|>output lang=(Japanese|English)\n",
            prompt,
            re.DOTALL,
        )
        if not match:
            self.send_error(400, "bad PLaMo prompt")
            return
        source, text, target = match.groups()
        with self.server.lock:
            self.server.calls.append({"path": self.path, "source": source, "target": target, "text": text})
        if text == "時間がかかる":
            time.sleep(1.0)
        translated = TRANSLATIONS.get((source, target, text))
        if translated is None:
            translated = ("EN[" if target == "English" else "JP[") + text + "]"
        if self.path.endswith("/chat/completions"):
            body = {"choices": [{"message": {"role": "assistant", "content": translated}}]}
        else:
            body = {"choices": [{"text": translated}]}
        raw = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@contextlib.contextmanager
def mock_sidecar():
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockTranslateHandler)
    server.calls = []
    server.lock = threading.Lock()
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def uka_server(fixture, model, extra_env=None):
    port = free_port()
    env = {
        **os.environ,
        "UKA_CKPT_AUTOSAVE": "0",
        "UKA_HTTP_MAX_BATCH": "1",
        "UKA_FIXTURE_OUTPUT": SCRIPT_OUTPUT,
    }
    for key in ["UKA_TRANSLATE_URL", "UKA_TRANSLATE_MODEL", "UKA_TRANSLATE_ENDPOINT",
                "UKA_TRANSLATE_THINK", "UKA_TRANSLATE_TIMEOUT_MS"]:
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    base = f"http://127.0.0.1:{port}"
    with subprocess.Popen([fixture, model, str(port)], stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True, env=env) as proc:
        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    with urllib.request.urlopen(base + "/health", timeout=1):
                        break
                except urllib.error.URLError:
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        stderr = proc.stderr.read() if proc.stderr else ""
                        raise RuntimeError(f"fixture did not start: {stderr}")
                    time.sleep(0.05)
            yield base, proc
        finally:
            proc.terminate()
            proc.wait(timeout=5)


def post(base, endpoint, payload, timeout=10):
    req = urllib.request.Request(
        base + endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode()


def chat(base, prompt, stream=False, endpoint="/v1/chat/completions"):
    if endpoint == "/v1/chat/completions":
        payload = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 200, "stream": stream}
    else:
        payload = {"prompt": prompt, "max_tokens": 200, "stream": stream}
    return post(base, endpoint, payload)


def sse_text(body):
    events = body.strip().split("\n\n")
    assert events[-1] == "data: [DONE]"
    chunks = [json.loads(event.removeprefix("data: ")) for event in events[:-1]]
    text = "".join(chunk["choices"][0].get("delta", {}).get("content", "") for chunk in chunks)
    return text, chunks


def sidecar_calls(server):
    with server.lock:
        return list(server.calls)


def test_disabled(fixture, model):
    with mock_sidecar() as (mock, _url), uka_server(fixture, model) as (base, _proc):
        response = json.loads(chat(base, "Hello"))
        assert response["choices"][0]["message"]["content"] == SCRIPT_OUTPUT
        assert not sidecar_calls(mock)
    print("PASS disabled mode: zero sidecar calls and byte-identical fixture output")


def test_english_bypass(fixture, model):
    with mock_sidecar() as (mock, url), uka_server(fixture, model, {"UKA_TRANSLATE_URL": url}) as (base, _proc):
        response = json.loads(chat(base, "Explain this in English."))
        assert response["choices"][0]["message"]["content"] == SCRIPT_OUTPUT
        assert not sidecar_calls(mock)
    print("PASS pure English input: bypassed with zero sidecar calls")


def test_japanese_nonstreaming_and_streaming(fixture, model):
    prompt = "説明して。\n" + CODE_BLOCK + "結果を教えて。"
    with mock_sidecar() as (mock, url), uka_server(fixture, model, {"UKA_TRANSLATE_URL": url}) as (base, _proc):
        response = json.loads(chat(base, prompt))
        assert response["choices"][0]["message"]["content"] == EXPECTED_TRANSLATED_OUTPUT
        calls = sidecar_calls(mock)
        assert len(calls) == 4, calls
        assert all(CODE_BLOCK not in call["text"] and "print(\"x\")" not in call["text"] for call in calls)
        input_texts = [call["text"] for call in calls if call["source"] == "Japanese"]
        assert input_texts == ["説明して。", "結果を教えて。"], input_texts

        before = len(sidecar_calls(mock))
        body = chat(base, prompt, stream=True)
        text, chunks = sse_text(body)
        assert text == EXPECTED_TRANSLATED_OUTPUT, repr(text)
        content_chunks = [chunk for chunk in chunks
                          if chunk["choices"][0].get("delta", {}).get("content")]
        assert len(content_chunks) > 1, content_chunks
        stream_calls = sidecar_calls(mock)[before:]
        assert len(stream_calls) == 4, stream_calls
        assert all("print(\"x\")" not in call["text"] for call in stream_calls)
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    print("PASS Japanese non-streaming and SSE: prose translated, fenced code byte-preserved")


def test_think_and_inline_url_protection(fixture, model):
    output = "<think>secret plan</think>Done.\nSee `print` at https://example.com/x.\n"
    with mock_sidecar() as (mock, url):
        env = {"UKA_TRANSLATE_URL": url, "UKA_FIXTURE_OUTPUT": output}
        with uka_server(fixture, model, env) as (base, _proc):
            body = chat(base, "説明して。", stream=True)
            text, _chunks = sse_text(body)
            assert "<think>secret plan</think>" in text
            assert "`print`" in text
            assert "https://example.com/x." in text
            calls = sidecar_calls(mock)
            assert all("secret plan" not in call["text"] for call in calls)
            assert all("print" not in call["text"] or call["text"] == "説明して。" for call in calls)
            assert all("https://example.com" not in call["text"] for call in calls)
    print("PASS think blocks, inline code, and URLs are protected in streaming output")


def test_translate_think_enabled(fixture, model):
    output = "<think>secret plan</think>Done.\n"
    with mock_sidecar() as (mock, url), uka_server(fixture, model, {
        "UKA_TRANSLATE_URL": url,
        "UKA_TRANSLATE_THINK": "1",
        "UKA_FIXTURE_OUTPUT": output,
    }) as (base, _proc):
        body = chat(base, "説明して。", stream=True)
        text, _chunks = sse_text(body)
        assert text.startswith("<think>JP[secret plan]</think>"), repr(text)
        assert "完了です。" in text
        assert any(call["source"] == "English" and call["text"] == "secret plan"
                   for call in sidecar_calls(mock))
    print("PASS --translate-think mode translates think content while preserving tags")


def test_completions_endpoint_configurable(fixture, model):
    with mock_sidecar() as (mock, url), uka_server(fixture, model, {
        "UKA_TRANSLATE_URL": url,
        "UKA_TRANSLATE_ENDPOINT": "/v1/completions",
    }) as (base, _proc):
        response = json.loads(chat(base, "説明して。", endpoint="/v1/completions"))
        assert response["choices"][0]["text"] == EXPECTED_TRANSLATED_OUTPUT
        calls = sidecar_calls(mock)
        assert calls and all(call["path"] == "/v1/completions" for call in calls)
    print("PASS configurable /v1/completions sidecar endpoint")


def test_unreachable_and_timeout_fallback(fixture, model):
    unused = free_port()
    with uka_server(fixture, model, {
        "UKA_TRANSLATE_URL": f"http://127.0.0.1:{unused}",
        "UKA_TRANSLATE_TIMEOUT_MS": "150",
    }) as (base, _proc):
        response = json.loads(chat(base, "説明して。"))
        assert response["choices"][0]["message"]["content"] == SCRIPT_OUTPUT

    with mock_sidecar() as (_mock, url), uka_server(fixture, model, {
        "UKA_TRANSLATE_URL": url,
        "UKA_TRANSLATE_TIMEOUT_MS": "150",
    }) as (base, _proc):
        started = time.monotonic()
        response = json.loads(chat(base, "時間がかかる"))
        elapsed = time.monotonic() - started
        assert response["choices"][0]["message"]["content"] == SCRIPT_OUTPUT
        assert elapsed < 0.9, elapsed
    print("PASS unreachable and timed-out sidecar: clean source-text fallback")


def main():
    if len(sys.argv) != 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    fixture, model = sys.argv[1:]
    test_disabled(fixture, model)
    test_english_bypass(fixture, model)
    test_japanese_nonstreaming_and_streaming(fixture, model)
    test_think_and_inline_url_protection(fixture, model)
    test_translate_think_enabled(fixture, model)
    test_completions_endpoint_configurable(fixture, model)
    test_unreachable_and_timeout_fallback(fixture, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
