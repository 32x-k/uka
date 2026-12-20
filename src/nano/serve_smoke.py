"""Loopback test. Run inside a single dual-GPU job with the server binary and model directory."""

import http.client
import json
import signal
import subprocess
import sys


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def request(data, port, status=200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(data).encode(),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        check(response.status == status, f"HTTP {response.status}")
        if status != 200 or not data.get("stream"):
            return json.load(response)
        check(response.getheader("Content-Type", "").startswith("text/event-stream"), "SSE")
        done = False
        choices = []
        for line in response:
            if not line.strip():
                continue
            check(line.startswith(b"data: ") and not done, "unexpected SSE data")
            if line.strip() == b"data: [DONE]":
                done = True
                continue
            obj = json.loads(line[6:].decode("utf-8"))
            check(obj["object"] == "chat.completion.chunk", "chunk type")
            choices.append(obj["choices"][0])
        check(done and choices and choices[0]["delta"]["role"] == "assistant", "incomplete stream")
        return choices
    finally:
        conn.close()


def smoke(port):
    check("error" in request({"messages": []}, port, 400), "empty messages")
    message = {"role": "user", "content": "「こんにちは」とだけ日本語で返答してください。"}
    body = {"model": "mistral-5-nano", "messages": [message],
            "max_tokens": 1024, "stream": True}
    choices = request(body, port)
    answer = "".join(c["delta"].get("content", "") for c in choices)
    print("stream", len(choices), repr(answer), choices[-1]["finish_reason"], flush=True)
    check("こんにちは" in answer and choices[-1]["finish_reason"] == "stop", "Japanese stream")

    message["content"] = ("Call the weather tool for Tokyo now. Set city to Tokyo. "
                          "Do not answer in prose.")
    body["tools"] = [{
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get current weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]},
        },
    }]
    for stream in (False, True):
        body["stream"] = stream
        result = request(body, port)
        if stream:
            calls = [call for c in result for call in c["delta"].get("tool_calls", [])]
            finish = result[-1]["finish_reason"]
        else:
            choice = result["choices"][0]
            calls = choice["message"].get("tool_calls", [])
            finish = choice["finish_reason"]
        print("stream", stream, calls, finish, flush=True)
        check(finish == "tool_calls" and len(calls) == 1, "expected one tool call")
        fn = calls[0]["function"]
        check(fn["name"] == "weather" and json.loads(fn["arguments"]) == {"city": "Tokyo"},
              "incorrect tool or arguments")


def main(binary, directory, port="18080"):
    process = subprocess.Popen([binary, "--serve", directory, "--port", port, "--max-seq", "32768"],
                               stdout=subprocess.PIPE, text=True)
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith("listening "):
                break
        else:
            raise RuntimeError("server exited before listening")
        smoke(int(port))
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        rc = process.wait()
        print("server rc", rc, flush=True)
        check(rc == 0, f"server exit {rc}")


if __name__ == "__main__":
    main(*sys.argv[1:])
