#!/usr/bin/env python3
"""Run with: python3 scripts/test_server_tools_cpu.py FIXTURE TOKENIZER_GGUF."""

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
def server(fixture, model, output=None, tool_format=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    env = {**os.environ, "UKA_CKPT_AUTOSAVE": "0", "UKA_HTTP_MAX_BATCH": "1"}
    if output is not None:
        env["UKA_FIXTURE_OUTPUT"] = output
    if tool_format is not None:
        env["UKA_TOOL_CALL_FORMAT"] = tool_format
    with subprocess.Popen([fixture, model, str(port)], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True, env=env) as proc:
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


def request(base, payload):
    req = urllib.request.Request(base + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return response.read().decode()


def complete(base, **options):
    payload = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 512, **options}
    return request(base, payload)


def read_ids(stdout):
    line = stdout.readline()
    assert line.strip(), "missing prompt token IDs"
    return list(map(int, line.split()))


def parse_sse(body):
    events = body.strip().split("\n\n")
    assert events[-1] == "data: [DONE]"
    return [json.loads(event.removeprefix("data: ")) for event in events[:-1]]


def collect_stream(chunks):
    content = ""
    reasoning = ""
    tools = {}
    for chunk in chunks:
        delta = chunk["choices"][0]["delta"]
        content += delta.get("content", "")
        reasoning += delta.get("reasoning_content", "")
        for update in delta.get("tool_calls", []):
            slot = tools.setdefault(update["index"], {"id": "", "type": "", "name": "", "arguments": ""})
            slot["id"] += update.get("id", "")
            slot["type"] += update.get("type", "")
            function = update.get("function", {})
            slot["name"] += function.get("name", "")
            slot["arguments"] += function.get("arguments", "")
    return content, reasoning, [tools[index] for index in sorted(tools)]


def test_reasoning_json(fixture, model):
    with server(fixture, model, "<think>because</think>Answer") as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        response = json.loads(complete(base))
        read_ids(stdout)
        choice = response["choices"][0]
        message = choice["message"]
        assert message["content"] == "Answer", message
        assert message["reasoning_content"] == "because", message
        assert "<think>" not in message["content"] and "</think>" not in message["content"]
        assert choice["finish_reason"] == "stop"
        print("PASS non-streaming think separation")


def test_multiple_tools_json(fixture, model):
    output = (
        '<tool_call>{"name":"get_weather","arguments":{"units":"c","city":"Paris"}}</tool_call>'
        '<tool_call>{"name":"calc","arguments":{"expr":"1+1"}}</tool_call>'
    )
    with server(fixture, model, output) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        response = json.loads(complete(base))
        read_ids(stdout)
        choice = response["choices"][0]
        message = choice["message"]
        assert choice["finish_reason"] == "tool_calls", choice
        assert message["content"] is None, message
        calls = message["tool_calls"]
        assert len(calls) == 2, calls
        assert all(call["type"] == "function" for call in calls)
        assert calls[0]["function"] == {"name": "get_weather", "arguments": '{"city":"Paris","units":"c"}'}
        assert calls[1]["function"] == {"name": "calc", "arguments": '{"expr":"1+1"}'}
        assert calls[0]["id"] != calls[1]["id"]
        print("PASS non-streaming multiple tool calls")


def test_multiple_tools_xml(fixture, model):
    output = (
        "<tool_call>\n<function=bash>\n<parameter=command>\nfind . -maxdepth 1\n</parameter>\n</function>\n</tool_call>"
        "<tool_call>\n<function=complex>\n"
        "<parameter=count>\n7\n</parameter>\n"
        "<parameter=enabled>\ntrue\n</parameter>\n"
        "<parameter=config>\n{\"z\":2,\"a\":1}\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    tools = [
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "complex", "parameters": {"type": "object", "properties": {
            "count": {"type": "number"},
            "enabled": {"type": "boolean"},
            "config": {"type": "object"},
        }}}},
    ]
    with server(fixture, model, output, tool_format="native-xml") as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        response = json.loads(complete(base, tools=tools))
        read_ids(stdout)
        choice = response["choices"][0]
        message = choice["message"]
        assert choice["finish_reason"] == "tool_calls", choice
        assert message["content"] is None, message
        calls = message["tool_calls"]
        assert len(calls) == 2, calls
        assert calls[0]["function"] == {"name": "bash", "arguments": '{"command":"find . -maxdepth 1"}'}
        assert calls[1]["function"] == {
            "name": "complex",
            "arguments": '{"config":{"a":1,"z":2},"count":7,"enabled":true}',
        }
        print("PASS non-streaming native XML tool calls with typed arguments")


def test_streaming_xml_typed_tool(fixture, model):
    output = (
        "Checking<tool_call>\n<function=complex>\n"
        "<parameter=count>\n7\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    tools = [{"type": "function", "function": {"name": "complex", "parameters": {"type": "object", "properties": {"count": {"type": "number"}}}}}]
    with server(fixture, model, output, tool_format="native-xml") as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        body = complete(base, stream=True, tools=tools)
        read_ids(stdout)
        chunks = parse_sse(body)
        content, _, streamed_tools = collect_stream(chunks[:-1])
        assert content == "Checking", content
        assert len(streamed_tools) == 1, streamed_tools
        assert streamed_tools[0]["name"] == "complex", streamed_tools
        assert streamed_tools[0]["arguments"] == '{"count":7}', streamed_tools
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls", chunks[-1]
        print("PASS streaming native XML tool call with typed arguments")


def test_streaming_reasoning_and_tool(fixture, model):
    output = '<think>why</think>Hello<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>'
    with server(fixture, model, output) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        body = complete(base, stream=True, stream_options={"include_usage": True})
        read_ids(stdout)
        chunks = parse_sse(body)
        content, reasoning, tools = collect_stream(chunks[:-1])
        assert content == "Hello", content
        assert reasoning == "why", reasoning
        assert "<tool_call>" not in content and "</tool_call>" not in content
        assert len(tools) == 1, tools
        assert tools[0]["type"] == "function", tools
        assert tools[0]["name"] == "get_weather", tools
        assert tools[0]["arguments"] == '{"city":"Paris"}', tools
        assert tools[0]["id"].startswith("call_uka-"), tools
        final = chunks[-1]
        assert final["choices"][0]["finish_reason"] == "tool_calls", final
        assert final["usage"]["completion_tokens"] > 0
        print("PASS streaming think, incremental tool_calls, and usage")


def test_tools_prompt_stability(fixture, model):
    tool_a = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string"}}},
        },
    }
    tool_b = {
        "function": {
            "parameters": {"properties": {"units": {"type": "string"}, "city": {"type": "string"}}, "type": "object"},
            "description": "Get weather",
            "name": "get_weather",
        },
        "type": "function",
    }
    with server(fixture, model, "A") as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        base_payload = {"messages": [{"role": "user", "content": "Weather?"}], "max_tokens": 1}
        json.loads(request(base, base_payload))
        no_tools = read_ids(stdout)

        payload_a = {**base_payload, "tools": [tool_a], "tool_choice": "auto"}
        payload_b = {**base_payload, "tools": [tool_b], "tool_choice": "auto"}
        json.loads(request(base, payload_a))
        ids_a = read_ids(stdout)
        json.loads(request(base, payload_b))
        ids_b = read_ids(stdout)
        assert ids_a == ids_b, (ids_a, ids_b)
        assert ids_a != no_tools

        payload_none = {**base_payload, "tools": [tool_a], "tool_choice": "none"}
        json.loads(request(base, payload_none))
        assert read_ids(stdout) == no_tools

        payload_forced = {
            **base_payload,
            "tools": [tool_a],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        }
        json.loads(request(base, payload_forced))
        forced_first = read_ids(stdout)
        json.loads(request(base, payload_forced))
        forced_second = read_ids(stdout)
        assert forced_first == forced_second
        assert forced_first != ids_a
        print("PASS deterministic tools serialization and tool_choice")


def test_history_and_max_completion_tokens(fixture, model):
    with server(fixture, model) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        payload = {
            "messages": [
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                }]},
                {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "72F"},
                {"role": "user", "content": "Thanks"},
            ],
            "max_completion_tokens": 2,
        }
        response = json.loads(request(base, payload))
        ids = read_ids(stdout)
        assert response["usage"]["prompt_tokens"] == len(ids)
        assert response["usage"]["completion_tokens"] == 2
        assert response["choices"][0]["message"]["content"] == "AB"
        assert response["choices"][0]["finish_reason"] == "length"
        print("PASS tool history accepted and max_completion_tokens alias")


def test(fixture, model):
    test_reasoning_json(fixture, model)
    test_multiple_tools_json(fixture, model)
    test_multiple_tools_xml(fixture, model)
    test_streaming_xml_typed_tool(fixture, model)
    test_streaming_reasoning_and_tool(fixture, model)
    test_tools_prompt_stability(fixture, model)
    test_history_and_max_completion_tokens(fixture, model)


if __name__ == "__main__":
    test(*sys.argv[1:])
