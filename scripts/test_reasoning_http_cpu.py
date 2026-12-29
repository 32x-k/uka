"""Exercise the real HTTP worker with a synthetic CPU tokenizer and decode."""

import json
import subprocess
import sys
import urllib.error
import urllib.request

from test_server_tools_cpu import collect_stream, complete, parse_sse, read_ids, server


def check(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def main(generator, fixture):
    model = "reasoning.gguf"
    subprocess.run([generator, model], check=True, timeout=10)
    with server(fixture, model, "why</think>AnswerSTOPextra") as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
            caps = json.load(response)["data"][0]["reasoning"]
        check(caps["default"] == "xhigh", caps)
        for stream in (False, True):
            for bad in (
                *({"messages": [{"role": "user", "content": [
                    {"type": "text", "text": "before"}, part,
                    {"type": "text", "text": "after"}]}]}
                  for part in ({"type": "video_url", "video_url": {"url": "bad"}},
                               {"type": "input_audio"}, {"type": "image_url"},
                               {"type": "image_url", "image_url": "data:image/png;base64,AAAA"},
                               {"type": "unknown", "text": "do not flatten"})),
                {"tool_choice": "required"},
                {"tool_choice": "none", "parallel_tool_calls": True},
                {"parallel_tool_calls": 0},
                {"tool_choice": {"type": "function", "function": {"name": "unknown"}},
                 "tools": [{"type": "function", "function": {"name": "f"}}]},
                {"messages": [{"role": "assistant", "tool_calls": [
                    {"function": {"name": "f", "arguments": "{bad"}}]}]},
                {"reasoning_effort": "high"},
                {"enable_thinking": 0},
                {"chat_template_kwargs": []},
                {"preserve_thinking": None},
                {"enable_thinking": False, "reasoning_effort": "low"},
                {
                    "reasoning_effort": "low",
                    "chat_template_kwargs": {"reasoning_effort": "medium"},
                },
            ):
                try:
                    complete(base, stream=stream, **bad)
                except urllib.error.HTTPError as exc:
                    check(exc.code == 400 and json.load(exc)["error"]["message"], exc.code)
                else:
                    raise RuntimeError(f"accepted invalid request {bad}")
        plain = json.loads(complete(base, stop="STOP"))
        ids = read_ids(stdout)
        chunks = parse_sse(
            complete(
                base, stop="STOP", stream=True, stream_options={"include_usage": True}
            )
        )
        check(ids == read_ids(stdout), "stream changed prefill")
        message = plain["choices"][0]["message"]
        check(
            (message["content"], message["reasoning_content"]) == ("Answer", "why"),
            plain,
        )
        check(collect_stream(chunks) == ("Answer", "why", []), chunks)
        check(chunks[-1]["choices"][0]["finish_reason"] == "stop", chunks)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            check(chunks[-1]["usage"][key] == plain["usage"][key], key)
        complete(base, reasoning_effort="low")
        check(ids != read_ids(stdout), "changed effort reused prompt")
        complete(base, reasoning_effort="none")
        disabled = read_ids(stdout)
        complete(base, chat_template_kwargs={"enable_thinking": False})
        check(disabled == read_ids(stdout) != ids, "off alias mismatch")

        # Pi sends a compaction prompt after the assistant/tool history.
        history = [
            {"role": "system", "content": "Summarize.\n\nRetain changes."},
            {"role": "user", "content": "Read x"},
            {"role": "assistant", "content": "Reading", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": {}}}
            ]},
            {"role": "tool", "name": "read", "tool_call_id": "call_1", "content": "OK"},
            {"role": "assistant", "content": None},
            {"role": "user", "content": "圧縮して"},
        ]
        complete(base, messages=history, stop="STOP")
        original = read_ids(stdout)

        def parts(s):
            if not s:
                return []
            return [{"type": "text", "text": s[:1]},
                    {"type": "text", "text": s[1:], "cache_control": {"type": "ephemeral"}}]

        multipart = [{"role": "system", "content": parts("Summarize.")},
                     {"role": "developer", "content": parts("Retain changes.")},
                     *[dict(m, content=parts(m["content"])) for m in history[1:]]]
        chunks = parse_sse(complete(base, messages=multipart, stream=True, stop=["STOP"],
                                    stream_options={"include_usage": True}, seed=42, n=1,
                                    user="pi", store=False, metadata={"purpose": "compaction"}))
        check(read_ids(stdout) == original, "multipart changed compaction prompt IDs")
        check(collect_stream(chunks) == ("Answer", "why", []), chunks)
        check(chunks[-1]["usage"]["prompt_tokens"] == len(original), chunks[-1])
        for args in ("", "  ", None, "{}"):
            multipart[3]["tool_calls"][0]["function"]["arguments"] = args
            result = json.loads(complete(base, messages=multipart, max_tokens=None, max_completion_tokens=4,
                                         temperature=None, top_p=None, seed=None, tool_choice=None,
                                         parallel_tool_calls=None))
            check(read_ids(stdout) == original, f"empty arguments changed IDs: {args!r}")
            check(result["usage"]["completion_tokens"] == 4, result)

    tools = [{"type": "function", "function": {"name": name}} for name in ("f", "g")]
    output = "".join(
        '<tool_call>{"name":"' + name + '","arguments":{}}</tool_call>'
        for name in ("f", "g")
    )
    with server(fixture, model, output) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        for opts, expected in (
            ({"tool_choice": "none"}, []),
            ({"tool_choice": "auto"}, ["f", "g"]),
            ({"tool_choice": "required", "parallel_tool_calls": False}, ["f"]),
            ({"tool_choice": tools[1]}, ["g"]),
        ):
            plain = json.loads(complete(base, tools=tools, enable_thinking=False, **opts))
            ids = read_ids(stdout)
            calls = plain["choices"][0]["message"].get("tool_calls", [])
            check([c["function"]["name"] for c in calls] == expected, plain)
            chunks = parse_sse(complete(base, tools=tools, enable_thinking=False, stream=True, **opts))
            check(ids == read_ids(stdout), "tool controls changed prefill")
            check([c["name"] for c in collect_stream(chunks)[2]] == expected, chunks)


if __name__ == "__main__":
    main(*sys.argv[1:])
