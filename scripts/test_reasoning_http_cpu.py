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
                    check(exc.code == 400, exc.code)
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


if __name__ == "__main__":
    main(*sys.argv[1:])
