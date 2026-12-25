"""Exercise pre-SSE validation and raw JSON delivery with the CPU fixture."""
import json
import subprocess
import sys
import urllib.error

from test_server_tools_cpu import collect_stream, complete, parse_sse, read_ids, server


def main(generator, fixture):
    model = "structured.gguf"
    subprocess.run([generator, model], check=True, timeout=10)
    content = '{"s":"<think>hello</think>"}'
    schema = {"type": "object", "properties": {"s": {"type": "string"}},
              "required": ["s"], "additionalProperties": False}
    spec = {"name": "test", "strict": True, "schema": schema}
    with server(fixture, model, content) as (base, stdout):
        read_ids(stdout)
        read_ids(stdout)
        for stream in (False, True):
            for bad in (
                None, "json", {}, {"type": "xml"}, {"type": "text", "strict": True},
                {"type": "json_object", "schema": {}}, {"type": "json_schema"},
                *({"type": "json_schema", "json_schema": {**spec, **override}}
                  for override in ({"name": "bad name"}, {"strict": 1}, {"schema": []},
                                   {"schema": {**schema, "required": []}},
                                   {"schema": {**schema, "additionalProperties": True}},
                                   {"schema": {**schema, "required": ["s", "s"]}},
                                   {"schema": {**schema, "pattern": ".*"}})),
            ):
                try:
                    complete(base, response_format=bad, stream=stream)
                except urllib.error.HTTPError as exc:
                    if exc.code != 400 or "response_format" not in json.load(exc)["error"]["message"]:
                        raise
                else:
                    raise RuntimeError(f"accepted {bad}")
            for fmt in ({"type": "json_object"}, {"type": "json_schema", "json_schema": spec}):
                body = complete(base, response_format=fmt, stream=stream)
                read_ids(stdout)
                if stream:
                    chunks = parse_sse(body)
                    if collect_stream(chunks) != (content, "", []):
                        raise RuntimeError(body)
                    choice = chunks[-1]["choices"][0]
                else:
                    choice = json.loads(body)["choices"][0]
                    if choice["message"]["content"] != content:
                        raise RuntimeError(body)
                if choice["finish_reason"] != "stop":
                    raise RuntimeError(body)


if __name__ == "__main__":
    main(*sys.argv[1:])
