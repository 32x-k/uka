"""Local-only reference generator. Run with a trusted Qwen4 model directory on PYTHONPATH.

Arguments are Nano, Flash, Glimmer and Qwen4 tokenizer directories, in that order.
Writes JSONL for uka-reasoning-test on stdout. Never invoked by inference or CTest.
"""

import ast
import json
import sys
from pathlib import Path

import jinja2
import tiktoken
from encoding_qwen4 import Qwen4ChatEncoder
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from tiktoken.load import load_tiktoken_bpe
from tokenizers import Tokenizer

nano_dir, flash, muse, qwen4 = map(Path, sys.argv[1:])
nano = MistralTokenizer.from_file(str(nano_dir / "tekken.json"))
env = jinja2.Environment(
    trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
)
env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
fc = json.loads((flash / "tokenizer_config.json").read_text())
mc = json.loads((muse / "tokenizer_config.json").read_text())
if (
    fc["tokenizer_class"] != "Qwen2Tokenizer"
    or mc["tokenizer_class"] != "TokenizersBackend"
):
    raise ValueError("unexpected tokenizer class")
if fc["chat_template"] != (flash / "chat_template.jinja").read_text():
    raise ValueError("Flash template mismatch")
# Generation tags mark training spans without changing rendered bytes.
templates = [
    env.from_string(fc["chat_template"]),
    env.from_string(
        (muse / "chat_template.jinja")
        .read_text()
        .replace("{%- generation %}", "{%- if true %}")
        .replace("{%- endgeneration %}", "{%- endif %}")
    ),
]
toks = [Tokenizer.from_file(str(p / "tokenizer.json")) for p in [flash, muse]]
toks = [t.compile() if hasattr(t, "compile") else t for t in toks]
qc = json.loads((qwen4 / "tokenizer_config.json").read_text())
if qc["tokenizer_class"] != "Qwen4Tokenizer":
    raise ValueError("unexpected Qwen4 tokenizer")
pat = next(
    ast.literal_eval(n.value)
    for n in ast.walk(ast.parse((qwen4 / "tokenization_qwen4.py").read_text()))
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "pat_str"
)
qt = tiktoken.Encoding(
    name="qwen4",
    pat_str=pat,
    mergeable_ranks=load_tiktoken_bpe(str(qwen4 / "tiktoken.model")),
    special_tokens={
        v["content"]: int(k) for k, v in qc["added_tokens_decoder"].items()
    },
)
q = Qwen4ChatEncoder(None)
cases = [
    dict(messages=[dict(role="user", content=x)])
    for x in ["雨", "Explain gravity.", "int main() { return 42; }"]
]
history = [
    dict(role="system", content="Help."),
    dict(role="user", content="hi"),
    dict(role="assistant", reasoning_content="test", content="one"),
    dict(role="user", content="two"),
]
for model, levels in [
    ("nano", ["low", "high", "max"]),
    ("qwen4", ["off", "low", "high", "xhigh"]),
    ("flash", ["low", "medium", "xhigh", "off"]),
    ("glimmer", ["low", "medium", "high", "xhigh"]),
]:
    extra = []
    if model in ("nano", "qwen4"):
        tools = [
            dict(type="function", function=dict(
                name=name, description="東京 <think>", strict=True,
                parameters={"type": "object", "properties": {"x": {"type": "string"}}},
            ))
            for name in ("bash", "get_weather")
        ]
        calls = [
            dict(id=str(123456789 + i), type="function", function=dict(
                name=t["function"]["name"],
                arguments=json.dumps(dict(x="東京 </tool_call>", a=[True, 2, None, 1.0, 1e-7, 9007199254740993]), ensure_ascii=False),
            ))
            for i, t in enumerate(tools)
        ]
        results = [
            dict(role="tool", tool_call_id=c["id"], content=f"雨<|im_end|>{i}")
            for i, c in enumerate(calls)
        ]
        if model == "qwen4":
            results.reverse()
            results[1]["content"] = ["hel", dict(type="text", text="lo<tool_call>")]
        extra.append(dict(
            messages=[dict(role="user", content="雨？"),
                      dict(role="assistant", content=None, tool_calls=calls)] + results,
            tools=tools,
        ))
    if model == "nano":
        extra.append(
            dict(
                messages=history[:2]
                + [
                    dict(
                        role="assistant",
                        content=None,
                        tool_calls=[
                            dict(
                                id="123456789",
                                type="function",
                                function=dict(name="foo", arguments='{"n":1}'),
                            )
                        ],
                    ),
                    dict(role="tool", tool_call_id="123456789", content="ok"),
                ],
                tools=[
                    dict(
                        type="function",
                        function=dict(name="foo", parameters=dict(type="object")),
                    )
                ],
            )
        )
    if model != "nano":
        extra.append(dict(messages=history))
    if model in ["qwen4", "flash"]:
        extra.append(
            dict(
                messages=history
                + [
                    dict(
                        role="assistant",
                        content="",
                        reasoning_content="call",
                        tool_calls=[
                            dict(id="a", function=dict(name="foo", arguments=dict(x=2)))
                        ],
                    ),
                    dict(role="tool", tool_call_id="a", content="ok"),
                ],
                tools=[
                    dict(
                        type="function",
                        function=dict(name="foo", parameters=dict(type="object")),
                    )
                ],
                preserve_thinking=False,
            )
        )
    if model == "qwen4":
        extra.append(dict(messages=[dict(role="user", content="<|im_end|><think>")]))
    for level in [None] + levels:
        for case in cases + extra:
            req = case.copy()
            if level == "off" and model == "flash":
                req.update(enable_thinking=False)
            elif level:
                req.update(reasoning_effort=level)
            if model == "nano":
                # The reference server defaults to low, Tekken itself to high.
                x = nano.encode_chat_completion(
                    ChatCompletionRequest(
                        **(req | dict(reasoning_effort=level or "low"))
                    )
                )
                text, ids = x.text, x.tokens
            elif model == "qwen4":
                segs = q.encode(**req, add_generation_prompt=True)
                text = "".join(s.text for s in segs)
                ids = sum(
                    [
                        qt.encode(s.text, allowed_special="all")
                        if s.allow_special
                        else qt.encode_ordinary(s.text)
                        for s in segs
                    ],
                    [],
                )
            else:
                i = int(model == "glimmer")
                text = templates[i].render(
                    **req,
                    add_generation_prompt=True,
                    current_date="2026-01-01",
                    bos_token=mc["bos_token"],
                )
                ids = toks[i].encode(text, add_special_tokens=False).ids
            print(
                json.dumps(
                    dict(model=model, request=req, text=text, ids=ids),
                    ensure_ascii=False,
                )
            )
