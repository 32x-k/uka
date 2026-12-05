#!/usr/bin/env python3
"""Compare upstream ABI and reference fingerprints for manual review (PyYAML)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from difflib import unified_diff
from hashlib import sha256
from html.parser import HTMLParser
from io import StringIO
import json
from pathlib import Path
import re
import sys
import tokenize
from urllib.request import Request, urlopen

import yaml


MANIFESTS = Path(__file__).resolve().parents[1] / "docs/third_party"
C_TOKENS = re.compile(
    r'(?P<layout>\\\r?\n|/\*.*?\*/|//[^\n]*)|'
    r'"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27|'
    r'\w+|<<=|>>=|##|<<|>>|&&|\|\||==|!=|<=|>=|->|\+\+|--|[^\s]', re.S
)


def fingerprint(parts):
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


class DocText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.in_document = False

    def handle_starttag(self, tag, attrs):
        if dict(attrs).get("role") == "main" or tag == "main":
            self.in_document = True
        if self.in_document and tag in {"section", "p", "li", "tr", "td", "th", "pre"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.in_document:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "main":
            self.in_document = False


def projection(kind, content):
    if kind == "c":
        # Preserve preprocessor directive boundaries and quoted literals.
        normalized = re.sub(r"\\\r?\n", "", content)
        tokens = [match.group() for match in C_TOKENS.finditer(normalized)
                  if match.lastgroup != "layout"]
        directives = [" ".join(line.split()) for line in projection("uncommented", normalized).splitlines()
                      if line.lstrip().startswith("#")]
        return {"tokens": tokens, "preprocessor": directives}
    if kind == "uncommented":
        return re.sub(
            r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\x27\\])*\x27',
            lambda match: " " if match.group().startswith("/") else match.group(),
            content, flags=re.S,
        )
    if kind == "github":
        data = json.loads(content)
        return {key: (" ".join(data[key].split()) if isinstance(data.get(key), str)
                      else data.get(key))
                for key in ("title", "state", "state_reason", "body", "comments", "merged")}
    if kind == "diff":
        return [line.strip() for line in content.splitlines()
                if line.startswith(("diff --git ", "+", "-"))
                and not line.startswith(("+++", "---"))]
    if kind == "html":
        parser = DocText()
        parser.feed(content)
        if not parser.parts:
            raise ValueError("expected a documentation body")
        return [" ".join(line.split()) for line in "".join(parser.parts).splitlines() if line.strip()]
    if kind == "python":
        return [(tokenize.tok_name[item.type], item.string)
                for item in tokenize.generate_tokens(StringIO(content).readline)
                if item.type not in {tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER}]
    raise ValueError(f"unknown projection: {kind}")


def read_manifest(name):
    return yaml.safe_load((MANIFESTS / name).read_text())


def fetch_projection(source):
    request = Request(source["url"], headers={"User-Agent": "uka-native-abi-watch"})
    with urlopen(request, timeout=20) as response:
        content = response.read().decode()
    return projection(source["kind"], content)


def check(source, online, against):
    if not online:
        return "offline (recorded reference and fingerprint validated)", []
    try:
        current = fetch_projection(source)
        observed = fingerprint(current)
        if observed == source["sha256"]:
            return "matches", []
        diff = []
        if against is not None:
            local = projection(source["kind"], (against / source["id"]).read_text())
            if fingerprint(local) != source["sha256"]:
                raise ValueError("local comparison file does not match the recorded fingerprint")
            diff = list(unified_diff(
                json.dumps(local, indent=2, sort_keys=True).splitlines(),
                json.dumps(current, indent=2, sort_keys=True).splitlines(),
                fromfile=f"{source['id']} (recorded)", tofile=f"{source['id']} (upstream)",
                lineterm="",
            ))
        return f"changed: recorded {source['sha256']}, observed {observed}", diff
    except (OSError, ValueError, tokenize.TokenError) as error:
        return f"fetch or comparison error: {error}", []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="compare live upstream projections")
    parser.add_argument("--against-dir", type=Path,
                        help="diff against local original source files named by manifest ID")
    args = parser.parse_args()
    if args.against_dir is not None and not args.fetch:
        parser.error("--against-dir requires --fetch")
    manifest = read_manifest("native_upstream.yaml")
    tinygrad = read_manifest("tinygrad.yaml")
    sources = manifest["sources"]
    tinygrad_source = next(source for source in sources if source["id"] == "tinygrad-queue")
    pin = tinygrad["upstream_commit"]
    url = tinygrad_source["url"]
    if (not re.fullmatch(r"[a-f0-9]{40}", pin) or
            url.replace("https://raw.githubusercontent.com/", "https://github.com/").split(f"/{pin}/")[0]
            != tinygrad["upstream_repo"] or f"/{pin}/" not in url):
        parser.error("tinygrad queue reference must match the attribution manifest")
    seen = set()
    for source in sources:
        if (source["id"] in seen or source["layer"] not in {"ABI_HW_DEFS", "PORTED_REFERENCE"}
                or not source["url"].startswith("https://") or not source["review"]
                or source["kind"] not in {"python", "c", "html", "github", "diff"}
                or not re.fullmatch(r"[a-f0-9]{64}", source["sha256"])):
            parser.error(f"invalid or duplicate source: {source['id']}")
        seen.add(source["id"])

    status = 0
    with ThreadPoolExecutor(max_workers=6) as executor:
        results = executor.map(lambda item: check(item, args.fetch, args.against_dir), sources)
        for source, (result, diff) in zip(sources, results):
            print(f"{source['id']} [{source['layer']}] {result}")
            if result.startswith(("changed", "fetch or comparison error")):
                print(f"  Review {source['review']} at {source['url']}")
                if diff:
                    print("\n".join(diff))
                status = max(status, 2 if result.startswith("fetch or comparison error") else 1)
    return status


if __name__ == "__main__":
    sys.exit(main())
