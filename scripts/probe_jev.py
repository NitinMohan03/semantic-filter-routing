"""Probe the Jev API and dump raw responses (M1, proposal 4.7 "Jev's API").

It sends a handful of yes/no filter prompts, saves every raw response to data/probe/,
and prints every JSON field path with an example value, so a format change shows up
before a paid collection run. Findings live in docs/jev_api.md; the mapping in JevCfg.

Usage:
    set JEV_API_KEY and JEV_BASE_URL in .env (see .env.example), then
    python scripts/probe_jev.py                     # TypeSafe /v1/systemone, JevCfg default body
    python scripts/probe_jev.py --path /v1/... --body body.json

`--body` is a JSON file holding the request body, with the placeholder "{prompt}" wherever
the prompt text goes. Without it, the JevCfg default body is sent: a `noul` and a yes/no
`choice` question about the shared prompt (docs/jev_api.md, decision D-13). Each call costs
about 400 input tokens (~$0.00002).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semroute.data.types import Query, Record, render_prompt  # noqa: E402
from semroute.config import JevCfg  # noqa: E402
from semroute.env import load_dotenv  # noqa: E402

DEFAULT_BODY = JevCfg().body
DEFAULT_PATH = JevCfg().path

# Mix of clear yes, clear no, and ambiguous cases to see how scores move.
EXAMPLES = [
    ("battery", "The review mentions battery problems.", "Battery dies after two hours, very disappointed.", True),
    ("battery", "The review mentions battery problems.", "Screen is gorgeous and the speakers are loud.", False),
    ("battery", "The review mentions battery problems.", "It gets warm when charging, not sure if that matters.", None),
    ("sarcasm", "The text is sarcastic.", "Oh great, another Monday. Just what I needed.", True),
    ("sarcasm", "The text is sarcastic.", "The meeting is scheduled for 3pm on Tuesday.", False),
    ("sarcasm", "The text is sarcastic.", "Sure, I'd love to help with that.", None),
    ("medical", "The abstract describes a randomized controlled trial.", "We randomly assigned 400 patients to drug or placebo.", True),
    ("medical", "The abstract describes a randomized controlled trial.", "We review the history of vaccine development.", False),
]


def field_paths(obj, prefix=""):
    """Yield (path, example_value) for every leaf in a JSON object."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from field_paths(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        if obj:
            yield from field_paths(obj[0], f"{prefix}[0]")
        else:
            yield prefix + "[]", []
    else:
        yield prefix, obj


def fill(template, prompt: str):
    if isinstance(template, str):
        return template.replace("{prompt}", prompt)
    if isinstance(template, dict):
        return {k: fill(v, prompt) for k, v in template.items()}
    if isinstance(template, list):
        return [fill(v, prompt) for v in template]
    return template


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=DEFAULT_PATH, help="endpoint path appended to JEV_BASE_URL")
    ap.add_argument("--body", type=Path, help="JSON request-body template containing {prompt}")
    ap.add_argument("--out", type=Path, default=Path("data/probe"))
    ap.add_argument("--n", type=int, default=len(EXAMPLES))
    args = ap.parse_args()

    load_dotenv()
    key = os.environ.get("JEV_API_KEY")
    base = os.environ.get("JEV_BASE_URL")
    if not key or not base:
        print("Set JEV_API_KEY and JEV_BASE_URL first (see .env.example).", file=sys.stderr)
        return 2

    template = json.loads(args.body.read_text()) if args.body else DEFAULT_BODY
    args.out.mkdir(parents=True, exist_ok=True)
    url = base.rstrip("/") + args.path
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    seen_paths: dict[str, object] = {}
    with httpx.Client(timeout=60) as client:
        for i, (qid, cond, text, expected) in enumerate(EXAMPLES[: args.n]):
            prompt = render_prompt(Query(id=qid, filter=cond), Record(id=str(i), text=text))
            t0 = time.perf_counter()
            resp = client.post(url, headers=headers, json=fill(template, prompt))
            latency = time.perf_counter() - t0
            try:
                payload = resp.json()
            except ValueError:
                payload = {"_raw_text": resp.text}
            dump = {
                "status": resp.status_code,
                "latency_s": round(latency, 3),
                "expected": expected,
                "prompt": prompt,
                "response_headers": {k: v for k, v in resp.headers.items() if "ratelimit" in k.lower()},
                "response": payload,
            }
            (args.out / f"probe_{i:02d}.json").write_text(json.dumps(dump, indent=2, ensure_ascii=False))
            print(f"[{i}] HTTP {resp.status_code} in {latency:.2f}s  expected={expected}")
            if resp.status_code != 200:
                print(json.dumps(payload, indent=2)[:1000])
                continue
            for path, val in field_paths(payload):
                seen_paths.setdefault(path, val)

    print("\nField paths seen (first example value):")
    for path, val in sorted(seen_paths.items()):
        print(f"  {path} = {json.dumps(val)[:80]}")
    print(f"\nRaw dumps in {args.out}/. Record findings in docs/jev_api.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
