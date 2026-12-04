"""Jev scorers (proposal 4.2: "Jev, output probability" and "Jev, confidence score").

The request body and the location/meaning of each field come from `JevCfg`, so a
format change only touches the config. The defaults follow the TypeSafe API as
probed on 2026-12-02 (docs/jev_api.md, decision D-13).

Both scorers read the *same* cached response, so running both costs one call
per record.

Field kinds (`JevField.kind`) and the answer each scorer reports:
  p_match       value is P(record matches) directly; answer = P >= 0.5
  p_chosen      value is P(the answer Jev chose); P(match) = v if answer == yes else
                1 - v; answer = the parsed answer (needs answer_path)
  margin        value is Jev's `confidence` = 2 * P(chosen) - 1 (0 = coin flip,
                1 = certain); P(match) = (1 + v) / 2 if answer == yes else (1 - v) / 2;
                answer = the parsed answer (needs answer_path)
  top_logprobs  value is a list of {"token", "logprob"} (OpenAI-style);
                P(match) = softmax over yes-like vs no-like tokens; answer = P >= 0.5
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import numpy as np
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from semroute.config import JevCfg, JevField
from semroute.scorers.base import Scorer, Usage, to_logit

_PATH_TOKEN = re.compile(r"([^.\[\]]+)|\[(\d+)\]")


def get_path(obj: Any, path: str) -> Any:
    """get_path(resp, "choices[0].logprobs.content[0].top_logprobs")"""
    cur = obj
    for name, idx in _PATH_TOKEN.findall(path):
        if name:
            if not isinstance(cur, dict) or name not in cur:
                raise KeyError(f"{path!r}: missing key {name!r}")
            cur = cur[name]
        else:
            i = int(idx)
            if not isinstance(cur, list) or i >= len(cur):
                raise KeyError(f"{path!r}: index [{i}] out of range")
            cur = cur[i]
    return cur


def parse_answer(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().strip(".\"'").lower()
        if v.startswith("yes") or v == "true":
            return True
        if v.startswith("no") or v == "false":
            return False
    return None


YES = {"yes", "true"}
NO = {"no", "false"}


def yes_prob_from_top_logprobs(entries: list[dict]) -> float:
    """Normalised P(yes) from top-k logprobs; 0.5 if neither side appears."""
    yes, no = [], []
    for e in entries:
        tok = str(e.get("token", "")).strip().lower()
        if tok in YES:
            yes.append(e["logprob"])
        elif tok in NO:
            no.append(e["logprob"])
    if not yes and not no:
        return 0.5
    lse = lambda xs: np.logaddexp.reduce(xs) if xs else -np.inf  # noqa: E731
    ly, ln = lse(yes), lse(no)
    return float(1.0 / (1.0 + np.exp(ln - ly)))


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (408, 409, 429) or exc.response.status_code >= 500
    return isinstance(exc, (httpx.TransportError, httpx.TimeoutException))


def _fill(template: Any, prompt: str) -> Any:
    if isinstance(template, str):
        return template.replace("{prompt}", prompt)
    if isinstance(template, dict):
        return {k: _fill(v, prompt) for k, v in template.items()}
    if isinstance(template, list):
        return [_fill(v, prompt) for v in template]
    return template


class JevClient:
    """Thin HTTP client. Credentials come from the environment, never the config file."""

    def __init__(self, cfg: JevCfg, client: httpx.Client | None = None):
        self.cfg = cfg
        key = os.environ.get(cfg.api_key_env)
        base = cfg.base_url or os.environ.get(cfg.base_url_env)
        if client is None and (not key or not base):
            raise RuntimeError(
                f"Jev needs {cfg.api_key_env} and {cfg.base_url_env} (or jev.base_url) set; see .env.example")
        self.url = (base or "").rstrip("/") + cfg.path
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.http = client or httpx.Client(timeout=cfg.timeout_s)

    @retry(retry=retry_if_exception(_retryable), stop=stop_after_attempt(6),
           wait=wait_exponential(multiplier=1, min=1, max=60), reraise=True)
    def request(self, prompt: str) -> tuple[dict[str, Any], Usage]:
        resp = self.http.post(self.url, headers=self.headers, json=_fill(self.cfg.body, prompt))
        resp.raise_for_status()
        data = resp.json()
        usage = Usage()
        if self.cfg.input_tokens_path:
            try:
                usage.input_tokens = int(get_path(data, self.cfg.input_tokens_path))
                usage.output_tokens = int(get_path(data, self.cfg.output_tokens_path or ""))
            except (KeyError, TypeError, ValueError):
                pass
        return data, usage


class JevScorer(Scorer):
    """One Jev field as a scorer. Use `make_jev_scorers` to get both sharing a client."""

    def __init__(self, name: str, field: JevField, cfg: JevCfg, client: JevClient | None, **kw):
        # params identify the *request*, not the field, so prob/conf share cache entries
        super().__init__(model_id=cfg.model_id, params={"body": cfg.body, "path": cfg.path}, **kw)
        self.name, self.field, self.cfg, self.client = name, field, cfg, client

    def _call(self, prompt: str) -> tuple[dict[str, Any], Usage]:
        if self.client is None:
            raise RuntimeError("JevScorer has no client (cache-only mode) and the response is not cached")
        return self.client.request(prompt)

    def _call_many(self, prompts):
        if self.cfg.max_workers <= 1 or len(prompts) <= 1:
            return super()._call_many(prompts)
        import time

        def one(p):
            t0 = time.perf_counter()
            raw, usage = self._call(p)
            return raw, usage, time.perf_counter() - t0

        with ThreadPoolExecutor(self.cfg.max_workers) as ex:
            return list(ex.map(one, prompts))

    def _extract(self, raw: dict[str, Any]) -> tuple[float, float | None, bool | None]:
        value = get_path(raw, self.field.path)
        if self.field.kind == "top_logprobs":
            p = yes_prob_from_top_logprobs(value)
            return p, float(to_logit(p)), p >= 0.5
        v = float(value) / (100.0 if self.field.scale == "percent" else 1.0)
        if self.field.kind == "p_match":
            return v, float(to_logit(v)), v >= 0.5
        answer = None
        if self.cfg.answer_path:
            try:
                answer = parse_answer(get_path(raw, self.cfg.answer_path))
            except KeyError:
                answer = None
        if answer is None:
            raise ValueError(f"{self.name}: kind {self.field.kind!r} needs a parseable yes/no "
                             f"answer at {self.cfg.answer_path!r}")
        if self.field.kind == "p_chosen":
            p = v if answer else 1.0 - v
        elif self.field.kind == "margin":
            p = (1.0 + v) / 2.0 if answer else (1.0 - v) / 2.0
        else:  # pragma: no cover - guarded by pydantic Literal
            raise ValueError(self.field.kind)
        return p, float(to_logit(p)), answer


def make_jev_scorers(cfg: JevCfg, cache=None, ledger=None, client: JevClient | None = None,
                     offline: bool = False) -> dict[str, JevScorer]:
    """Build `jev_prob` and `jev_conf` (whichever have a field configured)."""
    if client is None and not offline:
        client = JevClient(cfg)
    out = {}
    if cfg.prob is not None:
        out["jev_prob"] = JevScorer("jev_prob", cfg.prob, cfg, client, cache=cache, ledger=ledger)
    if cfg.conf is not None:
        out["jev_conf"] = JevScorer("jev_conf", cfg.conf, cfg, client, cache=cache, ledger=ledger)
    return out
