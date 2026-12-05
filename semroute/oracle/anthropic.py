"""Claude as the strong LLM ("oracle"), paid (D-18).

One Messages API call per record, with the same filter prompt every other model sees
(semroute.data.types.render_prompt). The answer comes back as structured output
{"match": bool}, so there is no free-text parsing.

Request settings (AnthropicOracleCfg), and why:
  model      claude-haiku-5-5 ($0.10 / $0.50 per MTok) or claude-sonnet-5-5 ($2 / $10).
  thinking   "disabled" (Haiku) or "between_tools" (Sonnet 5.5's way to turn thinking off)
             keeps each answer to a few output tokens; "adaptive" lets the model think.
  effort     "low": the usual starting point for classification.
  fallbacks  "default" (beta server-side-fallback-2026-07-01): a declined request is
             re-run server-side on a fallback model. Not available on Haiku. Anything still
             declined comes back as a refusal and is recorded, never guessed.
  retries    the SDK retries 408/409/429/5xx and connection errors with backoff.

Every raw result is cached (key = model + prompt + request settings) and every call goes
to the ledger with its token counts, so reruns are free and spend is tracked.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from semroute.cache import ResponseCache, check_offline, make_key
from semroute.config import AnthropicOracleCfg
from semroute.data.types import Query, Record, render_prompt
from semroute.ledger import Ledger
from semroute.oracle.base import OracleResult, StrongLLM

SYSTEM = (
    "You judge whether a database record satisfies a condition. "
    "Decide from the record text alone and answer in the required JSON format."
)

MATCH_SCHEMA = {
    "type": "object",
    "properties": {"match": {"type": "boolean"}},
    "required": ["match"],
    "additionalProperties": False,
}

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicOracle(StrongLLM):
    def __init__(self, cfg: AnthropicOracleCfg, cache: ResponseCache | None = None,
                 ledger: Ledger | None = None, client=None, purpose: str = "oracle_collect"):
        self.cfg = cfg
        self.model_id = cfg.model
        self.cache = cache
        self.ledger = ledger
        self.purpose = purpose
        self._client = client
        # everything that can change the answer is part of the cache key
        self.params = {
            "system": SYSTEM, "schema": MATCH_SCHEMA, "thinking": cfg.thinking,
            "effort": cfg.effort, "max_tokens": cfg.max_tokens, "fallbacks": cfg.fallbacks,
        }

    @property
    def client(self):
        if self._client is None:
            import anthropic

            # credentials resolve from the environment (ANTHROPIC_API_KEY or an
            # `ant auth login` profile); nothing is read from the config file
            self._client = anthropic.Anthropic(max_retries=self.cfg.max_retries, timeout=self.cfg.timeout_s)
        return self._client

    # ---- one request ----
    def request_kwargs(self, prompt: str) -> dict[str, Any]:
        return dict(
            model=self.model_id,
            max_tokens=self.cfg.max_tokens,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            thinking={"type": self.cfg.thinking},
            output_config={"effort": self.cfg.effort,
                           "format": {"type": "json_schema", "schema": MATCH_SCHEMA}},
        )

    def _request(self, prompt: str) -> tuple[dict[str, Any], int, int, float]:
        kwargs = self.request_kwargs(prompt)
        t0 = time.perf_counter()
        if self.cfg.fallbacks:
            resp = self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        latency = time.perf_counter() - t0
        return self._parse(resp), resp.usage.input_tokens, resp.usage.output_tokens, latency

    @staticmethod
    def _parse(resp) -> dict[str, Any]:
        out: dict[str, Any] = {"match": None, "stop_reason": resp.stop_reason,
                               "served_by": getattr(resp, "model", None), "refusal_category": None}
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            out["refusal_category"] = getattr(details, "category", None) if details else None
            return out
        if resp.stop_reason == "max_tokens":
            return out  # cut off before the JSON answer; recorded as unanswered
        text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
        if text is not None:
            try:
                out["match"] = bool(json.loads(text)["match"])
            except (ValueError, KeyError, TypeError):
                out["parse_error"] = text[:200]
        return out

    # ---- many records ----
    def judge_records(self, query: Query, records: list[Record]) -> list[OracleResult]:
        prompts = [render_prompt(query, r) for r in records]
        keys = [make_key(self.model_id, p, self.params) for p in prompts]
        raws: list[tuple[dict, float | None, bool] | None] = [None] * len(records)

        todo = []
        for i, k in enumerate(keys):
            hit = self.cache.get(k) if self.cache is not None else None
            if hit is not None:
                raws[i] = (hit["response"], hit["latency_s"], True)
                self._log(query, records[i], 0, 0, hit["latency_s"], True)
            else:
                todo.append(i)

        check_offline(self.model_id, len(todo))

        def call(i: int):
            return i, self._request(prompts[i])

        if todo:
            workers = max(1, min(self.cfg.max_workers, len(todo)))
            with ThreadPoolExecutor(workers) as ex:
                for i, (raw, n_in, n_out, latency) in ex.map(call, todo):
                    if self.cache is not None:
                        self.cache.put(keys[i], self.model_id, raw, latency)
                    raws[i] = (raw, latency, False)
                    self._log(query, records[i], n_in, n_out, latency, False)

        out = []
        for rec, item in zip(records, raws):
            raw, latency, cached = item  # type: ignore[misc]
            answered = raw.get("match") is not None
            out.append(OracleResult(rec.id, bool(raw.get("match")) if answered else False,
                                    cached=cached, latency_s=latency, refused=not answered,
                                    detail=raw))
        return out

    def _log(self, query, record, n_in, n_out, latency, cached) -> None:
        if self.ledger is not None:
            self.ledger.log(self.model_id, self.purpose, input_tokens=n_in, output_tokens=n_out,
                            latency_s=latency, cache_hit=cached, query_id=query.id, record_id=record.id)
