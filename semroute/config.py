"""Experiment configuration schema, loaded from YAML files in configs/."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from semroute.ledger import Pricing


class PricingCfg(BaseModel):
    input_per_m: float = 0.0
    output_per_m: float = 0.0
    per_call: float = 0.0

    def to_pricing(self) -> Pricing:
        return Pricing(self.input_per_m, self.output_per_m, self.per_call)


class SplitCfg(BaseModel):
    """Fractions of each filter's records for calib / thresh / eval (proposal 4.5)."""

    calib: float = 0.2
    thresh: float = 0.2
    eval: float = 0.6
    seed: int = 0

    @model_validator(mode="after")
    def _sums_to_one(self) -> "SplitCfg":
        total = self.calib + self.thresh + self.eval
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1, got {total}")
        return self


class Target(BaseModel):
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)


# Base scorers produce scores from a model; calibrated scorers are derived from a base
# scorer by `scripts/calibrate.py` and are named f"{base}_{method}" (e.g. cheap_raw_temp).
BaseScorerName = Literal["jev_prob", "jev_conf", "cheap_raw", "synthetic_cal", "synthetic_over"]
CalibMethod = Literal["temp", "platt", "iso"]
ScorerName = str  # base name or "<base>_<method>"
SelectorName = Literal["fixed_apriori", "fixed_global", "sample", "adaptive"]
BaselineName = Literal["oracle_all", "cheap_only", "random"]


class JevField(BaseModel):
    """Where one Jev score lives in the response and what it means (see scorers/jev.py)."""

    path: str
    kind: Literal["p_match", "p_chosen", "margin", "top_logprobs"] = "p_match"
    scale: Literal["unit", "percent"] = "unit"


# The single filter question goes in `state` as the shared prompt (render_prompt), so Jev
# sees the same text as every other model; the questions only ask Jev to answer it.
JEV_INSTRUCTIONS = "Does the text satisfy the condition it is asked about?"


def _jev_body() -> dict:
    return {
        "model": "jev-1.14.0",
        "state": "{prompt}",
        "questions": {
            "match_noul": {"type": "noul", "instructions": JEV_INSTRUCTIONS},
            "match_choice": {
                "type": "choice",
                "instructions": JEV_INSTRUCTIONS + " Answer yes or no.",
                "criteria": {"yes": "The text satisfies the condition.",
                             "no": "The text does not satisfy the condition."},
            },
        },
    }


class JevCfg(BaseModel):
    """Request/response mapping for Jev (TypeSafe AI). Probed 2026-12-02: docs/jev_api.md, D-13.

    One call per record asks two questions about the same prompt:
      jev_prob  <- `noul` (Jev's yes/no type): P(yes) directly          (kind p_match)
      jev_conf  <- `choice` over {yes, no}: confidence = 2*P(chosen) - 1 (kind margin)
    """

    model_id: str = "jev-1.14.0"
    base_url: str | None = None
    base_url_env: str = "JEV_BASE_URL"
    api_key_env: str = "JEV_API_KEY"
    path: str = "/v1/systemone"
    body: dict = Field(default_factory=_jev_body)
    answer_path: str | None = "answers.match_choice.choice"
    prob: JevField | None = JevField(path="answers.match_noul.noul", kind="p_match")
    conf: JevField | None = JevField(path="answers.match_choice.confidence", kind="margin")
    input_tokens_path: str | None = "usage.input_tokens"
    output_tokens_path: str | None = "usage.output_tokens"
    max_workers: int = 4
    timeout_s: float = 60.0

    @model_validator(mode="after")
    def _pin_body_model(self) -> "JevCfg":
        # model_id is the pinned version: keep the request's "model" in step with it, so the
        # cache key (which includes the body) changes whenever the version does
        if isinstance(self.body, dict) and "model" in self.body:
            self.body = {**self.body, "model": self.model_id}
        return self


class LocalLLMCfg(BaseModel):
    """Cheap open model run locally via HF transformers (needs `pip install -e .[local]`)."""

    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    revision: str = "main"
    device: str = "auto"          # "auto" | "cpu" | "cuda" | "mps"
    dtype: str = "auto"           # "auto" | "float32" | "float16" | "bfloat16"
    batch_size: int = 16
    max_length: int = 1024
    use_chat_template: bool = True
    # bitsandbytes quantization for models that do not fit the GPU in fp16 (e.g. a 14B
    # strong model on a free 16 GB T4). Part of the cache key when set.
    quantization: Literal["none", "4bit", "8bit"] = "none"
    device_map: str | None = None  # e.g. "auto" to spread a model over 2 GPUs; implied by quantization


def _strong_local_default() -> "LocalLLMCfg":
    return LocalLLMCfg(model="Qwen/Qwen2.5-14B-Instruct", quantization="4bit", batch_size=8)


class MockOracleCfg(BaseModel):
    """Stand-in strong LLM: returns the human label, flipped with probability `flip`."""

    flip: float = Field(default=0.0, ge=0, le=1)
    seed: int = 0


class AnthropicOracleCfg(BaseModel):
    """Claude as the strong LLM (semroute/oracle/anthropic.py), paid, D-18.

    Credentials come from the environment (ANTHROPIC_API_KEY in .env, or an
    `ant auth login` profile); nothing secret goes in the config file.
    """

    model: str = "claude-sonnet-5-5"
    # "disabled" works on Haiku 5.5; Sonnet 5.5 rejects it and uses "between_tools" to turn
    # thinking off. Both need effort "high" or below. "adaptive" lets the model think.
    thinking: Literal["adaptive", "disabled", "between_tools"] = "adaptive"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "low"
    max_tokens: int = 1024
    fallbacks: bool = True       # server-side refusal fallback ("default" routing); not on Haiku
    max_workers: int = 8         # concurrent requests
    max_retries: int = 5         # SDK retries on 408/409/429/5xx + connection errors
    timeout_s: float = 120.0

    @model_validator(mode="after")
    def _check(self) -> "AnthropicOracleCfg":
        if self.thinking != "adaptive" and self.effort in ("xhigh", "max"):
            raise ValueError(f"thinking={self.thinking!r} needs effort 'high' or below")
        if self.thinking == "between_tools" and not self.model.startswith("claude-sonnet-5-5"):
            raise ValueError("thinking='between_tools' is accepted only by claude-sonnet-5-5")
        if self.thinking == "disabled" and self.model.startswith("claude-sonnet-5-5"):
            raise ValueError("claude-sonnet-5-5 rejects thinking='disabled'; use 'between_tools'")
        if self.fallbacks and "haiku" in self.model:
            raise ValueError("Haiku has no server-side refusal fallback; set fallbacks: false")
        return self


class CalibrationCfg(BaseModel):
    bases: list[str] = Field(default_factory=lambda: ["cheap_raw"])
    methods: list[CalibMethod] = Field(default_factory=lambda: ["temp", "platt", "iso"])
    ece_bins: int = 15


class ExperimentCfg(BaseModel):
    name: str
    data_dir: Path = Path("data")
    cache_path: Path = Path("data/cache.sqlite")
    ledger_path: Path = Path("data/ledger.sqlite")
    results_dir: Path = Path("results")

    filters: list[str] = Field(default_factory=list, description="SemBench filter ids; empty = all")
    max_records_per_filter: int | None = None
    split: SplitCfg = SplitCfg()

    base_scorers: list[BaseScorerName] = Field(default_factory=lambda: ["jev_prob", "jev_conf", "cheap_raw"])
    calibration: CalibrationCfg = CalibrationCfg()
    scorers: list[ScorerName] = Field(
        default_factory=lambda: ["jev_prob", "jev_conf", "cheap_raw", "cheap_raw_temp"],
        description="scorers the router compares (base or calibrated names)")
    selectors: list[SelectorName] = Field(default_factory=lambda: ["fixed_apriori", "sample", "adaptive"])
    baselines: list[BaselineName] = Field(default_factory=lambda: ["oracle_all", "cheap_only", "random"])
    targets: list[Target] = Field(default_factory=lambda: [Target(precision=0.9, recall=0.9)])
    sample_sizes: list[int] = Field(default_factory=lambda: [100])
    delta: float = 0.05
    n_seeds: int = 10
    adaptive_batch: int = 50
    adaptive_min_gain: float = 0.01
    global_grid_step: float = 0.01
    cheap_cut: float = 0.5

    jev: JevCfg = JevCfg()
    local: LocalLLMCfg = LocalLLMCfg()
    # Strong LLM ("oracle"). `local` = open-weight model on a free GPU ($0);
    # `anthropic` = Claude (paid, D-18); `mock` = human labels (tests and dry runs).
    strong_provider: Literal["local", "anthropic", "mock"] = "mock"
    strong_local: LocalLLMCfg = Field(default_factory=_strong_local_default)
    anthropic: AnthropicOracleCfg = AnthropicOracleCfg()
    mock_oracle: MockOracleCfg = MockOracleCfg()
    # "human_labels" replaces the collected oracle answers with the human labels at routing
    # time: a perfect-oracle ablation on the same cached scores (no extra model calls).
    oracle_mode: Literal["model", "human_labels"] = "model"
    # Price per oracle call for the cost columns when the oracle itself cost $0 (local
    # model): a hosted-API reference price x the measured tokens per call. Reported as
    # "modeled" dollars; call counts are the primary cost metric.
    oracle_reference_price: PricingCfg | None = None
    # Same idea for the local cheap model (also $0), so total dollars compare fairly with a
    # paid cheap scorer such as Jev. None -> the local cheap model is charged $0 ("none").
    cheap_reference_price: PricingCfg | None = None
    pricing: dict[str, PricingCfg] = Field(default_factory=dict)

    def pricing_table(self) -> dict[str, Pricing]:
        return {k: v.to_pricing() for k, v in self.pricing.items()}

    def cheap_model_id(self, base: str) -> str:
        """Model id a base scorer logs under in the cache and ledger."""
        if base.startswith("jev_"):
            return self.jev.model_id
        if base.startswith("synthetic_"):
            return f"synthetic:{base}"
        return f"local:{self.local.model}@{self.local.revision}"

    def oracle_model_id(self) -> str:
        """Model id the oracle logs under in the cache and ledger."""
        if self.strong_provider == "local":
            return f"local:{self.strong_local.model}@{self.strong_local.revision}"
        if self.strong_provider == "anthropic":
            return self.anthropic.model
        return "mock"


def load_config(path: str | Path) -> ExperimentCfg:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return ExperimentCfg.model_validate(raw)
