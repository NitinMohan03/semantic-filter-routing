"""Cheap open LLM scored from next-token logits (proposal 4.2: "A cheap LLM, as is").

score = P(yes) / (P(yes) + P(no)), where P(yes) sums the probability of every
yes-like first token ("yes", " Yes", "YES", ...) and likewise for no. The raw
log-odds  logsumexp(yes logits) - logsumexp(no logits)  is stored as the logit,
which is what temperature scaling rescales.

torch / transformers are imported lazily so the rest of the package (and the
tests) work without them. Install with `pip install -e .[local]`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from semroute.config import LocalLLMCfg
from semroute.scorers.base import Scorer, Usage, sigmoid

YES_VARIANTS = ["yes", "Yes", "YES", " yes", " Yes", " YES"]
NO_VARIANTS = ["no", "No", "NO", " no", " No", " NO"]


def first_token_ids(tokenizer, variants: list[str]) -> list[int]:
    """Distinct first-token ids of each variant (no special tokens)."""
    ids = []
    for v in variants:
        toks = tokenizer.encode(v, add_special_tokens=False)
        if toks and toks[0] not in ids:
            ids.append(toks[0])
    return ids


def yes_no_log_odds(logits: np.ndarray, yes_ids: list[int], no_ids: list[int]) -> np.ndarray:
    """logits: (batch, vocab) next-token logits -> (batch,) log-odds of yes vs no."""
    logits = np.asarray(logits, dtype=np.float64)
    if set(yes_ids) & set(no_ids):
        raise ValueError("yes and no token ids overlap")
    ly = np.logaddexp.reduce(logits[:, yes_ids], axis=1)
    ln = np.logaddexp.reduce(logits[:, no_ids], axis=1)
    return ly - ln


class LocalLLMScorer(Scorer):
    name = "cheap_raw"

    def __init__(self, cfg: LocalLLMCfg, **kw):
        params = {"method": "yes_no_logits", "chat": cfg.use_chat_template, "max_length": cfg.max_length}
        if cfg.quantization != "none":  # quantized logits differ, so keep them apart in the cache
            params["quant"] = cfg.quantization
        super().__init__(model_id=f"local:{cfg.model}@{cfg.revision}", params=params, **kw)
        self.cfg = cfg
        self._model = None
        self._tok = None
        self._yes: list[int] = []
        self._no: list[int] = []

    # ---- lazy model loading ----
    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("local scorer needs torch + transformers: pip install -e .[local]") from e

        tok = AutoTokenizer.from_pretrained(self.cfg.model, revision=self.cfg.revision)
        tok.padding_side = "left"  # so position -1 is the next-token slot for every row
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dtype = "auto" if self.cfg.dtype == "auto" else getattr(torch, self.cfg.dtype)
        quant = self.cfg.quantization
        if quant != "none" or self.cfg.device_map:
            kw: dict[str, Any] = {"device_map": self.cfg.device_map or "auto"}
            if quant != "none":
                from transformers import BitsAndBytesConfig

                # float16 compute: free-tier T4 GPUs have no bfloat16
                compute = torch.float16 if dtype == "auto" else dtype
                kw["quantization_config"] = (
                    BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=compute)
                    if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
                kw["torch_dtype"] = compute
            else:
                kw["torch_dtype"] = dtype
            model = AutoModelForCausalLM.from_pretrained(self.cfg.model, revision=self.cfg.revision, **kw)
            model.eval()
            device = model.device  # inputs go to the device holding the embeddings
        else:
            device = self.cfg.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else (
                    "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
            model = AutoModelForCausalLM.from_pretrained(self.cfg.model, revision=self.cfg.revision, torch_dtype=dtype)
            model.to(device).eval()
        self._torch, self._device = torch, device
        self._model, self._tok = model, tok
        self._yes = first_token_ids(tok, YES_VARIANTS)
        self._no = first_token_ids(tok, NO_VARIANTS)

    def _format(self, prompt: str) -> str:
        if self.cfg.use_chat_template and getattr(self._tok, "chat_template", None):
            return self._tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        return prompt + "\nAnswer:"

    # ---- calls ----
    def _call(self, prompt: str) -> tuple[dict[str, Any], Usage]:
        raw, usage, _ = self._call_many([prompt])[0]
        return raw, usage

    def _call_many(self, prompts: list[str]):
        import time

        self._load()
        torch = self._torch
        out = []
        bs = self.cfg.batch_size
        for start in range(0, len(prompts), bs):
            chunk = [self._format(p) for p in prompts[start:start + bs]]
            enc = self._tok(chunk, return_tensors="pt", padding=True, truncation=True,
                            max_length=self.cfg.max_length).to(self._device)
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = self._model(**enc).logits[:, -1, :].float().cpu().numpy()
            per = (time.perf_counter() - t0) / len(chunk)
            lo = yes_no_log_odds(logits, self._yes, self._no)
            n_tok = enc["attention_mask"].sum(dim=1).tolist()
            for z, n in zip(lo, n_tok):
                out.append(({"log_odds": float(z)}, Usage(input_tokens=int(n)), per))
        return out

    def _extract(self, raw: dict[str, Any]) -> tuple[float, float | None, bool | None]:
        z = float(raw["log_odds"])
        return float(sigmoid(z)), z, z >= 0
