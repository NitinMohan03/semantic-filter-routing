# Jev API notes

Probed 2026-12-02 with `python scripts/probe_jev.py` (8 examples, raw dumps in `data/probe/`,
about $0.0001). The mapping below is the `JevCfg` default in `semroute/config.py`
(decision D-13).

| Item | Finding |
|---|---|
| Provider | TypeSafe AI directly (`JEV_BASE_URL=https://api.typesafe.ai`); key from console.typesafe.ai in `.env` / notebook secrets. The same model is also served by OpenRouter (`typesafe/jev-1.14`), not used. |
| Endpoint | `POST /v1/systemone`, header `Authorization: Bearer <key>`. Without a key: HTTP 403 `authentication_error`. |
| Request body | `{"model": "jev-1.14.0", "state": "<prompt>", "questions": {<id>: {...}}}`. `state` holds the shared `render_prompt` text (same prompt as every other model); one call asks two questions about it. No temperature or seed parameter. |
| Model version | Requested `jev-1.14.0` (pinned in `jev.model_id`; the response's `model` echoes it). `jev-latest` resolved to `jev-1.14.0` on the probe; never use it in a run. |
| `noul` question | `{"type": "noul", "instructions": ...}` → `answers.<id>.noul` = P(yes), 2 decimals. No confidence field. → **`jev_prob`** (kind `p_match`). |
| `choice` question | `{"type": "choice", "instructions": ..., "criteria": {"yes": ..., "no": ...}}` → `answers.<id>.choice` ("yes"/"no"), `.probabilities` {yes, no}, `.confidence`. → **`jev_conf`** (kind `margin`). |
| Field holding the yes/no answer | `answers.match_choice.choice` (used by `jev_conf`; `jev_prob` answers `noul >= 0.5`). |
| Is confidence P(match) or P(chosen label)? | **Neither.** `confidence = 2·P(chosen) − 1`, a margin: P(yes) 0.52 → 0.04, 0.87 → 0.74, 0.99 → 0.98, 1.00 → 1.00. Converted back: P(match) = (1 + c)/2 if yes else (1 − c)/2, which equals the choice question's `probabilities.yes`. So within one question, confidence carries no information beyond the probability. |
| Probability vs confidence: how different? | The two scorers come from *different questions*: `noul` vs `choice`. On the probe they agree on every answer, but `choice` saturates (exactly 1.00/0.00 on all clear cases) while `noul` stays in 0.04–0.98. |
| Resolution | All values are rounded to 2 decimals, so many records tie. Clear "no" cases all got `noul` = 0.04. The pilot's scorer check (`oracle_report.py`: `frac_extreme`, `top_tie`, `n_unique`, AUC) measures how much this costs. |
| Determinism | Not guaranteed by the API (third-party reports: ±0.02 between calls). The response cache keeps the first answer, so reruns are exact. |
| Rate limits | No rate-limit headers returned; none hit with 8 sequential calls. `max_workers: 4`. |
| Price | $0.042 per 1M input tokens, output free (third-party listings, 2026-12-02; check the console). `usage.input_tokens` ≈ 385 per call with both questions → ~$0.000016 per record; full run (~16k records) ≈ $0.30. In configs as `pricing: {jev-1.14.0: {input_per_m: 0.042}}`. |
| Usage fields | `usage.input_tokens`, `usage.output_tokens` (51 reported, not billed). |
| Median latency | ~0.08 s per call (8 probe calls, 0.05–0.15 s). |

## Probe results

| Example (condition: record) | Expected | choice P(yes) | confidence | noul |
|---|---|---|---|---|
| battery problems: "Battery dies after two hours" | yes | 1.00 | 1.00 | 0.98 |
| battery problems: "Screen is gorgeous…" | no | 0.00 | 1.00 | 0.04 |
| battery problems: "gets warm when charging…" | unclear | 0.52 | 0.04 | 0.53 |
| sarcastic: "Oh great, another Monday" | yes | 0.99 | 0.98 | 0.93 |
| sarcastic: "meeting is at 3pm" | no | 0.00 | 1.00 | 0.04 |
| sarcastic: "Sure, I'd love to help" | unclear | 0.13 | 0.74 | 0.25 |
| RCT: "randomly assigned 400 patients" | yes | 0.98 | 0.96 | 0.90 |
| RCT: "history of vaccine development" | no | 0.00 | 1.00 | 0.04 |

## Notes for the report
- State the provider, the pinned version (`jev-1.14.0`) and that Jev is the one paid component
  (the team's $0 rule was relaxed for it, D-13).
- Report what the confidence field is (a margin) and that `jev_prob` and `jev_conf` come
  from two different question types.
- Report the 2-decimal rounding and its effect on ties (pilot scorer check).
- An unofficial open-weights model, `autotrust/JEV` on Hugging Face, imitates Jev. It is not
  Jev and is not used.

## Laptop pilot (2026-12-02, `configs/jev_local_pilot.yaml`)
The `kaggle_pilot` records (3 filters × 100) scored by Jev only, no GPU: 300 calls,
$0.0052, 0.17 s per call. Human labels stand in for the oracle, so the `GATE:` line of
`oracle_report.py` means nothing for this config; only the scorer check does.

| Filter | Positives | Scorer | AUC | Bal. acc. | At exactly 0/1 | Largest tie | Yes-bias | ECE | Share positive where P ≥ 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| movie_positive | 70 | jev_prob | 0.954 | 0.924 | 0% | 9% | −0.04 | 0.103 | 0.975 (n = 40) |
| movie_positive | 70 | jev_conf | 0.953 | 0.926 | 43% | 27% | −0.07 | 0.102 | 0.980 (n = 51) |
| med_skin | 18 | jev_prob | 0.903 | 0.831 | 0% | 26% | +0.11 | 0.136 | 0.722 (n = 18) |
| med_skin | 18 | jev_conf | 0.881 | 0.856 | 70% | 54% | +0.07 | 0.144 | 0.625 (n = 24) |
| med_allergy | 1 | jev_prob | — | — | 0% | 10% | +0.07 | 0.172 | none ≥ 0.9 |
| med_allergy | 1 | jev_conf | — | — | 43% | 43% | +0.07 | 0.102 | none ≥ 0.9 |

(`med_allergy` has 1 positive in 100, so its AUC and balanced accuracy are not meaningful.)

What it shows, with only 100 records per filter:
- **`jev_prob` (noul) ranks well and never hits exactly 0/1.** Ties are moderate (clear "no"
  records cluster at 0.04–0.06). Scorer check: OK.
- **`jev_conf` (choice) ties heavily:** 43–70% of records at exactly 0 or 1. Scorer check:
  WARN. Expect it to do worse under `sample` / `adaptive`, which need a ranking.
- **Overconfident "yes" on the vague grouped filter.** On `med_skin`, only 72% (prob) and
  63% (conf) of records scored ≥ 0.9 are positive, and both over-say yes (+0.11, +0.07).
  `fixed_apriori` at P* = 0.9 accepts at hi = 0.9, so it would likely miss the precision
  target there. On `movie_positive` the same region is 98% positive. Part of the
  `med_skin` gap may come from our disease → group label mapping (`docs/tasks.md`), not
  from Jev. **Confirmed (D-17):** with the condition naming the five skin diseases, the same
  100 records gave `jev_prob` AUC 0.956 (was 0.903), balanced accuracy 0.883 (was 0.831),
  1 false positive (was 14), and every record scored ≥ 0.9 was positive ($0.0018).
- Full run projection: 16k records × $0.0052 / 300 ≈ $0.28; ~45 min sequential at
  0.17 s per call (4 workers: ~12 min).
