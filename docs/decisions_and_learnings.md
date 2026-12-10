# Decisions and learnings

This is my running story of how we built this project: what we decided, why, what went wrong,
and what we learned from it. I keep it so I can explain the project from start to finish
without digging through commits. `docs/PLAN.md` §4 is the formal decision log (D-0, D-1, …).
This file explains those decisions in plain words, and I update it every time we add a
decision, get a new result, or hit a new problem.

---

## The project in one paragraph
A semantic filter asks an LLM a yes/no question about every record, for example "does this
review express a positive opinion?". Asking a strong LLM about every record is slow and
expensive. The usual trick is a **router**: a cheap model scores every record first, the
confident yeses and confident nos are decided right there, and only the unsure middle goes to
the strong LLM. The hard part is choosing the two cut-offs (`lo` and `hi`), because the cheap
model's scores usually don't mean what they say. A "0.9" might be right only 70% of the time.
Our question: **Jev**, a model that is built to give calibrated confidence scores, should make
those cut-offs easier to pick. Does it actually save more strong-LLM calls, and does it need
less tuning per query, compared with a normal cheap LLM, as is or calibrated by us?

The four research questions from our proposal:
- **Q1:** at a fixed precision/recall target, how many strong-LLM calls does Jev save?
- **Q2:** does a simple fixed threshold (no tuning) work for Jev?
- **Q3:** do thresholds learned on some filters carry over to new filters?
- **Q4:** when does it break (rare matches, vague filters)?

---

## Phase 1: Scoping the project (late November)

**We kept the scope exactly as the proposal said (D-1).** It was tempting to design our own
routing algorithm, but that would have mixed two questions together. We reuse two existing
ways to pick thresholds instead: a LOTUS-style one (label a sample, pick the cheapest
thresholds that hit the target) and a BARGAIN-style one (label adaptively, stop when a
statistical test says the target is met). The only thing we vary is **the cheap model and its
calibration**. That keeps the comparison fair: any difference comes from the scores, not
from a cleverer router.

**The cheap baseline is a small open model scored from its logits (D-0).** We use
`Qwen2.5-1.5B-Instruct` and read P(yes) straight from its next-token probabilities. A model
that just answers "yes" or "no" in text gives no score to calibrate; logits give a real number.

**Data: 12 filters from SemBench (D-2).** We surveyed every SemBench scenario
(`docs/tasks.md`). Only the movie reviews and the medical symptom texts had text filters
*with* human labels already in the repo. From those we built 12 filters:
- 4 movie filters (subjective: positive, negative, enthusiastic, harsh);
- 4 medical filters on single diseases (factual and rare, 4.2% positives each);
- 4 grouped medical filters (vaguer: skin, respiratory, fever/infection, digestive).

Some of these we derived ourselves (for example "enthusiastic" = original score ≥ 0.8), so
the report keeps SemBench's own queries and our derived ones apart. The e-commerce scenario
needed a separate download, so it was pushed to "only if time allows".

---

## Phase 2: Choosing the strong LLM with no budget (Nov 30 – Dec 1)

**First plan: a paid top-tier API model as the strong LLM (D-3).** That is what the
proposal said, and I wrote the code for it.

**Then we hit the budget (D-4).** The team decided we would not pay for LLM API calls. This
was the biggest pivot of the project. A strong LLM labelling ~16,000 (filter, record) pairs
with a top model would have cost real money we did not have.

**New strong LLM: `Qwen2.5-14B-Instruct` in 4-bit, running for free (D-5, D-6).** It fits on
the free T4 GPUs on Kaggle and Colab, which we run through `notebooks/kaggle_collect.ipynb`.
If it turns out too weak, the backup is `Mistral-Small-24B`, a different model family from
our cheap Qwen, so the two models don't share the same blind spots.

This is a **known deviation from the proposal**, and the final report has to say it openly.
To measure how much it matters, we added:

**A perfect-oracle ablation (D-7).** We rerun every experiment with the human labels standing
in for the strong LLM. If our conclusions hold under both, the weaker oracle is not what
drives them.

**Cost is counted in strong-LLM calls, not dollars (D-8).** Our real spend on the strong LLM is
$0, so a dollar number would be made up. Call counts are honest, and they are exactly what Q1
asks about. We still print "modeled" dollars (a hosted price for the same model × the tokens
we measured), clearly labelled as modeled.

---

## Phase 3: Building the pipeline (Nov 30 – Dec 2)

The main design idea is **"score once, route offline"**. Every model sees every record exactly
once, all answers go into a SQLite cache, and every experiment after that just replays the
cache. Running models is the slow, costly part; the routing experiments (thousands of
combinations of filter × scorer × selector × target × seed) then run on a laptop in about a
minute.

Rules we set while building it, and why:
- **Same prompt for every model.** One function (`render_prompt`) builds the text, so the
  cheap model, the strong LLM and Jev all see exactly the same thing. Otherwise a difference
  could come from the prompt instead of the model.
- **Strict splits.** Each filter is split 20/20/60 into calib / thresh / eval. Calibrators only
  see calib, thresholds are only picked on thresh, and results are only measured on eval. If
  the same records were used for tuning and testing, every method would look better than it is.
- **Paired comparisons.** Every scorer gets the *same* random labelled sample for a given
  (filter, budget, seed). Then a difference between Jev and Qwen can't be luck of the draw.
- **Everything is reproducible.** `scripts/reproduce.py` rebuilds every table from the cache,
  with an offline guard: if anything would need a new model call, it stops instead of calling.
  `--verify` deletes the results, reruns everything and checks every file comes out identical.

**A finding that came out of building it:** the LOTUS-style and BARGAIN-style selectors only
care about the *order* of the scores, not their values. Temperature scaling, Platt scaling and
isotonic regression never change the order. So calibrating the cheap model cannot change those
two selectors' results at all. Calibration only matters for **fixed** thresholds, which is
exactly what Q2 tests. This made the study sharper: Q1 is really about ranking quality, Q2 is
about calibration.

**Synthetic results, to check the pipeline:** on fake scorers with known calibration (200
seeds, target precision = recall = 0.9):

| Selector | Missed the target | Share sent to the strong LLM |
|---|---|---|
| BARGAIN-style (adaptive) | 2.5% | 52% |
| LOTUS-style (sample) | 75% | 22% |

The adaptive method is safe but expensive; the sample method is cheap but misses the target
most of the time. That trade-off is what the literature predicts, so the pipeline behaves.

**Definitions for Q3 and Q4 (D-10).** For transfer, the test filter is always left out of the
filters the thresholds are learned from, so nothing leaks. "Vague" filters are tagged in one
place in the code, so every table uses the same definition.

---

## Phase 4: Making the pilot honest (Dec 2)

Before spending hours of free GPU time on the full run, we run a small pilot to check the
14B model is actually better than the cheap one.

**My first pilot check was broken (D-11).** It compared plain accuracy on one rare medical
filter with 50 records, which had about 2 positive records. A model that always says "no" is
95.8% accurate on a 4.2% filter, so the check could never fail a useless oracle. F1 has the
same problem the other way: "always yes" gets F1 0.85 on the positive-review filter.

The fix: the gate now uses **balanced accuracy** (the average of accuracy on positives and on
negatives), only counts filters with at least 10 positives and 10 negatives, and prints
PASS / FAIL / INCONCLUSIVE. The pilot grew to 3 filters × 100 records so it has enough positives
to say anything.

**Pin model versions before the first run, not after (D-12).** Models on Hugging Face can be
updated under the same name. We pinned each model to an exact commit hash, so the pilot, the
full run and any rerun use the same weights. The version is part of the cache key, so
changing it would re-score everything.

---

## Phase 5: Getting Jev in (Dec 2)

**Jev is the one thing we pay for (D-13, D-15).** Without Jev there is no project: it is the
thing we are testing. It turned out to be cheap: about $0.042 per million input tokens, so the
full run costs about **$0.30**. The team approved that spend, and everything else stays at $0.

**I probed the API before wiring it in.** Eight test calls (about $0.0001) taught us things we
would have got wrong otherwise:
- one call can ask two questions about the same record, which gives two scorers:
  `jev_prob` (a direct yes-probability) and `jev_conf` (the confidence of a yes/no choice);
- the "confidence" is **not** a probability. It is a margin, 2 × P(chosen answer) − 1. A
  confidence of 0.04 means "basically a coin flip", not "4% likely". We convert it back to
  P(yes);
- all values are rounded to 2 decimals, and the yes/no question often returns exactly 0 or 1,
  so many records tie.

Full notes are in `docs/jev_api.md`.

**Counting the whole cost (D-14).** Our first cost table priced the strong LLM but treated the
cheap scorers as free, which made Jev look like it cost nothing. Now the cost of a query
includes the cheap scorer on every record plus the labels, and there is a runtime column too.

**Laptop pilot with Jev only** (300 records, $0.0052, no GPU needed):

| Filter | `jev_prob` AUC | `jev_conf` AUC |
|---|---|---|
| movie_positive | 0.954 | 0.953 |
| med_skin | 0.903 | 0.881 |

What it showed:
- `jev_prob` ranks records well and never hits exactly 0 or 1.
- `jev_conf` puts 43–70% of records at exactly 0 or 1. Those ties hurt any method that needs a
  ranking, so we expect it to do worse in Q1.
- On the vague `med_skin` filter, Jev is overconfident: only 63–72% of the records it scores
  ≥ 0.9 are actually positive. A fixed threshold of 0.9 would likely miss a 0.9 precision
  target there. That is an early hint for Q2 and Q4. Part of it may come from our own
  disease → group mapping rather than from Jev, which we still need to check.

---

## Phase 6: Freezing the scope (Dec 3)

**Scope freeze (D-16).** The code now covers all four research questions. What's left is
running it on real data, not adding features. So:
- no new routing method, no new infrastructure (no Spark or databases; the data fits on one
  machine), no new paid component;
- a second cheap open model and extra datasets are stretch goals, only after M5;
- if free GPU time runs short, we cut seeds or targets, never filters or scorers.

We also deleted code we would never use: the paid strong-LLM integration from Phase 2 and a
duplicate pilot config.

---

## Phase 7: The first real pilot, and a bug in our own labels (Dec 4–5)

**The Kaggle pilot ran** (3 filters × 100 records, about 7 minutes of collection, $0.005 for
Jev). The strong-LLM gate said **FAIL**, and the reason surprised me: the free 14B model is
*worse than Jev*, the cheap model it is supposed to back up.

| Filter | 14B strong LLM | Jev (`jev_prob`) | cheap Qwen 1.5B |
|---|---|---|---|
| movie_positive (balanced accuracy) | 0.869 | 0.924 | 0.795 |
| med_skin (balanced accuracy) | 0.825 | 0.831 | 0.783 |

A router only helps if the strong model is better than the cheap one, so this matters. On the
good side, Jev was the best-calibrated scorer (ECE 0.075 vs 0.177 for the raw cheap model and
0.097 after we calibrated it), which is exactly what our project is about.

**Then I looked at *why* everyone struggled on `med_skin`.** The filter asked whether "the
patient's symptoms indicate a skin condition", but a record only counted as a match if the
diagnosis was one of five diseases. So a patient with "rashes on my back and chest" from a drug
reaction counted as a *no*, and a chicken pox patient who only mentions a fever counted as a
*yes*. Of Jev's 17 mistakes on that filter, 14 were records that really do describe skin
symptoms. The models weren't wrong; our question and our labels disagreed.

**Fix (D-17):** each grouped medical filter now names its diseases ("one of these skin
diseases: acne, psoriasis, impetigo, a fungal infection or chicken pox"). I re-ran Jev on the
same 100 records ($0.0018): false positives fell from 14 to 1 and AUC rose from 0.903 to
0.956. The trade-off is that these filters are no longer "vague", so our vague-filter
comparison (Q4) now rests on the two movie filters.

**Then I tried bigger free models.** With the fixed labels I re-ran the pilot with the 14B and
with Mistral-Small-24B (Qwen2.5-32B never finished loading on the free GPU). Neither helped:

| Model (balanced accuracy) | movie_positive | med_skin | med_allergy |
|---|---|---|---|
| Qwen2.5-14B (strong) | 0.869 | 0.806 | 0.965 |
| Mistral-Small-24B (strong) | 0.860 | 0.778 | 0.864 |
| Jev (`jev_prob`) | 0.924 | 0.849 | 0.965 |
| Qwen2.5-1.5B (cheap) | 0.795 | 0.722 | 0.889 |

A bigger free model was not automatically a better judge; Jev still won.

---

## Phase 8: Paying a little for a real strong model (Dec 5)

**Decision (D-18):** pilot Claude as the strong LLM. This is the first paid piece besides Jev,
so it overrides part of our scope freeze, and I logged that openly. The plan is cheap on
purpose: the same 300 pilot records go to Claude Haiku 5.5 (about $0.02) and Claude Sonnet 5.5
(about $0.30), and each must beat Jev under the same gate rule. If one passes, the full run
uses the cheapest one that passes (about $1 with Haiku). If neither passes, our backup is to
use the human labels as a perfect strong model, which we already have as an ablation.

How I set it up so the numbers stay trustworthy:
- **Same prompt as every other model**, and the answer comes back as a fixed JSON shape
  (`{"match": true/false}`), so there is no guessing from free text.
- **Thinking turned off** to keep each answer to a few tokens. The two models switch it off
  differently, and the config refuses settings a model would reject.
- **Refusals and cut-off answers are flagged, never guessed**, same as for the local model.
- **Everything is cached and every call's tokens go to the ledger**, so the strong-model cost
  in our tables is the real measured cost, and rerunning costs nothing.

**Result: both Claude models failed too.** (First run stopped with "credit balance too low";
the key worked, the account just had $0. After adding credits it ran in under a minute.)

| Model (balanced accuracy) | movie_positive | med_skin | med_allergy | Cost for 300 calls |
|---|---|---|---|---|
| Claude Haiku 5.5 | 0.898 | 0.861 | 0.955 | $0.012 |
| Claude Sonnet 5.5 | 0.905 | 0.827 | 0.975 | $0.232 |
| Jev (`jev_prob`) | 0.924 | 0.883 | 0.965 | (cheap scorer) |

No refusals, about 352 input and 7 output tokens per call. Even Sonnet is not better than Jev
here. **So I checked the labels again**, like after Phase 7: on `movie_positive`, 6 of Sonnet's
12 "mistakes" are reviews where Haiku, Sonnet *and* Jev all agree with each other and disagree
with the human label (3 such records on `med_skin`, 3 on `med_allergy`). That looks like a
ceiling from the labels themselves: if about 6% of labels are debatable, no model can score far
above ~0.93 against them, so a gate that needs the strong model to beat Jev's 0.924 by 0.05 can
never pass. The open question for the team is what we use as the strong model now.

**Why does Jev "win"? Three things, none of them "Jev is a smarter model":**
1. **It's mostly noise.** A paired test on the same 100 records (McNemar) gives p = 0.12 to
   1.00 for every Claude-vs-Jev comparison. On `movie_positive` Jev is right on 6 records
   where Claude is wrong, and Claude on 1–2 the other way. That is a tie at this sample size.
2. **The movie label isn't about the text we show.** The label is the critic's whole verdict
   (Rotten Tomatoes fresh/rotten), but the record is a one-sentence pull quote. Quotes like
   "an enormous step forward, but there are some growing pains" or "just fine" are labelled
   fresh. Claude reads them strictly and says "not positive"; Jev gives them 0.5–0.8 and the 0.5
   cut-off says yes, which is right 70% of the time because 70% of reviews are fresh.
3. **Even where Jev is unsure, its score is still informative.** On records with
   `jev_prob` between 0.2 and 0.8 (the ones a router would send to the strong model), Jev's own
   0.5 cut-off is right 81% of the time on `movie_positive`, Haiku 71%, Sonnet 68%. That is the
   number that really matters for routing, and it says sending those records to Claude would
   make the movie results *worse* against these labels.

Also spotted: the movie text still had HTML entities (`&#44;` for a comma, `&apos;`), in 266
of the 2,000 reviews. Every model saw the same text, so the comparison was fair, but it read
badly. **Fixed (D-19):** the loader now unescapes the text; one pass clears every entity, and
the medical texts had none. It changes 21 of the 100 pilot movie prompts, so I re-scored them
(about $0.02). The numbers in this phase are the re-scored ones: Haiku and Sonnet swapped
places on `movie_positive` (0.898 and 0.905), nothing else moved, and the conclusion holds.

**Decision (D-20): the human labels are the main strong model, and Claude Haiku 5.5 is the
realistic one.** Since no model beats Jev against these labels, I can't honestly call any of
them "the strong LLM that fixes Jev's mistakes". Using the labels as a perfect strong model asks
the clean question our project is about: how many expensive calls does Jev's calibration save
when the expensive answer is right? Haiku then shows what happens with a real, imperfect paid
model. I picked Haiku over Sonnet because they scored the same in the pilot and Haiku costs
about 1/20 as much: roughly $0.65 for the full run, plus $0.30 for Jev.

---

## Phase 9: The full run, and a second dataset (Dec 6–7)

**The full run worked.** I ran the Kaggle notebook with Save & Run All: 16,062 (filter, record)
pairs for each model, Claude refused none, and the whole thing cost **$0.90** ($0.62 Haiku,
$0.28 Jev). The cheap Qwen model was free on the T4.

Main result (human labels as the strong model, D-20; target precision = recall = 0.9; 12
filters, 10 seeds). The fair question is how many expensive calls each cheap model needs to
*meet* the target, not how many it skips:

| Cheap model | Cheapest setup that meets the target on every filter | Strong-LLM calls needed |
|---|---|---|
| Jev (`jev_prob`) | fixed thresholds (hi = 0.9, lo = 0.1), no labels | 43% |
| Qwen 1.5B | thresholds from the other filters | 100% (no savings) |
| Qwen 1.5B, calibrated by us | none on all 12 (best 11/12) | over 100% (calibration labels cost calls too) |

So the project's claim holds: with Jev in front, the router needs about 57% fewer strong-LLM
calls at the same quality, with no tuning. At first I put "calls skipped" in a table on its own
and Qwen's fixed thresholds looked better (82% skipped), but they missed the target on every
filter. Skipping calls only counts if the target is still met.

With Claude Haiku as the strong model, nothing meets 0.9, not even sending every record to
Haiku: Haiku alone has F1 0.69 and Jev alone 0.71. A cheap Claude model is not a strong enough
oracle for these labels, which backs D-20.

**Reproducibility (T6.2).** I unzipped the Kaggle outputs into a scratch folder first, because
my local cache and ledger already held the pilots and unzipping straight into the repo would
have overwritten them. I merged the rows instead. Then `reproduce.py --verify` rebuilt every
table on my laptop: every routing decision matches Kaggle. Only the dollar columns moved, by
0.006%, because the local ledger also has the 300 pilot Haiku calls in its average price.

**Decision (D-21): add GoEmotions as a second dataset.** All four subjective SemBench filters
are movie reviews, so our Q3 "factual vs subjective" result was really "medical vs movie". I
added four filters from GoEmotions (Reddit comments with emotion labels from human raters):
gratitude, admiration, anger and disappointment, on 2,000 comments. Anger (3.5%) and
disappointment (2.8%) are rare, and disappointment is vague, so they also help Q4. I chose it
over SemBench's ecomm data because ecomm is factual (it wouldn't fix the confound) and its
labels are basically written in the product name.

Laptop pilot (4 filters × 300 comments, $0.06), balanced accuracy against the rater labels:

| Filter | Jev | Claude Haiku |
|---|---|---|
| gratitude | 0.863 | 0.855 |
| admiration | 0.830 | 0.730 |
| anger (7 positives) | 0.756 | 0.719 |
| disappointment (7 positives) | 0.768 | 0.548 |

Same story as SemBench: Haiku is no better than Jev. Jev says "yes" too often on anger and
disappointment (yes-bias about +0.18), so those should show up as failure cases in Q4.

**Decision (D-22): a report for the main results, led by "calls needed".** Our main results use
the human labels as the oracle (D-20), but the report scripts only built tables for the Haiku
run, so the main numbers only showed up inside the ablation table. Both report scripts now take
`--oracle-mode human_labels`, and `reproduce.py` builds both reports. I also added
`calls_at_target.csv`: for each scorer and target, the cheapest setup that still meets the
target on at least 90% of runs. That is the fair way to read Q1, because "calls skipped" on
its own rewards setups that miss the target. With human labels at P = R = 0.9:

| Scorer | Cheapest setup that meets it | Calls vs oracle-all |
|---|---|---|
| `jev_prob` | `fixed_apriori` (no labels) | 0.43 |
| `jev_conf` | `fixed_global` | 0.47 |
| `cheap_raw` (Qwen) | `fixed_global` (routes everything) | 1.00 |
| `cheap_raw_temp` | `oracle_all` | 1.00 |

With Haiku as the oracle no setup meets any target, not even oracle-all, so that table is all
`none`. One caveat for the write-up: the best setup is picked on the same results it reports.

## Phase 10: The GoEmotions run (Dec 8)

I ran `configs/kaggle_emotions.yaml` on Kaggle: 4 emotion filters on 2,000 Reddit comments,
8,000 pairs per model. It cost $0.42 (Haiku $0.28, Jev $0.13), with no Claude refusals.

**Decision (D-23): when merging the Kaggle cache, the Kaggle answers win.** The Kaggle run
asked Jev and Haiku again about the 300 comments per filter that my laptop pilot had already
scored. I expected identical answers, but Jev is not deterministic: 782 of 1,200 repeat
answers were different. The differences are small (mean 0.011, largest 0.11), and Haiku
changed 14 of 1,200 yes/no answers. I kept the Kaggle answers, so the combined tables use
exactly the scores from the Kaggle run, and saved the old laptop answers in a separate file.

Then `reproduce.py configs/full16.yaml` built every table for all 16 filters on my laptop,
with no model calls. With human labels at P = R = 0.9:

| Scorer | 12 SemBench filters | All 16 filters |
|---|---|---|
| `jev_prob` | 0.42 (`fixed_apriori`, no labels) | 0.49 (`fixed_global`, met on 15/16) |
| `jev_conf` | 0.47 (`fixed_global`) | 0.52 (`fixed_global`) |
| `cheap_raw` (Qwen) | 1.00 | 1.00 |
| `cheap_raw_temp` | 1.00 | 1.00 |

(Calls needed vs sending everything to the strong model, cheapest setup that meets the target
on at least 90% of runs.)

What changed with the new dataset:

- **The no-tuning result does not carry over to GoEmotions.** Jev's fixed thresholds
  (`fixed_apriori`) met the target on all 12 SemBench filters, but only on 1 of 4 emotion
  filters (gratitude). On admiration, anger and disappointment recall stays high (0.97–1.00)
  but precision drops to 0.80–0.90: Jev says "yes" too often, which the pilot already hinted
  at. Its calibration error against the labels is much higher here (ECE 0.20 on anger).
- **Thresholds borrowed from other filters still mostly work.** `fixed_global` meets the
  target on 3 of 4 emotion filters and 15 of 16 overall; only anger misses (precision 0.88).
- **Subjective filters are harder and cost more.** With thresholds from all other filters,
  `jev_prob` needs 36% of the calls on the 8 factual filters and 63% on the 8 subjective
  ones (4 movie, 4 emotion). Now that the subjective group spans two datasets, this is no
  longer just "medical vs movie".
- **Jev still beats the other cheap model.** Qwen needs every call on every target.
- **With Haiku as the strong model, still nothing meets any target**, same as before.

**Decision (D-24): the report leads with all 16 filters.** The 12-filter number looks better
(42%, no labels needed), but we added GoEmotions precisely to check whether the result holds
outside SemBench. Leading with the 12 filters after seeing the 16 would hide the part that
broke. So the headline is "Jev needs about half the strong-LLM calls (49%) on 16 filters;
Qwen needs all of them". The SemBench-only result (fixed thresholds with no labels are
enough) is a breakdown, and the GoEmotions miss is a Q4 failure case.

---

## Mistakes I made and what I learned
- **Check that the question matches the label.** Our "skin condition" filter was labelled by
  diagnosis, so correct answers looked like errors. When every model fails the same records,
  suspect the labels before the models.
- **The "strong" model isn't automatically stronger.** A free 14B model lost to the cheap,
  calibrated one. Measure it before building on it; that's what the pilot is for.
- **A gate can be impossible to pass.** When the labels themselves are debatable on a few
  percent of records, "beat a 0.92 model by 0.05" asks for more than the labels allow. Check the
  ceiling (records where every model agrees against the label) before blaming the models.

- **Plain accuracy lies on rare classes.** Always look at balanced accuracy and at how many
  positives you actually have before trusting a number.
- **Probabilities can tie when they shouldn't.** A float64 probability rounds to exactly 0 or
  1 once the log-odds pass about ±37, so very confident records all look the same. We route on
  log-odds instead of probabilities.
- **Random seeds can break a comparison.** At first the random sample depended on the scorer's
  name, so each scorer got different labelled records and the comparison was no longer paired.
  Now the seed depends only on (selector, filter, budget, seed).
- **`.gitignore` patterns need anchors.** `data/` (meant for the downloaded data) also silently
  ignored our code folder `semroute/data/`. `/data/` fixed it.
- **Small calibration sets are noisy.** With ~30 positives, a test checking that temperature
  scaling recovers the true temperature failed by chance. I checked the estimate over 20 seeds
  (it's unbiased) and widened the test bounds instead of chasing a fake bug.
- **Scripts need tests too.** A syntax error in one script reached `main` because the tests
  never imported the scripts. Now one test compiles every script.
- **Secrets go in `.env`, never `.env.example`.** I once pasted the real Jev key into the
  tracked example file. I caught it before committing, and now I check that file's diff
  every time.
- **Read an API before trusting its field names.** "confidence" sounded like a probability and
  wasn't. A $0.0001 probe saved us from a wrong scorer.
- **Count every cost, not just the expensive one.** Leaving out the cheap scorer's cost made the
  comparison unfair to the baseline.
- **A number without its condition can mislead.** I first showed "calls skipped" on its own,
  and the cheap baseline looked better than Jev. It only skipped calls by giving wrong answers.
  Compare cost at a quality target, never cost alone.
- **Don't unzip results over local data.** The Kaggle `outputs.zip` would have replaced the
  local cache and ledger, losing the pilot answers. Unzip somewhere else first, then merge.
- **Don't assume an API gives the same answer twice.** I merged two caches expecting
  duplicates to match. Jev returned slightly different scores for the same prompt. Now I
  compare overlapping keys before merging and decide which run wins.
- **Practical GPU notes:** the 14B model downloads ~30 GB of weights before 4-bit
  quantization, and a free T4 has no bfloat16, so it runs in float16.

---

## Where we are now (Dec 9)

- The full SemBench run is done ($0.90) and reproduces on a laptop. Main result: Jev with
  fixed thresholds needs about 43% of the strong-LLM calls to meet P = R = 0.9 on all 12
  filters; the other cheap model needs all of them.
- Strong model (D-20): human labels for the main results, Claude Haiku 5.5 as the realistic
  comparison. Haiku turned out no better than Jev alone.
- GoEmotions added (D-21): loader, configs and tests are done and the laptop pilot ran ($0.06).
- The label-oracle report and the "calls needed" table are done (D-22).
- The GoEmotions Kaggle run is done ($0.42) and the 16-filter tables are built (D-23). Jev
  still needs about half the strong-LLM calls (49%), but its no-label fixed thresholds only
  work on 1 of the 4 emotion filters.
- The report leads with the 16 filters (D-24).
- The final report is written (`report/`, ACM format, 8 pages). `report/make_figures.py`
  rebuilds its figures from `results/`, and `tectonic main.tex` builds the PDF.
- The presentation is done (`presentation/`, 11 slides with speaker notes, about 6 minutes).
- **Next:** submit the report and give the talk.

---

## How to keep this file up to date
Add to this file whenever:
- a new decision goes into `docs/PLAN.md` §4: add it to the right phase in plain words, with
  its D-number and *why*;
- a run produces results: add the key numbers and what they mean;
- something goes wrong: add it to "Mistakes I made and what I learned";
- the status changes: update "Where we are now".

Write it the way you would explain it to a classmate.
