"""SemBench text-filter tasks (see docs/tasks.md for the survey and rationale).

Data comes from the SemBench repo pinned at SEMBENCH_COMMIT. `download()` fetches
the three CSVs we need and verifies their sha256, so every team member scores
byte-identical inputs.
"""

from __future__ import annotations

import hashlib
import html
import re
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Literal

import pandas as pd

from semroute.data.types import Category, FilterTask, Query, Record

SEMBENCH_COMMIT = "c4b2bcff3a5907148f504cfb6faea4c6d3f90e8f"
_RAW = f"https://raw.githubusercontent.com/SemBench/SemBench/{SEMBENCH_COMMIT}/files"

FILES: dict[str, tuple[str, str]] = {
    # local name: (url, sha256)
    "Reviews.csv": (
        f"{_RAW}/movie/data/sf_2000/Reviews.csv",
        "df231cfb189c9e169aa6afe415e4fa24533b04499179bbd61416c4c6af28ca21",
    ),
    "text_symptoms_data.csv": (
        f"{_RAW}/medical/data/text_symptoms_data.csv",
        "4e5cb98c2e40d7da526241ccb14718ecb4486cb2e9142ac1a752b8fabe40a88a",
    ),
    "patient_data_with_labels.csv": (
        f"{_RAW}/medical/data/patient_data_with_labels.csv",
        "606b75fa55ad18aef6861de31b35e0e6e9207dc08abdc1aafaaae1ed287cf752",
    ),
}

DEFAULT_RAW_DIR = Path("data/raw/sembench")

Scenario = Literal["movie", "medical"]


@dataclass(frozen=True)
class FilterSpec:
    id: str
    scenario: Scenario
    condition: str
    category: Category
    origin: Literal["sembench", "derived"]
    label: Callable[[pd.Series], bool | None]  # row -> label; None drops the row
    tags: tuple[str, ...] = ()


# ---------- label helpers ----------

def _fraction_score(raw) -> float | None:
    """'3.5/4' -> 0.875. Letter grades / missing -> None."""
    if not isinstance(raw, str):
        return None
    m = re.fullmatch(r"\s*([\d.]+)\s*/\s*([\d.]+)\s*", raw)
    if not m:
        return None
    try:
        num, den = float(m[1]), float(m[2])
    except ValueError:
        return None
    return num / den if den > 0 else None


def _score_at_least(t: float):
    def f(row):
        s = _fraction_score(row["originalScore"])
        return None if s is None else s >= t
    return f


def _score_at_most(t: float):
    def f(row):
        s = _fraction_score(row["originalScore"])
        return None if s is None else s <= t
    return f


def _diagnosis_in(*names: str):
    wanted = set(names)
    return lambda row: row["text_diagnosis"] in wanted


SKIN = ("acne", "psoriasis", "impetigo", "fungal infection", "chicken pox")
RESPIRATORY = ("bronchial asthma", "common cold", "pneumonia")
FEVER_INFECTION = ("malaria", "dengue", "typhoid")
DIGESTIVE = ("gastroesophageal reflux disease", "peptic ulcer disease", "dimorphic hemorrhoids", "jaundice")

_MED = "The patient's symptoms indicate {}."

FILTERS: dict[str, FilterSpec] = {
    s.id: s
    for s in [
        FilterSpec("movie_positive", "movie", "The review expresses a positive opinion of the movie.",
                   "subjective", "sembench", lambda r: r["scoreSentiment"] == "POSITIVE"),
        FilterSpec("movie_negative", "movie", "The review expresses a negative opinion of the movie.",
                   "subjective", "derived", lambda r: r["scoreSentiment"] == "NEGATIVE"),
        FilterSpec("movie_enthusiastic", "movie",
                   "The reviewer rates the movie very highly (about 4 out of 5 stars or better).",
                   "subjective", "derived", _score_at_least(0.8), ("vague",)),
        FilterSpec("movie_harsh", "movie",
                   "The reviewer rates the movie poorly (about 2 out of 5 stars or worse).",
                   "subjective", "derived", _score_at_most(0.4), ("vague",)),
        FilterSpec("med_allergy", "medical", _MED.format("an allergy"),
                   "factual", "sembench", _diagnosis_in("allergy"), ("rare",)),
        FilterSpec("med_acne", "medical", _MED.format("acne"),
                   "factual", "sembench", _diagnosis_in("acne"), ("rare",)),
        FilterSpec("med_malaria", "medical", _MED.format("malaria"),
                   "factual", "derived", _diagnosis_in("malaria"), ("rare",)),
        FilterSpec("med_migraine", "medical", _MED.format("a migraine"),
                   "factual", "derived", _diagnosis_in("migraine"), ("rare",)),
        # Grouped filters name their diseases (D-17): the label is the diagnosis, so an
        # open wording ("a skin condition") made rashes from a drug reaction or dengue count
        # as wrong "yes" answers.
        FilterSpec("med_skin", "medical", _MED.format(
                       "one of these skin diseases: acne, psoriasis, impetigo, a fungal infection or chicken pox"),
                   "factual", "derived", _diagnosis_in(*SKIN)),
        FilterSpec("med_respiratory", "medical", _MED.format(
                       "one of these respiratory illnesses: bronchial asthma, the common cold or pneumonia"),
                   "factual", "derived", _diagnosis_in(*RESPIRATORY)),
        FilterSpec("med_fever_infection", "medical", _MED.format(
                       "one of these fever-causing infections: malaria, dengue or typhoid"),
                   "factual", "derived", _diagnosis_in(*FEVER_INFECTION)),
        FilterSpec("med_digestive", "medical", _MED.format(
                       "one of these digestive disorders: gastroesophageal reflux disease, "
                       "peptic ulcer disease, dimorphic hemorrhoids or jaundice"),
                   "factual", "derived", _diagnosis_in(*DIGESTIVE)),
    ]
}


# ---------- download ----------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_dir: str | Path = DEFAULT_RAW_DIR, force: bool = False) -> None:
    """Fetch the pinned SemBench CSVs and verify checksums."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in FILES.items():
        dest = raw_dir / name
        if dest.exists() and not force and _sha256(dest) == sha:
            continue
        urllib.request.urlretrieve(url, dest)
        got = _sha256(dest)
        if got != sha:
            dest.unlink()
            raise RuntimeError(f"checksum mismatch for {name}: expected {sha}, got {got}")


def verify(raw_dir: str | Path = DEFAULT_RAW_DIR) -> None:
    raw_dir = Path(raw_dir)
    for name, (_, sha) in FILES.items():
        p = raw_dir / name
        if not p.exists():
            raise FileNotFoundError(f"{p} missing; run scripts/download_sembench.py")
        if _sha256(p) != sha:
            raise RuntimeError(f"{p} does not match pinned checksum")


# ---------- loading ----------

@lru_cache(maxsize=4)
def _scenario_frame(scenario: Scenario, raw_dir: str) -> pd.DataFrame:
    """Return a frame with columns: record_id, text, plus label source columns."""
    d = Path(raw_dir)
    if scenario == "movie":
        df = pd.read_csv(d / "Reviews.csv", dtype={"reviewId": str})
        df = df.dropna(subset=["reviewText"])
        df["record_id"] = "rev" + df["reviewId"]
        # 266 of the 2,000 reviews keep HTML entities from the scrape ("&#44;" for a comma,
        # "&apos;"); one unescape pass clears all of them. Changes every movie prompt, so
        # cached movie answers from before this fix are not reused.
        df["text"] = df["reviewText"].map(html.unescape)
        return df
    if scenario == "medical":
        sym = pd.read_csv(d / "text_symptoms_data.csv")
        lab = pd.read_csv(d / "patient_data_with_labels.csv", usecols=["patient_id", "text_diagnosis"])
        df = sym.merge(lab, on="patient_id", how="inner", validate="one_to_one")
        df["record_id"] = "sym" + df["symptom_id"].astype(str)
        df["text"] = df["symptoms"]
        return df
    raise ValueError(f"unknown scenario {scenario!r}")


def load_task(filter_id: str, raw_dir: str | Path = DEFAULT_RAW_DIR,
              max_records: int | None = None, seed: int = 0) -> FilterTask:
    spec = FILTERS[filter_id]
    df = _scenario_frame(spec.scenario, str(Path(raw_dir)))
    labels = df.apply(spec.label, axis=1)
    keep = labels.notna()
    df, labels = df[keep], labels[keep]
    if max_records is not None and len(df) > max_records:
        idx = df.sample(n=max_records, random_state=seed).index
        df, labels = df.loc[idx], labels.loc[idx]
    records = [Record(id=rid, text=txt, label=bool(lab))
               for rid, txt, lab in zip(df["record_id"], df["text"], labels)]
    query = Query(id=spec.id, filter=spec.condition, category=spec.category,
                  meta={"scenario": spec.scenario, "origin": spec.origin, "tags": list(spec.tags)})
    return FilterTask(query=query, records=records)


def load_tasks(filter_ids: list[str] | None = None, raw_dir: str | Path = DEFAULT_RAW_DIR,
               max_records: int | None = None, seed: int = 0) -> list[FilterTask]:
    ids = filter_ids or list(FILTERS)
    return [load_task(i, raw_dir, max_records, seed) for i in ids]
