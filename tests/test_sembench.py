from pathlib import Path

import pandas as pd
import pytest

from semroute.data import sembench
from semroute.data.sembench import FILTERS, _fraction_score, load_task, load_tasks


@pytest.fixture
def raw(tmp_path):
    """Tiny synthetic stand-ins for the SemBench CSVs (no network)."""
    pd.DataFrame({
        "id": ["m1"] * 5,
        "reviewId": ["1", "2", "3", "4", "5"],
        "originalScore": ["4/5", "1/4", "B+", None, "3/5"],
        "reviewText": ["great", "awful", "fine&#44; I guess&#46;", "ok", "It&apos;s &quot;decent&quot;"],
        "scoreSentiment": ["POSITIVE", "NEGATIVE", "POSITIVE", "POSITIVE", "NEGATIVE"],
    }).to_csv(tmp_path / "Reviews.csv", index=False)
    pd.DataFrame({
        "symptoms": ["itchy rash", "sneezing", "fever chills", "pimples"],
        "patient_id": [10, 11, 12, 13],
        "symptom_id": [100, 101, 102, 103],
    }).to_csv(tmp_path / "text_symptoms_data.csv", index=False)
    pd.DataFrame({
        "patient_id": [10, 11, 12, 13, 99],
        "text_diagnosis": ["psoriasis", "allergy", "malaria", "acne", "none"],
    }).to_csv(tmp_path / "patient_data_with_labels.csv", index=False)
    sembench._scenario_frame.cache_clear()
    yield tmp_path
    sembench._scenario_frame.cache_clear()


def test_fraction_score():
    assert _fraction_score("3.5/4") == pytest.approx(0.875)
    assert _fraction_score("B+") is None
    assert _fraction_score(None) is None
    assert _fraction_score("3/0") is None


def test_movie_sentiment_labels(raw):
    t = load_task("movie_positive", raw)
    assert {r.id: r.label for r in t.records} == {
        "rev1": True, "rev2": False, "rev3": True, "rev4": True, "rev5": False}
    neg = load_task("movie_negative", raw)
    assert all(a.label != b.label for a, b in zip(t.records, neg.records))
    assert t.query.category == "subjective"


def test_movie_text_html_entities_unescaped(raw):
    text = {r.id: r.text for r in load_task("movie_positive", raw).records}
    assert text["rev3"] == "fine, I guess."
    assert text["rev5"] == 'It\'s "decent"'


def test_score_filters_drop_unparseable(raw):
    t = load_task("movie_enthusiastic", raw)
    assert {r.id: r.label for r in t.records} == {"rev1": True, "rev2": False, "rev5": False}
    harsh = load_task("movie_harsh", raw)
    assert {r.id: r.label for r in harsh.records} == {"rev1": False, "rev2": True, "rev5": False}


def test_medical_join_and_groups(raw):
    t = load_task("med_allergy", raw)
    assert len(t.records) == 4  # patient 99 has no symptom text
    assert {r.id for r in t.records if r.label} == {"sym101"}
    skin = load_task("med_skin", raw)
    assert {r.id for r in skin.records if r.label} == {"sym100", "sym103"}
    assert skin.query.meta["origin"] == "derived"


def test_max_records_is_seeded(raw):
    a = [r.id for r in load_task("med_skin", raw, max_records=2, seed=1).records]
    b = [r.id for r in load_task("med_skin", raw, max_records=2, seed=1).records]
    assert a == b and len(a) == 2


def test_registry_is_consistent():
    assert len(FILTERS) == 12
    for fid, spec in FILTERS.items():
        assert spec.id == fid and spec.condition.endswith(".")


REAL = Path("data/raw/sembench")


@pytest.mark.skipif(not (REAL / "Reviews.csv").exists(), reason="SemBench data not downloaded")
def test_real_data_matches_survey():
    sembench.verify(REAL)
    sembench._scenario_frame.cache_clear()
    tasks = {t.query.id: t for t in load_tasks(raw_dir=REAL)}
    assert len(tasks["movie_positive"].records) == 2000
    assert tasks["movie_positive"].selectivity == pytest.approx(0.7435)
    assert len(tasks["movie_enthusiastic"].records) == 1231
    assert len(tasks["med_allergy"].records) == 1200
    assert tasks["med_allergy"].selectivity == pytest.approx(50 / 1200)
    assert tasks["med_skin"].selectivity == pytest.approx(250 / 1200)
    assert tasks["med_digestive"].selectivity == pytest.approx(200 / 1200)
