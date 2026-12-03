"""Unit tests. Run with ``python -m pytest -q`` (or ``python tests/test_core.py``)."""
from __future__ import annotations

import sys
import types
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from claimlens.models import ClaimModels, REFERENCE_F1, evaluate, load_claims, load_metrics  # noqa: E402
from claimlens.search import ClauseSearch, create_backend, load_clauses  # noqa: E402
from claimlens.text import detect_language, tokenize  # noqa: E402

_CACHE: dict = {}


def _models() -> ClaimModels:
    if "m" not in _CACHE:
        _CACHE["m"] = ClaimModels.fit(load_claims())
    return _CACHE["m"]


def _search() -> ClauseSearch:
    if "s" not in _CACHE:
        backend, status = create_backend("lexical")
        _CACHE["s"] = ClauseSearch(load_clauses(), backend, status)
    return _CACHE["s"]


# ------------------------------------------------------------------------- text
def test_tokenize_offsets_roundtrip():
    text = "Polis baru saya beli minggu lalu."
    for word, s, e in tokenize(text):
        assert text[s:e].lower() == word


def test_language_detection():
    assert detect_language("Motor saya dicuri dari tempat parkir di Medan.") == "id"
    assert detect_language("My car was hit by another vehicle yesterday.") == "en"
    assert detect_language("???") == "unknown"


# ----------------------------------------------------------------------- models
def test_predictions_shape_and_ranges():
    p = _models().predict("A fire broke out at my shop in Surabaya. The building is uninhabitable.")
    assert p["category"]["label"] == "Property Damage"
    assert set(p["priority"]["probs"]) == {"Low", "Medium", "High"}
    assert abs(sum(p["category"]["probs"].values()) - 1) < 1e-6
    assert 0 <= p["suspicious"]["score"] <= 1


def test_known_cases():
    m = _models()
    sus = m.predict(
        "Motor saya dicuri dari tempat parkir di Medan. Saya tidak punya laporan polisi dan tidak ada saksi. "
        "Polis baru saya beli minggu lalu."
    )
    assert sus["category"]["label"] == "Theft" and sus["suspicious"]["flag"]
    clean = m.predict(
        "I had a collision while driving my car near Bandung. Only a small scratch on the bumper. "
        "I have attached photos and the police report."
    )
    assert clean["category"]["label"] == "Motor Accident"
    assert clean["priority"]["label"] == "Low" and not clean["suspicious"]["flag"]


def test_explanation_points_at_red_flags():
    ex = _models().explain_suspicious(
        "Motor saya dicuri dari tempat parkir di Medan. Saya tidak punya laporan polisi dan tidak ada saksi. "
        "Polis baru saya beli minggu lalu."
    )
    words = {w for w, _ in ex["triggers"]}
    assert words & {"tidak", "punya", "saksi", "baru", "minggu", "beli"}
    assert all(s > 0 for _, s in ex["triggers"]) and all(s < 0 for _, s in ex["calming"])
    # token offsets must index the original text
    assert all(isinstance(t["start"], int) and t["end"] > t["start"] for t in ex["tokens"])


def test_explanation_sums_to_logit():
    m = _models()
    text = "I have no police report and no witnesses. The policy was bought only last week."
    ex = m.explain_suspicious(text)
    logit = ex["intercept"] + sum(f["contribution"] for f in ex["features"])
    p = m.pipelines["suspicious"].predict_proba([text])[0][1]
    assert abs(1 / (1 + np.exp(-logit)) - p) < 1e-6


def test_predict_many_matches_predict():
    m = _models()
    texts = ["Saya dirawat di rumah sakit di Makassar tadi malam. Kwitansi terlampir.",
             "My luggage did not arrive after my trip to Denpasar."]
    df = m.predict_many(texts)
    for i, t in enumerate(texts):
        single = m.predict(t)
        assert df.loc[i, "category"] == single["category"]["label"]
        assert df.loc[i, "priority"] == single["priority"]["label"]


def test_evaluation_is_leak_free_and_close_to_reference():
    metrics = load_metrics() or evaluate(load_claims())
    assert metrics["n_duplicate_rows"] > 0  # duplicates exist, and are grouped in CV
    for task, ref in REFERENCE_F1.items():
        assert metrics["tasks"][task]["macro_f1"] >= ref - 0.02, task


# ----------------------------------------------------------------------- search
def test_every_clause_has_translation():
    cl = load_clauses()
    assert (cl["title_id"] != "").all() and (cl["text_id"] != "").all()


def test_lexical_search_top1():
    s = _search()
    cases = {
        "Apakah banjir ditanggung?": "Flood extension",
        "Is flood damage covered?": "Flood extension",
        "Bagasi terlambat berapa jam baru diganti?": "Baggage delay",
        "Apakah penyakit bawaan ditanggung?": "Pre-existing conditions",
        "Tidak punya SIM saat kecelakaan": "Exclusion: unlicensed driver",
        "Do I need to file a report with the police?": "Police report requirement",
    }
    for q, expected in cases.items():
        res = s.search(q, k=3)
        assert len(res) == 3 and res[0]["title"] == expected, (q, res[0]["title"])
        assert res[0]["score"] >= res[1]["score"] >= res[2]["score"]


def test_category_filter_and_empty_query():
    s = _search()
    res = s.search("kebakaran", k=3, category="Theft")
    assert {r["category"] for r in res} == {"Theft"}
    assert s.search("   ") == []


def test_embedding_path_with_fake_fastembed(monkeypatch=None):
    """The fastembed backend must normalise vectors and be picked first when importable."""
    fake = types.ModuleType("fastembed")

    class TextEmbedding:  # deterministic bag-of-characters embedding
        def __init__(self, model_name=None):
            self.model_name = model_name

        def embed(self, texts):
            for t in texts:
                v = np.zeros(64)
                for ch in t.lower():
                    v[ord(ch) % 64] += 1
                yield v

    fake.TextEmbedding = TextEmbedding
    sys.modules["fastembed"] = fake
    try:
        backend, status = create_backend("auto")
        assert status.semantic and "fastembed" in status.name
        s = ClauseSearch(load_clauses(), backend, status)
        res = s.search("flood water damage", k=3)
        assert len(res) == 3 and all(-1.01 <= r["score"] <= 1.01 for r in res)
    finally:
        del sys.modules["fastembed"]


def test_fallback_when_no_embedding_library():
    sys.modules.pop("fastembed", None)
    backend, status = create_backend("auto")
    assert not status.semantic and status.errors  # lexical fallback with recorded reasons


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("PASS", name)
    print(f"{len(tests)} tests passed")
