"""Policy-clause search.

Primary backend: multilingual sentence embeddings
(``paraphrase-multilingual-MiniLM-L12-v2``), loaded through ``fastembed`` (ONNX, no
PyTorch needed) or, if that is unavailable, ``sentence-transformers``. Queries in
Indonesian or English are embedded in the same space as the (English) clauses and
ranked by cosine similarity.

Fallback backend (used only if no embedding model can be loaded, e.g. offline):
TF-IDF over the English *and* Indonesian clause text plus a small ID->EN glossary
for query expansion. The UI always shows which backend is active.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .clauses_id import CLAUSES_ID

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Indonesian -> English glossary, used only by the lexical fallback.
GLOSSARY = {
    "banjir": "flood water", "kebanjiran": "flood water", "ditanggung": "covered cover",
    "tanggung": "cover", "menanggung": "cover", "dijamin": "covered", "jaminan": "cover",
    "kebakaran": "fire", "terbakar": "fire", "petir": "lightning", "ledakan": "explosion",
    "pencurian": "theft stolen burglary", "dicuri": "stolen theft", "maling": "theft",
    "pembobolan": "burglary break-in", "polisi": "police", "laporan": "report",
    "bagasi": "baggage luggage", "koper": "baggage luggage", "terlambat": "delayed delay",
    "tertunda": "delayed delay", "penerbangan": "flight", "pesawat": "flight",
    "pembatalan": "cancellation cancelled", "batal": "cancelled cancellation",
    "dibatalkan": "cancelled cancellation", "rumah sakit": "hospital",
    "rawat inap": "inpatient hospitalization", "dirawat": "hospitalization inpatient",
    "operasi": "surgery", "penyakit": "illness", "bawaan": "pre-existing",
    "sebelumnya": "before pre-existing", "tunggu": "waiting period", "sim": "license",
    "pengemudi": "driver", "kecelakaan": "accident collision", "tabrakan": "collision",
    "ditabrak": "collision", "mobil": "vehicle car", "motor": "vehicle motorcycle",
    "kendaraan": "vehicle", "tunai": "cash", "uang": "cash", "perhiasan": "jewelry",
    "berharga": "valuables", "batas": "limit", "kwitansi": "receipts",
    "kerusakan": "damage", "rusak": "damage damaged", "pihak ketiga": "third-party third parties",
    "pengecualian": "exclusion excluded", "dikecualikan": "excluded exclusion",
    "hotel": "accommodation", "akomodasi": "accommodation", "menginap": "accommodation",
    "transportasi": "transport", "gigi": "dental", "kehamilan": "pregnancy",
    "diabetes": "pre-existing illness",
}


# --------------------------------------------------------------------- backends
class LexicalBackend:
    name = "lexical (TF-IDF + glossary)"
    semantic = False

    def fit(self, docs: list[str]) -> "LexicalBackend":
        self._vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True
        )
        self._word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=True)
        self._m_char = self._vec.fit_transform(docs)
        self._m_word = self._word.fit_transform(docs)
        return self

    @staticmethod
    def expand(query: str) -> str:
        q = query.lower()
        extra = [en for idn, en in GLOSSARY.items() if re.search(rf"\b{re.escape(idn)}\b", q)]
        return f"{query} {' '.join(extra)}".strip()

    def score(self, query: str) -> np.ndarray:
        q = self.expand(query)
        s_char = (self._m_char @ self._vec.transform([q]).T).toarray().ravel()
        s_word = (self._m_word @ self._word.transform([q]).T).toarray().ravel()
        return 0.5 * s_char + 0.5 * s_word


def _normalise(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-9, None)


class FastEmbedBackend:
    semantic = True

    def __init__(self) -> None:
        from fastembed import TextEmbedding  # imported lazily: optional dependency

        self._model = TextEmbedding(model_name=MODEL_ID)
        self.name = "fastembed · paraphrase-multilingual-MiniLM-L12-v2"

    def _embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.vstack([np.asarray(v) for v in self._model.embed(list(texts))]))

    def fit(self, docs: list[str]) -> "FastEmbedBackend":
        self._docs = self._embed(docs)
        return self

    def score(self, query: str) -> np.ndarray:
        return self._docs @ self._embed([query])[0]


class SentenceTransformerBackend:
    semantic = True

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._model = SentenceTransformer(MODEL_ID)
        self.name = "sentence-transformers · paraphrase-multilingual-MiniLM-L12-v2"

    def fit(self, docs: list[str]) -> "SentenceTransformerBackend":
        self._docs = _normalise(self._model.encode(list(docs), normalize_embeddings=True))
        return self

    def score(self, query: str) -> np.ndarray:
        return self._docs @ _normalise(self._model.encode([query], normalize_embeddings=True))[0]


_BACKENDS = {
    "fastembed": FastEmbedBackend,
    "sentence-transformers": SentenceTransformerBackend,
    "lexical": LexicalBackend,
}


@dataclass
class BackendStatus:
    name: str
    semantic: bool
    errors: list[str] = field(default_factory=list)


def create_backend(preferred: str | None = None):
    """Return ``(backend_instance, BackendStatus)``.

    ``preferred`` / env ``CLAIMLENS_BACKEND``: ``auto`` (default), ``fastembed``,
    ``sentence-transformers`` or ``lexical``.
    """
    choice = (preferred or os.getenv("CLAIMLENS_BACKEND", "auto")).lower()
    order = ["fastembed", "sentence-transformers", "lexical"] if choice == "auto" else [choice, "lexical"]
    errors: list[str] = []
    for key in order:
        cls = _BACKENDS.get(key)
        if cls is None:
            errors.append(f"unknown backend '{key}'")
            continue
        try:
            backend = cls()
            return backend, BackendStatus(backend.name, backend.semantic, errors)
        except Exception as exc:  # noqa: BLE001 - any load/download failure -> next backend
            errors.append(f"{key}: {type(exc).__name__}: {str(exc)[:160]}")
    raise RuntimeError("No search backend could be created: " + "; ".join(errors))


# ------------------------------------------------------------------- clause search
def load_clauses(path: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(Path(path) if path else DATA_DIR / "proyek2_policy_clauses.csv")
    missing = {"category", "title", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"Clauses file is missing columns: {sorted(missing)}")
    df = df.dropna(subset=["title", "text"]).reset_index(drop=True)
    df["title_id"] = df["title"].map(lambda t: CLAUSES_ID.get(t, ("", ""))[0])
    df["text_id"] = df["title"].map(lambda t: CLAUSES_ID.get(t, ("", ""))[1])
    return df


class ClauseSearch:
    """Rank clauses for a free-text question (Indonesian or English)."""

    def __init__(self, clauses: pd.DataFrame, backend, status: BackendStatus | None = None):
        self.clauses = clauses.reset_index(drop=True)
        self.backend = backend
        self.status = status or BackendStatus(getattr(backend, "name", "custom"),
                                              getattr(backend, "semantic", False))
        en = (self.clauses["title"] + ". " + self.clauses["text"]).tolist()
        idn = (self.clauses["title_id"].fillna("") + ". " + self.clauses["text_id"].fillna("")).tolist()
        # Each clause is indexed twice (EN + ID text); its score is the better of the two.
        self.backend.fit(en + idn)

    def search(self, query: str, k: int = 3, category: str | None = None) -> list[dict]:
        query = (query or "").strip()
        if not query:
            return []
        n = len(self.clauses)
        s = np.asarray(self.backend.score(query), dtype=float)
        s = np.maximum(s[:n], s[n:])
        idx = np.arange(n)
        if category:
            idx = idx[(self.clauses["category"] == category).to_numpy()]
        idx = idx[np.argsort(-s[idx])][:k]
        rows = []
        for rank, i in enumerate(idx, start=1):
            c = self.clauses.iloc[i]
            rows.append({
                "rank": rank, "score": float(s[i]), "category": c["category"],
                "title": c["title"], "text": c["text"],
                "title_id": c["title_id"], "text_id": c["text_id"],
            })
        return rows
