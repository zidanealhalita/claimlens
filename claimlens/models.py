"""Claim classifiers: category (5 classes), priority (Low/Medium/High) and suspicious.

All three are TF-IDF + logistic regression pipelines. They are deliberately simple,
fast to train at start-up and, for the *suspicious* task, directly explainable
(every feature contributes ``tf-idf value x coefficient`` to the log-odds).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_union

from .text import TOKEN_PATTERN, tokenize

TASKS = ("category", "priority", "suspicious")
REFERENCE_F1 = {"category": 0.97, "priority": 0.93, "suspicious": 0.89}
PRIORITY_ORDER = ["Low", "Medium", "High"]
SEED = 42
RELATIVE_CUTOFF = 0.20  # a word must carry >=20% of the strongest word's push to be shown...
ABSOLUTE_CUTOFF = 0.15  # ...and at least this much log-odds, so clean claims stay uncoloured
THRESHOLD_GRID = np.round(np.arange(0.30, 0.91, 0.05), 2)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"


# --------------------------------------------------------------------------- data
def load_claims(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else DATA_DIR / "proyek2_claims_text.csv"
    df = pd.read_csv(path)
    missing = {"text", "category", "priority", "suspicious"} - set(df.columns)
    if missing:
        raise ValueError(f"Claims file is missing columns: {sorted(missing)}")
    df = df.dropna(subset=["text", "category", "priority", "suspicious"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["suspicious"] = df["suspicious"].astype(int)
    if "language" not in df.columns:
        df["language"] = "n/a"
    return df.reset_index(drop=True)


def _groups(texts: pd.Series) -> np.ndarray:
    """Identical narratives share a group so they never straddle train and test."""
    return pd.factorize(texts.str.lower().str.strip())[0]


# --------------------------------------------------------------------- pipelines
def _word_vec(ngram=(1, 2), binary=False) -> TfidfVectorizer:
    return TfidfVectorizer(
        token_pattern=TOKEN_PATTERN, ngram_range=ngram, sublinear_tf=True,
        min_df=2, binary=binary,
    )


def build_pipeline(task: str) -> Pipeline:
    if task == "category":
        feats = make_union(
            _word_vec((1, 2)),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
        )
        clf = LogisticRegression(C=3, max_iter=3000)
    elif task == "priority":
        feats = _word_vec((1, 2))
        clf = LogisticRegression(C=3, max_iter=3000)
    elif task == "suspicious":
        feats = _word_vec((1, 2), binary=True)
        clf = LogisticRegression(C=1, max_iter=3000, class_weight="balanced")
    else:
        raise ValueError(f"Unknown task: {task}")
    return Pipeline([("vec", feats), ("clf", clf)])


def _best_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    scores = [f1_score(y_true, (proba >= t).astype(int), average="macro") for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])


def _inner_cv() -> StratifiedGroupKFold:
    return StratifiedGroupKFold(5, shuffle=True, random_state=SEED)


# -------------------------------------------------------------------- evaluation
def evaluate(df: pd.DataFrame, n_splits: int = 5) -> dict:
    """Nested, group-aware cross-validation.

    * identical narratives never appear in both train and test (the file contains
      many exact duplicates, which would otherwise inflate every score);
    * the decision threshold of the *suspicious* model is tuned only on the
      training part of each fold, never on the fold being scored.
    """
    groups = _groups(df["text"])
    outer = StratifiedGroupKFold(n_splits, shuffle=True, random_state=SEED)
    results: dict = {}
    for task in TASKS:
        y = df[task].to_numpy()
        pred = np.empty(len(df), dtype=object if task != "suspicious" else int)
        proba = np.zeros(len(df))
        fold_thresholds: list[float] = []
        for tr, te in outer.split(df["text"], y, groups):
            x_tr, x_te = df["text"].iloc[tr], df["text"].iloc[te]
            pipe = build_pipeline(task)
            if task == "suspicious":
                p_in = cross_val_predict(
                    build_pipeline(task), x_tr, y[tr], cv=_inner_cv(),
                    groups=groups[tr], method="predict_proba",
                )[:, 1]
                thr = _best_threshold(y[tr], p_in)
                fold_thresholds.append(thr)
                pipe.fit(x_tr, y[tr])
                proba[te] = pipe.predict_proba(x_te)[:, 1]
                pred[te] = (proba[te] >= thr).astype(int)
            else:
                pipe.fit(x_tr, y[tr])
                pred[te] = pipe.predict(x_te)

        labels = PRIORITY_ORDER if task == "priority" else (
            [0, 1] if task == "suspicious" else sorted(df[task].unique())
        )
        p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
        per_lang = {
            lang: round(float(f1_score(y[m], pred[m], average="macro")), 4)
            for lang, m in ((lg, (df["language"] == lg).to_numpy()) for lg in sorted(df["language"].unique()))
            if m.sum() > 0
        }
        entry = {
            "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
            "accuracy": round(float(accuracy_score(y, pred)), 4),
            "reference_macro_f1": REFERENCE_F1[task],
            "labels": [str(l) for l in labels],
            "per_class": [
                {"label": str(l), "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                 "f1": round(float(f[i]), 4), "support": int(s[i])}
                for i, l in enumerate(labels)
            ],
            "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
            "macro_f1_by_language": per_lang,
        }
        if task == "suspicious":
            entry["fold_thresholds"] = fold_thresholds
            entry["macro_f1_at_0_5"] = round(
                float(f1_score(y, (proba >= 0.5).astype(int), average="macro")), 4
            )
        results[task] = entry

    uniq = int(df["text"].str.lower().str.strip().nunique())
    return {
        "protocol": f"{n_splits}-fold StratifiedGroupKFold (groups = identical narratives), "
                    "threshold tuned in an inner CV",
        "n_rows": int(len(df)),
        "n_unique_texts": uniq,
        "n_duplicate_rows": int(len(df) - uniq),
        "tasks": results,
    }


def save_metrics(metrics: dict, path: str | Path | None = None) -> Path:
    path = Path(path) if path else ARTIFACT_DIR / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_metrics(path: str | Path | None = None) -> dict | None:
    path = Path(path) if path else ARTIFACT_DIR / "metrics.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------- final model
@dataclass
class ClaimModels:
    pipelines: dict[str, Pipeline]
    threshold: float = 0.5
    meta: dict = field(default_factory=dict)

    # -- training -----------------------------------------------------------
    @classmethod
    def fit(cls, df: pd.DataFrame) -> "ClaimModels":
        pipes = {t: build_pipeline(t).fit(df["text"], df[t].to_numpy()) for t in TASKS}
        groups = _groups(df["text"])
        p_oof = cross_val_predict(
            build_pipeline("suspicious"), df["text"], df["suspicious"].to_numpy(),
            cv=_inner_cv(), groups=groups, method="predict_proba",
        )[:, 1]
        thr = _best_threshold(df["suspicious"].to_numpy(), p_oof)
        return cls(pipes, thr, {"n_train": int(len(df))})

    # -- inference ----------------------------------------------------------
    def _ordered(self, task: str, proba: np.ndarray) -> dict[str, float]:
        classes = [str(c) for c in self.pipelines[task].classes_]
        out = dict(zip(classes, map(float, proba)))
        if task == "priority":
            return {k: out.get(k, 0.0) for k in PRIORITY_ORDER}
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def predict(self, text: str, threshold: float | None = None) -> dict:
        thr = self.threshold if threshold is None else float(threshold)
        out: dict = {}
        for task in ("category", "priority"):
            probs = self._ordered(task, self.pipelines[task].predict_proba([text])[0])
            label = max(probs, key=probs.get)
            out[task] = {"label": label, "confidence": probs[label], "probs": probs}
        score = float(self.pipelines["suspicious"].predict_proba([text])[0][1])
        out["suspicious"] = {"score": score, "flag": score >= thr, "threshold": thr}
        return out

    def predict_many(self, texts: list[str], threshold: float | None = None) -> pd.DataFrame:
        thr = self.threshold if threshold is None else float(threshold)
        res = pd.DataFrame({"text": texts})
        for task in ("category", "priority"):
            proba = self.pipelines[task].predict_proba(texts)
            classes = np.array([str(c) for c in self.pipelines[task].classes_])
            res[task] = classes[proba.argmax(axis=1)]
            res[f"{task}_confidence"] = proba.max(axis=1).round(4)
        score = self.pipelines["suspicious"].predict_proba(texts)[:, 1]
        res["suspicious_score"] = score.round(4)
        res["suspicious_flag"] = (score >= thr).astype(int)
        return res

    # -- explanation --------------------------------------------------------
    def explain_suspicious(self, text: str, top_n: int = 8) -> dict:
        """Word-level contribution to the suspicious log-odds.

        Each active n-gram contributes ``tf-idf x coefficient``; that contribution
        is spread evenly over the tokens the n-gram covers, so that single words
        can be highlighted. Positive = pushes towards suspicious, negative =
        reassuring.
        """
        pipe = self.pipelines["suspicious"]
        vec, clf = pipe.named_steps["vec"], pipe.named_steps["clf"]
        names = vec.get_feature_names_out()
        coef = clf.coef_[0]
        x = vec.transform([text]).tocsr()

        toks = tokenize(text)
        words = [t for t, _, _ in toks]
        scores = np.zeros(len(toks))
        features = []
        for idx, val in zip(x.indices, x.data):
            contrib = float(val * coef[idx])
            gram = names[idx].split(" ")
            n = len(gram)
            features.append({"feature": names[idx], "contribution": contrib})
            occ = [i for i in range(len(words) - n + 1) if words[i:i + n] == gram]
            for i in occ:
                scores[i:i + n] += contrib / (n * len(occ))

        tokens = [
            {"text": text[s:e], "start": s, "end": e, "score": float(sc)}
            for (_, s, e), sc in zip(toks, scores)
        ]
        agg: dict[str, float] = {}
        for (w, _, _), sc in zip(toks, scores):
            agg[w] = agg.get(w, 0.0) + float(sc)
        # Only words carrying a meaningful share of the strongest push (either direction) are shown.
        pos_max = max([s for s in agg.values() if s > 0] or [0.0])
        neg_min = min([s for s in agg.values() if s < 0] or [0.0])
        cutoff = max(RELATIVE_CUTOFF * max(pos_max, -neg_min), ABSOLUTE_CUTOFF)
        triggers = sorted(((w, s) for w, s in agg.items() if s >= cutoff), key=lambda kv: -kv[1])[:top_n]
        calming = sorted(((w, s) for w, s in agg.items() if s <= -cutoff), key=lambda kv: kv[1])[:top_n]
        features.sort(key=lambda f: -abs(f["contribution"]))
        return {
            "tokens": tokens,
            "pos_max": float(max([tk["score"] for tk in tokens if tk["score"] > 0] or [0.0])),
            "neg_min": float(min([tk["score"] for tk in tokens if tk["score"] < 0] or [0.0])),
            "cutoff": float(cutoff),
            "triggers": triggers,
            "calming": calming,
            "features": features,
            "intercept": float(clf.intercept_[0]),
        }
