"""Re-run the model evaluation and refresh ``artifacts/metrics.json``.

    python train.py

The Streamlit app trains its models in ~1 s at start-up, so nothing else needs to be
saved; only the (slower, ~5 s) nested cross-validation report is cached as JSON.
"""
from __future__ import annotations

import warnings

import sklearn

from claimlens.models import REFERENCE_F1, TASKS, ClaimModels, evaluate, load_claims, save_metrics

warnings.filterwarnings("ignore")


def main() -> None:
    df = load_claims()
    metrics = evaluate(df)
    metrics["sklearn_version"] = sklearn.__version__
    path = save_metrics(metrics)

    print(f"rows={metrics['n_rows']}  unique={metrics['n_unique_texts']}  duplicates={metrics['n_duplicate_rows']}")
    print(f"protocol: {metrics['protocol']}\n")
    print(f"{'task':<12}{'macro-F1':>10}{'reference':>11}{'accuracy':>10}")
    for task in TASKS:
        m = metrics["tasks"][task]
        print(f"{task:<12}{m['macro_f1']:>10.4f}{REFERENCE_F1[task]:>11.2f}{m['accuracy']:>10.4f}")
    models = ClaimModels.fit(df)
    print(f"\nfinal suspicious threshold (tuned on all data): {models.threshold:.2f}")
    print(f"metrics written to {path}")


if __name__ == "__main__":
    main()
