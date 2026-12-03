"""Regenerate the README figures from artifacts/metrics.json (matplotlib only)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
M = json.loads((ROOT / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
TASKS = ["category", "priority", "suspicious"]
REF = {"category": 0.97, "priority": 0.93, "suspicious": 0.89}

fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(3)
ours = [M["tasks"][t]["macro_f1"] for t in TASKS]
b1 = ax.bar(x - 0.18, ours, 0.36, label="This model (grouped nested CV)", color="#2563eb")
b2 = ax.bar(x + 0.18, [REF[t] for t in TASKS], 0.36, label="Reference", color="#9ca3af")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002, f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=8)
ax.set_xticks(x, ["Category (5 classes)", "Priority (L/M/H)", "Suspicious (0/1)"])
ax.set_ylim(0.80, 1.0)
ax.set_ylabel("macro-F1 (y-axis starts at 0.80)")
ax.legend(loc="lower right", fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "f1_vs_reference.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, t in zip(axes, TASKS):
    m = M["tasks"][t]
    arr = np.array(m["confusion_matrix"])
    norm = arr / arr.sum(axis=1, keepdims=True)
    labels = ["Normal", "Suspicious"] if t == "suspicious" else m["labels"]
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_title(f"{t} (macro-F1 {m['macro_f1']:.3f})", fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{arr[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.55 else "black")
fig.tight_layout()
fig.savefig(ROOT / "docs" / "confusion_matrices.png", dpi=150)
print("figures written")
