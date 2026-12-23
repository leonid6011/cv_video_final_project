"""Построение кривых обучения из сохранённых историй."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


root = Path(__file__).resolve().parent
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for kind in ("last", "mean", "gru"):
    with (root / "artifacts" / f"{kind}.history.json").open() as f:
        history = json.load(f)

    curve = history["curve"]
    epochs = [row["epoch"] for row in curve]
    loss = [row["train_loss"] for row in curve]
    brier = [row["validation_brier"] for row in curve]
    best = history["best_epoch"]
    best_index = epochs.index(best)

    line, = axes[0].plot(epochs, loss, label=kind)
    axes[1].plot(epochs, brier, color=line.get_color(),
                 label=f"{kind} (best: {best})")
    axes[1].scatter(best, brier[best_index], color=line.get_color(),
                    marker="o", zorder=3)

axes[0].set_title("Train BCE loss")
axes[0].set_ylabel("Loss")
axes[1].set_title("Validation Brier score")
axes[1].set_ylabel("Brier score")

for ax in axes:
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.25)

fig.tight_layout()
output = root / "outputs" / "learning_curves.png"
output.parent.mkdir(exist_ok=True)
fig.savefig(output, dpi=160)
plt.close(fig)
print(output)
