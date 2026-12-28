"""Figures 5.1 to 5.4 of the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK = "#2a78d6", "#eb6834", "#0b0b0b"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _line(ax, w, **style):
    """Draw w1*x1 + w2*x2 + b = 0 (works for vertical boundaries too)."""
    normal = w[:2]
    point = -w[2] * normal / (normal @ normal)
    along = np.array([-normal[1], normal[0]]) / np.linalg.norm(normal)
    ends = np.array([point - 20 * along, point + 20 * along])
    ax.plot(ends[:, 0], ends[:, 1], **style)


def plot_boundaries(X, y, pocket_w, bayes_w, path, limit=4):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for cls, color, name in [(0, BLUE, "Class 0"), (1, ORANGE, "Class 1")]:
        ax.scatter(*X[y == cls].T, s=14, alpha=0.5, color=color, label=name)
    _line(ax, pocket_w, color=INK, ls="--", lw=2, label="Pocket perceptron")
    _line(ax, bayes_w, color=INK, lw=2, label="Bayes boundary")
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="Feature $x_1$", ylabel="Feature $x_2$",
           title="Overlapping Gaussian data and decision boundaries")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", fontsize=9)
    _save(fig, path)


def plot_errors(errors, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(1, len(errors) + 1), errors, color=BLUE, lw=1.8)
    ax.set(xlabel="Training epoch", ylabel="Misclassified training samples",
           title="Standard perceptron: misclassifications per epoch")
    ax.grid(alpha=0.2)
    _save(fig, path)


def plot_accuracy(scores, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(list(scores), [100 * s for s in scores.values()], color=BLUE, width=0.55)
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set(ylim=(0, 100), ylabel="Test accuracy (%)", title="Test accuracy comparison")
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    _save(fig, path)


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.imshow(cm, cmap="Blues", vmin=0)
    for (r, c), n in np.ndenumerate(cm):
        ax.text(c, r, str(n), ha="center", va="center", fontsize=14,
                color="white" if n > cm.max() / 2 else INK)
    names = ["Class 0", "Class 1"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
           xlabel="Predicted class", ylabel="Actual class",
           title="Bayes classifier confusion matrix")
    _save(fig, path)
