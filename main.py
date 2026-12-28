"""Perceptron convergence vs. the Bayes decision boundary.

Runs the full experiment and writes figures and metrics to results/.
Usage: python main.py [--seed 42] [--epochs 100] [--lr 0.05]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src import data, plots
from src.bayes import bayes_accuracy, bayes_weights
from src.metrics import accuracy, confusion_matrix
from src.perceptron import predict, train


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        parser.error("--epochs must be at least 1 and --lr must be positive")

    rng = np.random.default_rng(args.seed)
    X_train, y_train = data.make_dataset(400, rng)
    X_test, y_test = data.make_dataset(1000, rng)

    final_w, pocket_w, errors = train(X_train, y_train, args.lr, args.epochs, rng)
    bayes_w = bayes_weights(data.MEAN_0, data.MEAN_1, data.COV)

    models = {"Standard Perceptron": final_w, "Pocket Perceptron": pocket_w,
              "Bayes Classifier": bayes_w}
    scores = {name: accuracy(y_test, predict(w, X_test)) for name, w in models.items()}
    cm = confusion_matrix(y_test, predict(bayes_w, X_test))
    limit = bayes_accuracy(data.MEAN_0, data.MEAN_1, data.COV)

    args.out.mkdir(parents=True, exist_ok=True)
    plots.plot_boundaries(X_train, y_train, pocket_w, bayes_w, args.out / "decision_boundaries.png")
    plots.plot_errors(errors, args.out / "errors_per_epoch.png")
    plots.plot_accuracy(scores, args.out / "accuracy_comparison.png")
    plots.plot_confusion(cm, args.out / "bayes_confusion_matrix.png")
    (args.out / "metrics.json").write_text(json.dumps({
        "seed": args.seed, "epochs": args.epochs, "learning_rate": args.lr,
        "test_accuracy": scores, "theoretical_bayes_accuracy": round(limit, 4),
        "bayes_confusion_matrix": cm.tolist(),
        "training_errors_per_epoch": errors,
    }, indent=2) + "\n")

    for name, score in scores.items():
        print(f"{name:<22}{score:.2%}")
    print(f"{'Theoretical limit':<22}{limit:.2%}")
    print(f"Misclassified per epoch: min {min(errors)}, max {max(errors)}, last {errors[-1]}")
    print(f"Bayes confusion matrix: {cm.tolist()}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
