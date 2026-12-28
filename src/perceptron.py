"""Standard perceptron with the Pocket Algorithm (report sections 3.2 and 4.3)."""
import numpy as np


def predict(weights, X):
    """Step activation: 1 if w1*x1 + w2*x2 + b >= 0, otherwise 0."""
    return (X @ weights[:2] + weights[2] >= 0).astype(int)


def train(X, y, learning_rate=0.05, epochs=100, rng=None):
    """Train a perceptron and keep the best weights seen along the way.

    Returns (final_weights, pocket_weights, errors_per_epoch).
    Weights are stored as [w1, w2, b]. errors_per_epoch counts the
    samples misclassified (and so corrected) during each pass over the data;
    a count of 0 means the perceptron has converged.
    """
    rng = rng if rng is not None else np.random.default_rng()
    Xb = np.column_stack([X, np.ones(len(X))])  # bias input of 1
    w = np.zeros(3)
    pocket_w = w.copy()
    pocket_errors = int(np.sum(predict(w, X) != y))
    errors_per_epoch = []

    for _ in range(epochs):
        mistakes = 0
        for i in rng.permutation(len(y)):
            y_hat = 1 if Xb[i] @ w >= 0 else 0
            if y_hat != y[i]:
                mistakes += 1
                # w(new) = w(old) + alpha * (y - y_hat) * x
                w = w + learning_rate * (y[i] - y_hat) * Xb[i]
                # Pocket step: keep this vector if it is the best so far
                errors = int(np.sum(predict(w, X) != y))
                if errors < pocket_errors:
                    pocket_errors, pocket_w = errors, w.copy()
        errors_per_epoch.append(mistakes)

    return w, pocket_w, errors_per_epoch
