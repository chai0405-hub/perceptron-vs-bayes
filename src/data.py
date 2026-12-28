"""Synthetic two-class Gaussian data (report section 3.1)."""
import numpy as np

MEAN_0 = np.array([-1.0, 0.0])
MEAN_1 = np.array([1.0, 0.0])
COV = np.array([[1.0, 0.45], [0.45, 1.0]])


def make_dataset(n_per_class, rng, mean_0=MEAN_0, mean_1=MEAN_1, cov=COV):
    """Draw n_per_class samples from each Gaussian and shuffle them."""
    X = np.vstack([
        rng.multivariate_normal(mean_0, cov, n_per_class),
        rng.multivariate_normal(mean_1, cov, n_per_class),
    ])
    y = np.repeat([0, 1], n_per_class)
    order = rng.permutation(len(y))
    return X[order], y[order]
