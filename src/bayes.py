"""Bayes decision boundary for known Gaussians (report section 3.3)."""
import math

import numpy as np


def bayes_weights(mean_0, mean_1, cov, prior_1=0.5):
    """Linear Bayes rule for equal covariances, as [w1, w2, b].

    Predict class 1 when w1*x1 + w2*x2 + b >= 0.
    """
    w = np.linalg.solve(cov, mean_1 - mean_0)
    b = -0.5 * w @ (mean_0 + mean_1) + math.log(prior_1 / (1 - prior_1))
    return np.array([w[0], w[1], b])


def bayes_accuracy(mean_0, mean_1, cov):
    """Best possible accuracy with equal priors: Phi(d / 2),

    where d is the Mahalanobis distance between the class means.
    """
    diff = mean_1 - mean_0
    d = math.sqrt(diff @ np.linalg.solve(cov, diff))
    return 0.5 * (1 + math.erf(d / 2 / math.sqrt(2)))
