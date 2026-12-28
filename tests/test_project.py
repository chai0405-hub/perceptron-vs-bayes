import numpy as np
import pytest

from src import data
from src.bayes import bayes_accuracy, bayes_weights
from src.metrics import confusion_matrix
from src.perceptron import predict, train


def test_perceptron_converges_on_separable_data():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-5, 0.5, (50, 2)), rng.normal(5, 0.5, (50, 2))])
    y = np.repeat([0, 1], 50)
    _, _, errors = train(X, y, rng=rng)
    assert errors[-1] == 0


def test_perceptron_does_not_converge_on_overlapping_data():
    rng = np.random.default_rng(0)
    X, y = data.make_dataset(400, rng)
    final_w, pocket_w, errors = train(X, y, epochs=30, rng=rng)
    assert min(errors) > 0
    # The pocket vector is never worse on the training set than the final one
    assert np.sum(predict(pocket_w, X) != y) <= np.sum(predict(final_w, X) != y)


def test_bayes_boundary_matches_hand_calculation():
    w = bayes_weights(data.MEAN_0, data.MEAN_1, data.COV)
    # inverse(COV) @ [2, 0] = [2, -0.9] / (1 - 0.45**2)
    np.testing.assert_allclose(w, [2 / 0.7975, -0.9 / 0.7975, 0], atol=1e-12)


def test_bayes_accuracy_matches_simulation():
    X, y = data.make_dataset(200_000, np.random.default_rng(1))
    w = bayes_weights(data.MEAN_0, data.MEAN_1, data.COV)
    expected = bayes_accuracy(data.MEAN_0, data.MEAN_1, data.COV)
    assert np.mean(predict(w, X) == y) == pytest.approx(expected, abs=0.003)


def test_confusion_matrix_layout():
    cm = confusion_matrix(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert cm.tolist() == [[1, 1], [0, 2]]
