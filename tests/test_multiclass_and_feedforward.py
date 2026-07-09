"""Tests for multi-class logistic regression, feedforward NN, and
visualisation helpers.

Covers: one_vs_all, predict_one_vs_all, compute_multiclass_accuracy,
        forward_propagation, predict_neural_network,
        display_digit_grid, plot_misclassified_digits.
"""

import os
import sys

import numpy as np
import numpy.testing as npt
import pytest

from linear_models.multiclass_logistic_regression import (
    one_vs_all,
    predict_one_vs_all,
    compute_multiclass_accuracy,
)
from linear_models.logistic_regression import add_intercept
from neural_network.feedforward import (
    forward_propagation,
    predict_neural_network,
)
from utils.visualization import display_digit_grid, plot_misclassified_digits


# ---------------------------------------------------------------------------
# Test data helpers
# ---------------------------------------------------------------------------

def _make_separable_multiclass_data(n_per_class=30):
    """Create 3-class data where each class is a well-separated Gaussian."""
    rng = np.random.default_rng(42)
    X0 = rng.normal(-3, 0.5, (n_per_class, 2))
    X1 = rng.normal(0, 0.5, (n_per_class, 2))
    X2 = rng.normal(3, 0.5, (n_per_class, 2))
    X = np.vstack([X0, X1, X2])
    y = np.array([1] * n_per_class + [2] * n_per_class + [3] * n_per_class)
    return X, y


def _load_weights():
    """Load Theta1 and Theta2 from the dataset file."""
    import scipy.io as sio
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    weights = sio.loadmat(os.path.join(data_dir, "ex3weights.mat"))
    return weights["Theta1"], weights["Theta2"]


# ---------------------------------------------------------------------------
# one_vs_all
# ---------------------------------------------------------------------------

class TestOneVsAll:
    """Tests for one_vs_all."""

    def test_output_shape(self):
        """all_theta should have shape (K, d)."""
        X, y = _make_separable_multiclass_data(10)
        X_aug = add_intercept(X)
        all_theta = one_vs_all(X_aug, y, num_labels=3, maxiter=200)
        assert all_theta.shape == (3, 3), (
            f"Expected (3, 3), got {all_theta.shape}"
        )

    def test_high_accuracy_on_separable_data(self):
        """Accuracy on well-separated 3-class data should be near 100%."""
        X, y = _make_separable_multiclass_data(20)
        X_aug = add_intercept(X)
        all_theta = one_vs_all(X_aug, y, num_labels=3, maxiter=500)
        preds = predict_one_vs_all(all_theta, X_aug)
        acc = compute_multiclass_accuracy(y, preds)
        assert acc >= 0.85, f"Accuracy too low: {acc:.2%}"


# ---------------------------------------------------------------------------
# predict_one_vs_all
# ---------------------------------------------------------------------------

class TestPredictOneVsAll:
    """Tests for predict_one_vs_all."""

    def test_output_shape(self):
        """Predictions should have shape (m, 1)."""
        X, y = _make_separable_multiclass_data(10)
        X_aug = add_intercept(X)
        all_theta = one_vs_all(X_aug, y, num_labels=3, maxiter=200)
        preds = predict_one_vs_all(all_theta, X_aug)
        assert preds.shape == (30, 1), f"Expected (30, 1), got {preds.shape}"

    def test_labels_in_valid_range(self):
        """All predicted labels must be in [1, num_labels]."""
        X, y = _make_separable_multiclass_data(10)
        X_aug = add_intercept(X)
        all_theta = one_vs_all(X_aug, y, num_labels=3, maxiter=200)
        preds = predict_one_vs_all(all_theta, X_aug)
        assert np.all(preds >= 1) and np.all(preds <= 3), (
            f"Predictions out of range: {preds.min()} – {preds.max()}"
        )


# ---------------------------------------------------------------------------
# compute_multiclass_accuracy
# ---------------------------------------------------------------------------

class TestMulticlassAccuracy:
    """Tests for compute_multiclass_accuracy."""

    def test_perfect(self):
        """Perfect predictions should give 1.0."""
        y_true = np.array([1, 2, 3, 1, 2, 3])
        y_pred = np.array([1, 2, 3, 1, 2, 3])
        npt.assert_allclose(compute_multiclass_accuracy(y_true, y_pred), 1.0)

    def test_all_wrong(self):
        """All-wrong predictions should give 0.0."""
        y_true = np.array([1, 1, 1])
        y_pred = np.array([2, 3, 2])
        npt.assert_allclose(compute_multiclass_accuracy(y_true, y_pred), 0.0)

    def test_partial(self):
        """Should handle partial correct predictions."""
        y_true = np.array([1, 2, 3, 4])
        y_pred = np.array([1, 9, 9, 4])
        npt.assert_allclose(compute_multiclass_accuracy(y_true, y_pred), 0.5)


# ---------------------------------------------------------------------------
# forward_propagation
# ---------------------------------------------------------------------------

class TestForwardPropagation:
    """Tests for forward_propagation."""

    @pytest.fixture(autouse=True)
    def _load(self):
        self.Theta1, self.Theta2 = _load_weights()

    def test_a3_shape(self):
        """Output activations should have shape (m, 10)."""
        X = np.random.default_rng(1).uniform(-1, 1, (5, 400))
        a3 = forward_propagation(self.Theta1, self.Theta2, X)
        assert a3.shape == (5, 10), f"Expected (5, 10), got {a3.shape}"

    def test_a3_in_01(self):
        """Sigmoid output should be in (0, 1)."""
        X = np.random.default_rng(2).uniform(-1, 1, (10, 400))
        a3 = forward_propagation(self.Theta1, self.Theta2, X)
        assert np.all(a3 > 0) and np.all(a3 < 1), "a3 out of (0, 1)"

    def test_weight_dimensions(self):
        """Theta1 should be (25, 401), Theta2 should be (10, 26)."""
        assert self.Theta1.shape == (25, 401), (
            f"Theta1 shape: {self.Theta1.shape}, expected (25, 401)"
        )
        assert self.Theta2.shape == (10, 26), (
            f"Theta2 shape: {self.Theta2.shape}, expected (10, 26)"
        )


# ---------------------------------------------------------------------------
# predict_neural_network
# ---------------------------------------------------------------------------

class TestPredictNeuralNetwork:
    """Tests for predict_neural_network."""

    @pytest.fixture(autouse=True)
    def _load(self):
        self.Theta1, self.Theta2 = _load_weights()

    def test_output_shape(self):
        """Predictions should have shape (m, 1)."""
        X = np.random.default_rng(3).uniform(-1, 1, (50, 400))
        preds = predict_neural_network(self.Theta1, self.Theta2, X)
        assert preds.shape == (50, 1), f"Expected (50, 1), got {preds.shape}"

    def test_labels_in_valid_range(self):
        """Predictions must be in [1, 10]."""
        X = np.random.default_rng(4).uniform(-1, 1, (200, 400))
        preds = predict_neural_network(self.Theta1, self.Theta2, X)
        assert np.all(preds >= 1) and np.all(preds <= 10), (
            f"Predictions out of range: {preds.min()} – {preds.max()}"
        )


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

class TestDisplayDigitGrid:
    """Smoke tests for display_digit_grid."""

    def test_runs_without_error(self):
        """Should run and return a Figure."""
        X = np.random.default_rng(5).uniform(-1, 1, (100, 400))
        fig = display_digit_grid(X, num_examples=9)
        assert fig is not None

    def test_runs_with_save(self, tmp_path):
        """Should save a PNG when save_path is given."""
        X = np.random.default_rng(6).uniform(-1, 1, (50, 400))
        path = str(tmp_path / "digits.png")
        display_digit_grid(X, num_examples=16, save_path=path)
        assert os.path.isfile(path)


class TestPlotMisclassifiedDigits:
    """Smoke tests for plot_misclassified_digits."""

    def test_runs_with_errors(self):
        """Should display misclassified examples."""
        X = np.random.default_rng(7).uniform(-1, 1, (200, 400))
        y_true = np.array([1] * 100 + [2] * 100)
        y_pred = np.array([1] * 90 + [2] * 10 + [1] * 5 + [2] * 95)
        fig = plot_misclassified_digits(X, y_true, y_pred, max_examples=10)
        assert fig is not None

    def test_returns_none_when_no_errors(self):
        """Should return None when there are no misclassifications."""
        X = np.random.default_rng(8).uniform(-1, 1, (50, 400))
        y = np.array([1] * 25 + [2] * 25)
        fig = plot_misclassified_digits(X, y, y, max_examples=10)
        assert fig is None
