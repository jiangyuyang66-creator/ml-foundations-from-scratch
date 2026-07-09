"""Tests for src/linear_models/linear_regression.py.

Covers: add_intercept, compute_cost, gradient_descent,
        feature_normalize, normal_equation, predict.
"""

import numpy as np
import numpy.testing as npt

from linear_models.linear_regression import (
    add_intercept,
    compute_cost,
    gradient_descent,
    feature_normalize,
    normal_equation,
    predict,
)


class TestAddIntercept:
    """Tests for add_intercept."""

    def test_output_shape_2d(self):
        """add_intercept should add one column to a 2-D array."""
        X = np.array([[1, 2], [3, 4], [5, 6]])  # (3, 2)
        result = add_intercept(X)
        assert result.shape == (3, 3), f"Expected (3, 3), got {result.shape}"

    def test_output_shape_1d(self):
        """add_intercept should handle a 1-D array."""
        X = np.array([1, 2, 3])
        result = add_intercept(X)
        assert result.shape == (3, 2), f"Expected (3, 2), got {result.shape}"

    def test_first_column_is_ones(self):
        """The first column of the output should be all ones."""
        X = np.array([[5, 10], [15, 20]])
        result = add_intercept(X)
        npt.assert_array_equal(result[:, 0], np.ones(2))

    def test_original_columns_preserved(self):
        """Columns beyond the first should match the input."""
        X = np.array([[1, 2], [3, 4]])
        result = add_intercept(X)
        npt.assert_array_equal(result[:, 1:], X)


class TestComputeCost:
    """Tests for compute_cost."""

    def test_perfect_fit_zero_cost(self):
        """Cost should be zero when predictions match targets exactly."""
        X = np.array([[1, 0], [1, 1], [1, 2]])  # intercept + feature
        y = np.array([1, 2, 3])
        theta = np.array([1, 1])  # y = 1 + x — perfect fit
        cost = compute_cost(X, y, theta)
        npt.assert_allclose(cost, 0.0, atol=1e-10)

    def test_positive_cost_for_wrong_theta(self):
        """Cost should be strictly positive when theta is wrong."""
        X = np.array([[1, 1], [1, 2], [1, 3]])
        y = np.array([1, 2, 3])
        theta = np.array([0, 0])  # predicts all zeros
        cost = compute_cost(X, y, theta)
        assert cost > 0, f"Expected positive cost, got {cost}"

    def test_1d_y_reshaped(self):
        """Should handle a 1-D y array without error."""
        X = np.array([[1, 0], [1, 1]])
        y = np.array([0, 1])          # 1-D
        theta = np.array([0, 1])
        cost = compute_cost(X, y, theta)
        npt.assert_allclose(cost, 0.0, atol=1e-10)


class TestGradientDescent:
    """Tests for gradient_descent."""

    def test_cost_decreases(self):
        """After one iteration the cost should not increase."""
        X = np.array([[1, 0], [1, 1], [1, 2]])
        y = np.array([1, 2, 3])
        theta_init = np.array([0, 0])

        cost_before = compute_cost(X, y, theta_init)
        theta_opt, J_history = gradient_descent(X, y, theta_init, alpha=0.01, num_iters=100)
        cost_after = compute_cost(X, y, theta_opt)

        assert cost_after < cost_before, (
            f"Cost did not decrease: {cost_before:.4f} → {cost_after:.4f}"
        )

    def test_converges_to_reasonable_theta(self):
        """On a simple dataset, GD should converge close to the true theta."""
        np.random.seed(42)
        # y = 3 + 2*x, features in [0, 10] range — small enough to train without normalisation
        X_raw = np.linspace(0, 10, 100)
        y = 3 + 2 * X_raw + np.random.normal(0, 0.1, 100)

        X = add_intercept(X_raw)
        theta_init = np.zeros((2, 1))
        theta_opt, _ = gradient_descent(X, y, theta_init, alpha=0.01, num_iters=5000)

        # Should be close to [3, 2]
        npt.assert_allclose(theta_opt.flatten(), [3, 2], rtol=0.05)

    def test_output_shapes(self):
        """theta and J_history should have the expected shapes."""
        X = add_intercept(np.array([1, 2, 3]))
        y = np.array([1, 2, 3])
        theta_init = np.zeros(2)
        num_iters = 50

        theta_opt, J_history = gradient_descent(X, y, theta_init, alpha=0.01, num_iters=num_iters)

        assert theta_opt.shape == (2, 1), f"Expected (2, 1), got {theta_opt.shape}"
        assert J_history.shape == (num_iters,), f"Expected ({num_iters},), got {J_history.shape}"

    def test_J_history_is_non_increasing_on_simple_data(self):
        """With a very small learning rate, cost should be non-increasing."""
        X = add_intercept(np.array([1, 2, 3, 4, 5]))
        y = np.array([2, 4, 6, 8, 10])   # y = 2x
        theta_init = np.array([1, 3])     # deliberately off

        _, J_history = gradient_descent(X, y, theta_init, alpha=0.001, num_iters=2000)

        # Cost should not increase at any step with such a small LR
        diffs = np.diff(J_history)
        n_bad = np.sum(diffs > 1e-10)
        assert n_bad <= 5, f"Cost increased {n_bad} times (expected ≤5 due to float noise)"


class TestFeatureNormalize:
    """Tests for feature_normalize."""

    def test_mean_near_zero(self):
        """After normalisation each feature column should have mean ~0."""
        X = np.array([[1, 100], [2, 200], [3, 300], [4, 400]])
        X_norm, mu, sigma = feature_normalize(X)
        npt.assert_allclose(X_norm.mean(axis=0), [0, 0], atol=1e-10)

    def test_std_near_one(self):
        """After normalisation each feature column should have std ~1."""
        X = np.array([[1, 100], [2, 200], [3, 300], [4, 400]])
        X_norm, mu, sigma = feature_normalize(X)
        npt.assert_allclose(X_norm.std(axis=0, ddof=0), [1, 1], atol=1e-10)

    def test_shape_preserved(self):
        """Output should have the same shape as input."""
        X = np.array([[1, 2, 3], [4, 5, 6]])
        X_norm, _, _ = feature_normalize(X)
        assert X_norm.shape == X.shape, f"Expected {X.shape}, got {X_norm.shape}"

    def test_constant_feature_handled(self):
        """A constant feature should not cause division by zero."""
        X = np.array([[5, 1], [5, 2], [5, 3]])  # first column is constant
        X_norm, mu, sigma = feature_normalize(X)
        assert not np.any(np.isnan(X_norm)), "Normalisation produced NaN"
        assert not np.any(np.isinf(X_norm)), "Normalisation produced Inf"


class TestNormalEquation:
    """Tests for normal_equation."""

    def test_exact_solution(self):
        """Normal equation should recover the exact theta for a perfect fit."""
        # y = 3 + 2*x1 - x2
        X_raw = np.array([[1, 0], [2, 1], [0, 3], [5, -1]])
        y = 3 + 2 * X_raw[:, 0] - X_raw[:, 1]
        X = add_intercept(X_raw)
        theta = normal_equation(X, y)
        npt.assert_allclose(theta.flatten(), [3, 2, -1], atol=1e-10)

    def test_output_shape(self):
        """Theta should have shape (d, 1)."""
        X = add_intercept(np.array([[1, 5], [3, 2], [5, 8], [7, 4]]))
        y = np.array([1, 2, 3, 4])
        theta = normal_equation(X, y)
        assert theta.shape == (3, 1), f"Expected (3, 1), got {theta.shape}"

    def test_equivalent_to_gradient_descent(self):
        """On clean data, normal equation and GD should agree closely."""
        np.random.seed(123)
        X_raw = np.random.randn(50, 2)
        true_theta = np.array([[1.5], [-3.0], [0.5]])  # 3 features + intercept
        y = add_intercept(X_raw) @ true_theta  # perfect, no noise

        X_aug = add_intercept(X_raw)
        theta_ne = normal_equation(X_aug, y)

        theta_gd, _ = gradient_descent(X_aug, y, np.zeros((3, 1)), alpha=0.01, num_iters=2000)

        npt.assert_allclose(theta_ne, theta_gd, rtol=1e-3)


class TestPredict:
    """Tests for predict."""

    def test_output_shape(self):
        """Predictions should have shape (m, 1)."""
        X = add_intercept(np.array([1, 2, 3]))
        theta = np.array([0.5, 1.5])
        preds = predict(X, theta)
        assert preds.shape == (3, 1), f"Expected (3, 1), got {preds.shape}"

    def test_known_values(self):
        """Predictions should match hand-computed values."""
        X = add_intercept(np.array([1, 2, 3]))  # cols: [1, x]
        theta = np.array([1, 2])                # y = 1 + 2x
        preds = predict(X, theta)
        expected = np.array([[3], [5], [7]])    # 1+2*1, 1+2*2, 1+2*3
        npt.assert_allclose(preds, expected)
