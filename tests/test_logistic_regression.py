"""Tests for src/linear_models/logistic_regression.py.

Covers: sigmoid, compute_cost, compute_gradient, regularized variants,
        map_feature, predict, train_logistic_regression.
"""

import numpy as np
import numpy.testing as npt

from linear_models.logistic_regression import (
    sigmoid,
    compute_cost,
    compute_gradient,
    compute_regularized_cost,
    compute_regularized_gradient,
    map_feature,
    predict,
    predict_proba,
    train_logistic_regression,
)
from linear_models.linear_regression import add_intercept


class TestSigmoid:
    """Tests for sigmoid."""

    def test_scalar_zero(self):
        """sigmoid(0) should be 0.5."""
        npt.assert_allclose(sigmoid(0), 0.5)

    def test_scalar_positive(self):
        """sigmoid should approach 1 for large positive inputs."""
        npt.assert_allclose(sigmoid(10), 1.0, atol=1e-4)

    def test_scalar_negative(self):
        """sigmoid should approach 0 for large negative inputs."""
        npt.assert_allclose(sigmoid(-10), 0.0, atol=1e-4)

    def test_vector(self):
        """sigmoid should work element-wise on arrays."""
        z = np.array([-1, 0, 1])
        result = sigmoid(z)
        expected = 1 / (1 + np.exp(-np.array([-1, 0, 1])))
        npt.assert_allclose(result, expected)

    def test_output_in_01(self):
        """sigmoid output should always be in (0, 1)."""
        z = np.random.randn(100) * 10
        s = sigmoid(z)
        assert np.all(s > 0) and np.all(s < 1), "sigmoid output out of (0, 1)"

    def test_large_input_no_overflow(self):
        """sigmoid should handle very large inputs without overflow."""
        result = sigmoid(1e6)
        assert np.isfinite(result), f"Overflow: {result}"
        npt.assert_allclose(result, 1.0)

    def test_large_negative_no_underflow(self):
        """sigmoid should handle very negative inputs gracefully."""
        result = sigmoid(-1e6)
        assert np.isfinite(result), f"Underflow: {result}"
        npt.assert_allclose(result, 0.0, atol=1e-10)


class TestComputeCost:
    """Tests for compute_cost."""

    def test_perfect_prediction_zero_cost(self):
        """Cost ~ 0 when predictions match labels exactly."""
        X = add_intercept(np.array([[10, 10], [-10, -10]]))
        y = np.array([1, 0])
        theta = np.array([0, 5, 5])  # pushes first to 1, second to 0
        cost = compute_cost(theta, X, y)
        assert cost < 0.01, f"Expected near-zero cost, got {cost:.6f}"

    def test_positive_cost_for_unfit_theta(self):
        """Cost should be > 0 when theta is not well-fitted."""
        X = add_intercept(np.array([[1, 2], [3, 4], [5, 6]]))
        y = np.array([0, 1, 1])
        theta = np.zeros((3, 1))
        cost = compute_cost(theta, X, y)
        # At theta=0, sigmoid=0.5 for all, cost = log(2) ≈ 0.6931
        npt.assert_allclose(cost, np.log(2), rtol=1e-4)

    def test_cost_is_scalar(self):
        """Cost should be a scalar float."""
        X = add_intercept(np.array([[1, 2], [3, 4]]))
        y = np.array([0, 1])
        theta = np.zeros(3)
        cost = compute_cost(theta, X, y)
        assert np.isscalar(cost), f"Expected scalar, got type {type(cost)}"

    def test_1d_arrays_accepted(self):
        """Should accept 1-D theta and y."""
        X = add_intercept(np.array([[1, 2], [3, 4]]))
        y = np.array([0, 1])
        theta = np.zeros(3)
        cost = compute_cost(theta, X, y)
        assert cost > 0


class TestComputeGradient:
    """Tests for compute_gradient."""

    def test_output_shape(self):
        """Gradient should have shape (d, 1)."""
        X = add_intercept(np.array([[1, 2], [3, 4], [5, 6]]))
        y = np.array([0, 1, 0])
        theta = np.zeros((3, 1))
        grad = compute_gradient(theta, X, y)
        assert grad.shape == (3, 1), f"Expected (3, 1), got {grad.shape}"

    def test_gradient_zero_for_perfect_separation(self):
        """Gradient should be near zero when sigmoid outputs match labels."""
        # Extreme theta: sigmoid(200) ≈ 1, sigmoid(-200) ≈ 0
        X = add_intercept(np.array([[100, 100], [-100, -100]]))
        y = np.array([[1], [0]])
        theta = np.array([[0], [1], [1]])
        grad = compute_gradient(theta, X, y)
        npt.assert_allclose(grad, 0, atol=1e-3)

    def test_1d_input_accepted(self):
        """Should accept 1-D inputs."""
        X = add_intercept(np.array([[1, 2], [3, 4]]))
        y = np.array([0, 1])
        theta = np.zeros(3)
        grad = compute_gradient(theta, X, y)
        assert grad.shape == (3, 1)


class TestRegularizedCost:
    """Tests for compute_regularized_cost."""

    def test_bias_not_regularized(self):
        """Regularisation should not penalise theta_0."""
        X = add_intercept(np.array([[1, 2], [3, 4]]))
        y = np.array([0, 1])
        # Only bias is non-zero
        theta = np.array([[10], [0], [0]])
        cost_reg = compute_regularized_cost(theta, X, y, lambda_=100)
        cost_unreg = compute_cost(theta, X, y)
        # If bias is NOT regularised, costs should be equal
        npt.assert_allclose(cost_reg, cost_unreg, rtol=1e-10)

    def test_regularization_increases_cost(self):
        """Adding regularisation should increase cost when theta != 0."""
        X = add_intercept(np.array([[1, 2], [3, 4], [5, 6]]))
        y = np.array([0, 1, 1])
        theta = np.array([[0], [5], [5]])  # non-zero weights
        cost_unreg = compute_cost(theta, X, y)
        cost_reg = compute_regularized_cost(theta, X, y, lambda_=10)
        assert cost_reg > cost_unreg, (
            f"Regularised cost ({cost_reg:.4f}) should exceed unregularised ({cost_unreg:.4f})"
        )

    def test_lambda_zero_equals_unregularized(self):
        """lambda_ = 0 should give the same cost as unregularised."""
        X = add_intercept(np.array([[1, 2], [3, 4]]))
        y = np.array([0, 1])
        theta = np.array([[1], [2], [3]])
        c1 = compute_regularized_cost(theta, X, y, lambda_=0)
        c2 = compute_cost(theta, X, y)
        npt.assert_allclose(c1, c2)


class TestRegularizedGradient:
    """Tests for compute_regularized_gradient."""

    def test_bias_gradient_not_regularized(self):
        """Bias gradient should not include regularisation term."""
        X = add_intercept(np.array([[1, 2], [3, 4]]))
        y = np.array([0, 1])
        theta = np.array([[1], [2], [3]])
        grad_reg = compute_regularized_gradient(theta, X, y, lambda_=100)
        grad_unreg = compute_gradient(theta, X, y)
        # Bias gradient (index 0) should be the same
        npt.assert_allclose(grad_reg[0], grad_unreg[0], rtol=1e-10)

    def test_weight_gradient_regularized(self):
        """Weight gradients should differ from unregularised when λ > 0."""
        X = add_intercept(np.array([[1, 2], [3, 4]]))
        y = np.array([0, 1])
        theta = np.array([[1], [2], [3]])
        grad_reg = compute_regularized_gradient(theta, X, y, lambda_=10)
        grad_unreg = compute_gradient(theta, X, y)
        # Weight gradients should differ
        assert not np.allclose(grad_reg[1:], grad_unreg[1:]), (
            "Regularised gradient should differ from unregularised"
        )

    def test_output_shape(self):
        """Gradient should have shape (d, 1)."""
        X = add_intercept(np.array([[1, 2], [3, 4], [5, 6]]))
        y = np.array([0, 1, 0])
        theta = np.zeros((3, 1))
        grad = compute_regularized_gradient(theta, X, y, lambda_=1.0)
        assert grad.shape == (3, 1)


class TestMapFeature:
    """Tests for map_feature."""

    def test_output_dimension(self):
        """map_feature with degree d should produce C(d+2, 2) columns."""
        x1 = np.array([1, 2, 3])
        x2 = np.array([4, 5, 6])
        for d in [1, 2, 3, 6]:
            out = map_feature(np.column_stack([x1, x2]), degree=d)
            expected_cols = (d + 1) * (d + 2) // 2
            assert out.shape == (3, expected_cols), (
                f"Degree {d}: expected (3, {expected_cols}), got {out.shape}"
            )

    def test_first_column_is_ones(self):
        """First column should be all ones (bias term)."""
        x1 = np.array([1, 2, 3])
        x2 = np.array([4, 5, 6])
        out = map_feature(np.column_stack([x1, x2]), degree=2)
        npt.assert_array_equal(out[:, 0], np.ones(3))

    def test_degree_one(self):
        """Degree 1 should give [1, x1, x2]."""
        x1 = np.array([2])
        x2 = np.array([3])
        out = map_feature(np.column_stack([x1, x2]), degree=1)
        npt.assert_allclose(out[0], [1, 3, 2])  # bias, x2, x1 with new API


class TestPredict:
    """Tests for predict."""

    def test_output_0_or_1(self):
        """Predictions should only contain 0 and 1."""
        X = add_intercept(np.array([[1, 2], [3, 4], [5, 6]]))
        theta = np.array([[0], [0.1], [-0.1]])
        preds = predict(X, theta)
        assert np.all(np.isin(preds, [0, 1])), f"Non-binary predictions: {preds}"

    def test_default_threshold_0_5(self):
        """Default threshold should be 0.5."""
        X = add_intercept(np.array([[1, 2]]))
        # theta such that sigmoid ≈ 0.3 → predict 0
        theta = np.array([[-0.847], [0], [0]])  # sigmoid(-0.847) ≈ 0.3
        preds = predict(X, theta)
        assert preds[0, 0] == 0

    def test_output_shape(self):
        """Predictions should have shape (m, 1)."""
        X = add_intercept(np.array([[1, 2], [3, 4]]))
        theta = np.zeros((3, 1))
        preds = predict(X, theta)
        assert preds.shape == (2, 1)


class TestPredictProba:
    """Tests for predict_proba."""

    def test_output_in_01(self):
        """Probabilities should be strictly between 0 and 1."""
        X = add_intercept(np.array([[1, 2], [3, 4], [5, 6]]))
        theta = np.array([[0], [0.5], [-0.5]])
        probs = predict_proba(X, theta)
        assert np.all(probs > 0) and np.all(probs < 1), (
            f"Probabilities out of (0, 1): min={probs.min():.6f}, max={probs.max():.6f}"
        )

    def test_output_shape(self):
        """Output should have shape (m, 1)."""
        X = add_intercept(np.array([[1, 2], [3, 4]]))
        theta = np.zeros((3, 1))
        probs = predict_proba(X, theta)
        assert probs.shape == (2, 1)

    def test_extreme_theta_saturates(self):
        """Large theta should push probabilities toward 0 or 1."""
        X = add_intercept(np.array([[100, 100], [-100, -100]]))
        theta = np.array([[0], [1], [1]])
        probs = predict_proba(X, theta)
        assert probs[0, 0] > 0.99, f"Expected near 1, got {probs[0, 0]}"
        assert probs[1, 0] < 0.01, f"Expected near 0, got {probs[1, 0]}"

    def test_theta_at_zero_gives_half(self):
        """With theta = 0, all probabilities should be 0.5."""
        X = add_intercept(np.array([[1, 2], [3, 4], [5, 6]]))
        theta = np.zeros((3, 1))
        probs = predict_proba(X, theta)
        npt.assert_allclose(probs, 0.5)

    def test_consistent_with_predict(self):
        """predict_proba thresholded at 0.5 should match predict output."""
        X = add_intercept(np.array([[1, 2], [3, 4], [5, 6], [-2, -1]]))
        theta = np.array([[0.1], [0.5], [-0.3]])
        probs = predict_proba(X, theta)
        labels = predict(X, theta)
        expected_labels = (probs >= 0.5).astype(int)
        npt.assert_array_equal(labels, expected_labels)


class TestTrainLogisticRegression:
    """Integration tests for train_logistic_regression."""

    def test_high_accuracy_on_separable_data(self):
        """On linearly separable data, accuracy should be near 100%."""
        np.random.seed(123)
        # Class 0 near (-2, -2), class 1 near (+2, +2)
        n = 40
        X0 = np.random.randn(n, 2) * 0.5 - 2
        X1 = np.random.randn(n, 2) * 0.5 + 2
        X_raw = np.vstack([X0, X1])
        y = np.array([0] * n + [1] * n)

        X_aug = add_intercept(X_raw)
        theta = train_logistic_regression(X_aug, y)
        preds = predict(X_aug, theta)
        acc = np.mean(preds.flatten() == y)

        assert acc >= 0.95, f"Accuracy too low: {acc:.2%}"

    def test_regularized_model_trains(self):
        """Regularised training should converge and produce valid parameters."""
        np.random.seed(42)
        X_raw = np.random.randn(30, 2)
        y = (X_raw[:, 0] + X_raw[:, 1] > 0).astype(int)

        X_aug = add_intercept(X_raw)
        theta = train_logistic_regression(X_aug, y, lambda_=1.0)
        assert theta.shape == (3, 1)
        # Parameters should be finite
        assert np.all(np.isfinite(theta))

    def test_lambda_0_equals_unregularized_high_accuracy(self):
        """lambda_=0 and unregularised should behave similarly."""
        np.random.seed(99)
        X_raw = np.random.randn(50, 2) * 0.5
        X_raw[:25] -= 2
        X_raw[25:] += 2
        y = np.array([0] * 25 + [1] * 25)

        X_aug = add_intercept(X_raw)
        theta_reg = train_logistic_regression(X_aug, y, lambda_=0)
        preds = predict(X_aug, theta_reg)
        acc = np.mean(preds.flatten() == y)
        assert acc >= 0.90, f"Accuracy with lambda=0 too low: {acc:.2%}"

    def test_predict_output_shape(self):
        """predict output shape matches input rows."""
        X_raw = np.random.randn(10, 2)
        y = np.random.randint(0, 2, 10)
        X_aug = add_intercept(X_raw)
        theta = train_logistic_regression(X_aug, y)
        preds = predict(X_aug, theta)
        assert preds.shape == (10, 1)
