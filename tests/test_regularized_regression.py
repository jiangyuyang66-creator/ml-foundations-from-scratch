"""Tests for src/linear_models/regularized_regression.py."""

import os
import sys

import numpy as np
import numpy.testing as npt

from linear_models.regularized_regression import (
    linear_reg_cost_function,
    train_linear_regression,
    learning_curve,
    poly_features,
    feature_normalize,
    validation_curve,
    predict,
)
from linear_models.linear_regression import add_intercept


class TestLinearRegCostFunction:
    """Tests for linear_reg_cost_function."""

    def test_cost_is_scalar(self):
        X = add_intercept(np.array([[1.0], [2.0], [3.0]]))
        y = np.array([2.0, 4.0, 6.0])
        theta = np.array([0.0, 2.0])
        J, _ = linear_reg_cost_function(theta, X, y, lambda_=0.0)
        assert np.isscalar(J)

    def test_gradient_shape(self):
        X = add_intercept(np.array([[1.0], [2.0], [3.0]]))
        y = np.array([2.0, 4.0, 6.0])
        theta = np.array([0.0, 2.0])
        _, grad = linear_reg_cost_function(theta, X, y, lambda_=0.0)
        assert grad.shape == (2, 1)

    def test_perfect_fit_zero_cost(self):
        X = add_intercept(np.array([1.0, 2.0, 3.0]))
        y = np.array([1.0, 2.0, 3.0])
        theta = np.array([0.0, 1.0])
        J, _ = linear_reg_cost_function(theta, X, y, lambda_=0.0)
        npt.assert_allclose(J, 0.0, atol=1e-10)

    def test_bias_not_regularized(self):
        X = add_intercept(np.array([[1.0], [2.0]]))
        y = np.array([1.0, 2.0])
        theta = np.array([10.0, 0.0])
        J_reg, _ = linear_reg_cost_function(theta, X, y, lambda_=100)
        J_unreg, _ = linear_reg_cost_function(theta, X, y, lambda_=0)
        npt.assert_allclose(J_reg, J_unreg)

    def test_regularization_increases_cost(self):
        X = add_intercept(np.array([[1.0], [2.0], [3.0]]))
        y = np.array([2.0, 4.0, 6.0])
        theta = np.array([0.0, 2.0])
        J0, _ = linear_reg_cost_function(theta, X, y, lambda_=0)
        J10, _ = linear_reg_cost_function(theta, X, y, lambda_=10)
        assert J10 > J0


class TestTrainLinearRegression:
    """Tests for train_linear_regression."""

    def test_output_shape(self):
        X = add_intercept(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        theta = train_linear_regression(X, y)
        assert theta.shape == (2, 1)

    def test_reasonable_fit(self):
        X_raw = np.linspace(0, 10, 50)
        y = 3 + 2 * X_raw + np.random.default_rng(42).normal(0, 0.1, 50)
        X = add_intercept(X_raw)
        theta = train_linear_regression(X, y)
        npt.assert_allclose(theta.flatten(), [3, 2], rtol=0.1)


class TestLearningCurve:
    """Tests for learning_curve."""

    def test_output_lengths(self):
        X_raw = np.linspace(-10, 10, 20)
        y = X_raw ** 2 + np.random.default_rng(1).normal(0, 5, 20)
        X_val_raw = np.linspace(-10, 10, 10)
        y_val = X_val_raw ** 2

        X = add_intercept(X_raw)
        X_val = add_intercept(X_val_raw)

        err_train, err_val = learning_curve(X, y, X_val, y_val, lambda_=0)
        assert len(err_train) == 20
        assert len(err_val) == 20


class TestPolyFeatures:
    """Tests for poly_features."""

    def test_output_shape(self):
        X = np.array([1.0, 2.0, 3.0])
        for p in [1, 2, 5, 8]:
            Xp = poly_features(X, p)
            assert Xp.shape == (3, p), f"Degree {p}: expected (3, {p}), got {Xp.shape}"

    def test_degree_1(self):
        X = np.array([2.0])
        Xp = poly_features(X, 1)
        npt.assert_allclose(Xp[0, 0], 2.0)

    def test_degree_2(self):
        X = np.array([3.0])
        Xp = poly_features(X, 2)
        npt.assert_allclose(Xp[0], [3.0, 9.0])


class TestValidationCurve:
    """Tests for validation_curve."""

    def test_output_lengths(self):
        X_raw = np.linspace(-5, 5, 30)
        y = X_raw + np.random.default_rng(2).normal(0, 1, 30)
        X_val_raw = np.linspace(-5, 5, 10)
        y_val = X_val_raw

        X = add_intercept(X_raw)
        X_val = add_intercept(X_val_raw)

        lams, err_train, err_val = validation_curve(
            X, y, X_val, y_val, lambda_values=[0, 0.1, 1, 10]
        )
        assert len(lams) == 4
        assert len(err_train) == 4
        assert len(err_val) == 4


class TestPredict:
    """Tests for predict."""

    def test_output_shape(self):
        X = add_intercept(np.array([1.0, 2.0, 3.0]))
        theta = np.array([0.5, 1.5])
        preds = predict(X, theta)
        assert preds.shape == (3, 1)


class TestEx5Data:
    """Verify ex5data1.mat is complete."""

    def test_data_keys(self):
        import scipy.io as sio
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        d = sio.loadmat(os.path.join(data_dir, "ex5data1.mat"))
        for key in ["X", "y", "Xval", "yval", "Xtest", "ytest"]:
            assert key in d, f"Missing key: {key}"
        assert d["X"].shape == (12, 1)
        assert d["Xval"].shape == (21, 1)
        assert d["Xtest"].shape == (21, 1)
