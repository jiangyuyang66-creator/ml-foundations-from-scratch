"""Tests for src/neural_network/backpropagation.py.

Covers: sigmoid_gradient, one_hot_encode, random_initialize_weights,
        roll/unroll_parameters, forward_propagation, nn_cost_function,
        compute_numerical_gradient, check_nn_gradients, predict.
"""

import os
import sys

import numpy as np
import numpy.testing as npt
import pytest

from neural_network.backpropagation import (
    sigmoid_gradient,
    one_hot_encode,
    random_initialize_weights,
    unroll_parameters,
    roll_parameters,
    forward_propagation,
    nn_cost_function,
    compute_numerical_gradient,
    check_nn_gradients,
    predict,
)


# ---------------------------------------------------------------------------
# sigmoid_gradient
# ---------------------------------------------------------------------------

class TestSigmoidGradient:
    """Tests for sigmoid_gradient."""

    def test_at_zero(self):
        """sigmoid_gradient(0) should equal 0.25."""
        npt.assert_allclose(sigmoid_gradient(0.0), 0.25)

    def test_vector(self):
        """Should work element-wise on arrays."""
        z = np.array([-1, 0, 1])
        g = sigmoid_gradient(z)
        assert g.shape == (3,), f"Expected (3,), got {g.shape}"

    def test_output_in_range(self):
        """Values should be in (0, 0.25]."""
        z = np.random.default_rng(1).standard_normal(100) * 5
        g = sigmoid_gradient(z)
        assert np.all(g > 0) and np.all(g <= 0.25), (
            f"sigmoid_gradient out of (0, 0.25]: {g.min():.6f} – {g.max():.6f}"
        )


# ---------------------------------------------------------------------------
# one_hot_encode
# ---------------------------------------------------------------------------

class TestOneHotEncode:
    """Tests for one_hot_encode."""

    def test_output_shape(self):
        """Should return (m, K) matrix."""
        y = np.array([1, 2, 3, 1, 2])
        Y = one_hot_encode(y, 3)
        assert Y.shape == (5, 3), f"Expected (5, 3), got {Y.shape}"

    def test_label_10_maps_to_column_9(self):
        """Label 10 (digit 0) should map to the last column."""
        y = np.array([10])
        Y = one_hot_encode(y, 10)
        assert Y[0, 9] == 1
        assert np.sum(Y) == 1

    def test_one_hot_per_row(self):
        """Each row should sum to exactly 1."""
        y = np.array([1, 5, 10, 3, 7])
        Y = one_hot_encode(y, 10)
        npt.assert_allclose(Y.sum(axis=1), np.ones(5))


# ---------------------------------------------------------------------------
# random_initialize_weights
# ---------------------------------------------------------------------------

class TestRandomInitializeWeights:
    """Tests for random_initialize_weights."""

    def test_output_shape(self):
        """Should have shape (L_out, L_in)."""
        W = random_initialize_weights(10, 5)
        assert W.shape == (5, 10), f"Expected (5, 10), got {W.shape}"

    def test_not_all_zero(self):
        """Weights should not be all zero (symmetry breaking)."""
        W = random_initialize_weights(100, 50)
        assert not np.allclose(W, 0), "Weights are all zero"

    def test_in_epsilon_range(self):
        """Values should lie within [-eps, +eps]."""
        eps = 0.12
        W = random_initialize_weights(20, 30, epsilon_init=eps)
        assert np.all(W >= -eps) and np.all(W <= eps), (
            f"Weights out of [-{eps}, {eps}]"
        )


# ---------------------------------------------------------------------------
# roll / unroll
# ---------------------------------------------------------------------------

class TestRollUnroll:
    """Tests for parameter (un)rolling."""

    def test_round_trip(self):
        """unroll → roll should recover original matrices."""
        rng = np.random.default_rng(42)
        T1 = rng.normal(0, 1, (25, 401))
        T2 = rng.normal(0, 1, (10, 26))
        flat = unroll_parameters(T1, T2)
        R1, R2 = roll_parameters(flat, 400, 25, 10)
        npt.assert_allclose(R1, T1)
        npt.assert_allclose(R2, T2)

    def test_unroll_length(self):
        """Unrolled length should equal sum of sizes."""
        T1 = np.ones((25, 401))
        T2 = np.ones((10, 26))
        flat = unroll_parameters(T1, T2)
        assert len(flat) == 25 * 401 + 10 * 26


# ---------------------------------------------------------------------------
# forward_propagation
# ---------------------------------------------------------------------------

class TestForwardPropagation:
    """Tests for the backprop version of forward_propagation."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        rng = np.random.default_rng(42)
        self.T1 = rng.normal(0, 1, (25, 401))
        self.T2 = rng.normal(0, 1, (10, 26))
        self.X = rng.uniform(-1, 1, (100, 400))

    def test_output_shapes(self):
        """All intermediate activations should have expected shapes."""
        a1, z2, a2, z3, a3 = forward_propagation(self.T1, self.T2, self.X)
        assert a1.shape == (100, 401), f"a1: {a1.shape}"
        assert z2.shape == (100, 25),  f"z2: {z2.shape}"
        assert a2.shape == (100, 26),  f"a2: {a2.shape}"
        assert z3.shape == (100, 10),  f"z3: {z3.shape}"
        assert a3.shape == (100, 10),  f"a3: {a3.shape}"

    def test_a2_bias_column_is_ones(self):
        """First column of a2 should be all ones."""
        *_, a2, _, _ = forward_propagation(self.T1, self.T2, self.X)
        npt.assert_array_equal(a2[:, 0], np.ones(100))

    def test_a1_bias_column_is_ones(self):
        """First column of a1 should be all ones."""
        a1, *_ = forward_propagation(self.T1, self.T2, self.X)
        npt.assert_array_equal(a1[:, 0], np.ones(100))


# ---------------------------------------------------------------------------
# nn_cost_function
# ---------------------------------------------------------------------------

class TestNNCostFunction:
    """Tests for nn_cost_function."""

    @pytest.fixture(autouse=True)
    def _setup(self):
        rng = np.random.default_rng(42)
        self.T1 = rng.normal(0, 1, (5, 4))
        self.T2 = rng.normal(0, 1, (3, 6))
        self.X = rng.uniform(-1, 1, (10, 3))
        self.y = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1])
        self.nn_params = unroll_parameters(self.T1, self.T2)

    def test_cost_is_scalar(self):
        """Cost should be a scalar float."""
        J, _ = nn_cost_function(self.nn_params, 3, 5, 3, self.X, self.y, 0.0)
        assert np.isscalar(J), f"Expected scalar, got {type(J)}"

    def test_gradient_shape(self):
        """Gradient should have same length as nn_params."""
        _, grad = nn_cost_function(self.nn_params, 3, 5, 3, self.X, self.y, 0.0)
        assert grad.shape == self.nn_params.shape

    def test_regularization_increases_cost(self):
        """λ > 0 should give higher cost than λ = 0."""
        J0, _ = nn_cost_function(self.nn_params, 3, 5, 3, self.X, self.y, 0.0)
        J1, _ = nn_cost_function(self.nn_params, 3, 5, 3, self.X, self.y, 10.0)
        assert J1 > J0, f"Regularised cost ({J1:.4f}) should exceed unregularised ({J0:.4f})"

    def test_gradient_check_small_network(self):
        """Analytical gradient should match numerical for a small network."""
        diff = check_nn_gradients(lambda_=0.0)
        assert diff < 1e-8, (
            f"Gradient check failed: relative diff = {diff:.2e} (threshold 1e-8)"
        )

    def test_gradient_check_with_regularization(self):
        """Gradient check should also pass with λ > 0."""
        diff = check_nn_gradients(lambda_=3.0)
        assert diff < 1e-8, (
            f"Regularised gradient check failed: diff = {diff:.2e}"
        )

    def test_nonzero_gradient(self):
        """Gradient should not be all zeros for random params."""
        _, grad = nn_cost_function(self.nn_params, 3, 5, 3, self.X, self.y, 1.0)
        assert not np.allclose(grad, 0), "Gradient is all zeros"


# ---------------------------------------------------------------------------
# compute_numerical_gradient
# ---------------------------------------------------------------------------

class TestNumericalGradient:
    """Tests for compute_numerical_gradient."""

    def test_output_shape(self):
        """Should return same-length vector as input."""
        def f(p):
            return np.sum(p ** 2)
        x = np.array([1.0, 2.0, 3.0])
        ng = compute_numerical_gradient(f, x)
        assert ng.shape == x.shape

    def test_quadratic_accuracy(self):
        """For J = sum(p^2), numerical grad should match 2*p."""
        def f(p):
            return np.sum(p ** 2)
        x = np.array([1.0, 2.0, 3.0])
        ng = compute_numerical_gradient(f, x, epsilon=1e-6)
        npt.assert_allclose(ng, 2 * x, rtol=1e-5)


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------

class TestPredict:
    """Tests for predict."""

    def test_output_shape(self):
        """Should return (m, 1) labels."""
        rng = np.random.default_rng(42)
        T1 = rng.normal(0, 1, (5, 4))
        T2 = rng.normal(0, 1, (3, 6))
        X = rng.uniform(-1, 1, (20, 3))
        preds = predict(T1, T2, X)
        assert preds.shape == (20, 1)

    def test_labels_in_range(self):
        """All labels should be in [1, K]."""
        rng = np.random.default_rng(42)
        T1 = rng.normal(0, 1, (5, 4))
        T2 = rng.normal(0, 1, (3, 6))
        X = rng.uniform(-1, 1, (50, 3))
        preds = predict(T1, T2, X)
        assert np.all(preds >= 1) and np.all(preds <= 3)


# ---------------------------------------------------------------------------
# Pre-trained weights check
# ---------------------------------------------------------------------------

class TestPretrainedWeights:
    """Verify dimensions of the ex4weights.mat file."""

    def test_weight_dimensions(self):
        """Theta1 should be (25, 401), Theta2 should be (10, 26)."""
        import scipy.io as sio
        data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        w = sio.loadmat(os.path.join(data_dir, "ex4weights.mat"))
        assert w["Theta1"].shape == (25, 401)
        assert w["Theta2"].shape == (10, 26)
