r"""Neural network backpropagation from scratch with NumPy.

Implements the full training pipeline for a two-layer feedforward
neural network (one hidden layer, one output layer):

1. Forward propagation — compute layer activations.
2. Cost function — cross-entropy with L2 regularisation.
3. Backpropagation — compute gradients via the chain rule.
4. Gradient checking — verify analytical gradients against finite
   differences.
5. Training — optimise via ``scipy.optimize.minimize``.

Architecture::

    Input (400)  →  Hidden (25, sigmoid)  →  Output (10, sigmoid)
"""

import numpy as np
from scipy.optimize import minimize

from linear_models.logistic_regression import sigmoid


# ---------------------------------------------------------------------------
# Basic building blocks (self-contained to avoid circular imports)
# ---------------------------------------------------------------------------

def sigmoid_gradient(z):
    r"""Derivative of the sigmoid function w.r.t. its input.

    .. math::
        \sigma'(z) = \sigma(z) \, (1 - \sigma(z))

    Parameters
    ----------
    z : ndarray or scalar
        Input value(s).

    Returns
    -------
    ndarray or scalar
        Gradient of the sigmoid, same shape as *z*.
    """
    s = sigmoid(z)
    return s * (1 - s)


def add_intercept(X):
    """Prepend a column of ones to the feature matrix.

    Parameters
    ----------
    X : ndarray of shape (m, d)

    Returns
    -------
    ndarray of shape (m, d + 1)
    """
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    m = X.shape[0]
    return np.column_stack([np.ones(m), X])


def one_hot_encode(y, num_labels):
    r"""Convert integer labels to a one-hot (1-of-K) matrix.

    Label 10 is treated as the 10-th class (digit 0  →  index 9).

    Parameters
    ----------
    y : ndarray of shape (m,) or (m, 1)
        Integer labels in :math:`\{1, \dots, K\}`.
    num_labels : int
        Number of classes *K*.

    Returns
    -------
    ndarray of shape (m, K)
        Each row has a 1 in the column corresponding to the label.
    """
    m = len(np.asarray(y).flatten())
    y_flat = np.asarray(y).flatten()
    Y = np.zeros((m, num_labels))
    # Label 10 → column 9, label k → column k-1
    Y[np.arange(m), y_flat - 1] = 1
    return Y


# ---------------------------------------------------------------------------
# Weight initialisation
# ---------------------------------------------------------------------------

def random_initialize_weights(L_in, L_out, epsilon_init=0.12):
    r"""Randomly initialise a weight matrix for symmetry breaking.

    Each entry is drawn uniformly from
    :math:`[-\varepsilon_{\text{init}}, +\varepsilon_{\text{init}}]`.

    .. note::

       All-zero initialisation causes every hidden unit to compute
       the same function and receive the same gradient — the network
       never breaks symmetry.  Random initialisation prevents this.

    Parameters
    ----------
    L_in : int
        Number of incoming connections (including the bias unit).
    L_out : int
        Number of outgoing units (not counting the bias unit).

    Returns
    -------
    ndarray of shape (L_out, L_in)
    """
    return np.random.default_rng().uniform(
        -epsilon_init, epsilon_init, (L_out, L_in)
    )


# ---------------------------------------------------------------------------
# Parameter (un)rolling — for passing weights to scipy.optimize.minimize
# ---------------------------------------------------------------------------

def unroll_parameters(Theta1, Theta2):
    """Flatten both weight matrices into a single 1-D vector.

    Parameters
    ----------
    Theta1 : ndarray of shape (hidden_size, input_size + 1)
    Theta2 : ndarray of shape (num_labels, hidden_size + 1)

    Returns
    -------
    ndarray of shape (total_params,)
    """
    return np.concatenate([Theta1.ravel(), Theta2.ravel()])


def roll_parameters(nn_params, input_layer_size, hidden_layer_size, num_labels):
    """Reshape a flat parameter vector into Theta1 and Theta2.

    Parameters
    ----------
    nn_params : ndarray of shape (total_params,)
    input_layer_size : int
        Number of input features (400 for digit recognition).
    hidden_layer_size : int
        Number of hidden units (25).
    num_labels : int
        Number of output classes (10).

    Returns
    -------
    Theta1 : ndarray of shape (hidden_size, input_size + 1)
    Theta2 : ndarray of shape (num_labels, hidden_size + 1)
    """
    n1 = hidden_layer_size * (input_layer_size + 1)
    Theta1 = nn_params[:n1].reshape(hidden_layer_size, input_layer_size + 1)
    Theta2 = nn_params[n1:].reshape(num_labels, hidden_layer_size + 1)
    return Theta1, Theta2


# ---------------------------------------------------------------------------
# Forward propagation (returns intermediate values for backprop)
# ---------------------------------------------------------------------------

def forward_propagation(Theta1, Theta2, X):
    r"""Forward propagation through a two-layer network.

    Returns output activations **and** intermediate values needed for
    backpropagation.

    .. math::

        a^{(1)} &= [1 \;\; X]                    \\
        z^{(2)} &= a^{(1)} \Theta_1^T            \\
        a^{(2)} &= [1 \;\; \sigma(z^{(2)})]      \\
        z^{(3)} &= a^{(2)} \Theta_2^T            \\
        a^{(3)} &= \sigma(z^{(3)})

    Parameters
    ----------
    Theta1 : ndarray of shape (hidden_size, input_size + 1)
    Theta2 : ndarray of shape (num_labels, hidden_size + 1)
    X : ndarray of shape (m, input_size)
        Raw features (no bias column).

    Returns
    -------
    a1 : ndarray of shape (m, input_size + 1)
    z2 : ndarray of shape (m, hidden_size)
    a2 : ndarray of shape (m, hidden_size + 1)
    z3 : ndarray of shape (m, num_labels)
    a3 : ndarray of shape (m, num_labels)
    """
    a1 = add_intercept(X)          # (m, 401)
    z2 = a1 @ Theta1.T             # (m,  25)
    a2 = sigmoid(z2)               # (m,  25)
    a2_bias = add_intercept(a2)     # (m,  26)
    z3 = a2_bias @ Theta2.T        # (m,  10)
    a3 = sigmoid(z3)               # (m,  10)

    return a1, z2, a2_bias, z3, a3


# ---------------------------------------------------------------------------
# Cost function + backpropagation (core of the module)
# ---------------------------------------------------------------------------

_EPS = 1e-15  # log-clipping threshold


def nn_cost_function(nn_params, input_layer_size, hidden_layer_size,
                     num_labels, X, y, lambda_):
    r"""Neural network cost and gradient via forward + backpropagation.

    **Forward pass** computes activations and the regularised
    cross-entropy cost.  **Backward pass** applies the chain rule to
    compute gradients w.r.t. every weight.

    The bias terms (first column of each Theta) are excluded from
    regularisation.

    Parameters
    ----------
    nn_params : ndarray of shape (total_params,)
        Unrolled parameter vector.
    input_layer_size : int
    hidden_layer_size : int
    num_labels : int
    X : ndarray of shape (m, input_size)
        Raw feature matrix.
    y : ndarray of shape (m,) or (m, 1)
        Integer labels in :math:`\{1, \dots, K\}`.
    lambda_ : float
        L2 regularisation strength.

    Returns
    -------
    J : float
        Scalar cost.
    grad : ndarray of shape (total_params,)
        Unrolled gradient vector.
    """
    # ---- reshape parameters -----------------------------------------------
    Theta1, Theta2 = roll_parameters(
        nn_params, input_layer_size, hidden_layer_size, num_labels
    )
    m = X.shape[0]

    # ---- forward propagation ----------------------------------------------
    a1, z2, a2_bias, z3, a3 = forward_propagation(Theta1, Theta2, X)
    Y = one_hot_encode(y, num_labels)        # (m, 10)

    # ---- cost -------------------------------------------------------------
    # Clip a3 away from 0/1 to avoid log(0)
    h = np.clip(a3, _EPS, 1 - _EPS)
    unreg_cost = -(1 / m) * np.sum(Y * np.log(h) + (1 - Y) * np.log(1 - h))

    # L2 penalty (exclude bias column 0 from both Thetas)
    reg_term = (lambda_ / (2 * m)) * (
        np.sum(Theta1[:, 1:] ** 2) + np.sum(Theta2[:, 1:] ** 2)
    )
    J = unreg_cost + reg_term

    # ---- backpropagation --------------------------------------------------
    # Output layer error
    delta3 = a3 - Y                                      # (m, 10)

    # Hidden layer error: backprop through Theta2 (skip bias column)
    delta2 = (delta3 @ Theta2[:, 1:]) * sigmoid_gradient(z2)  # (m, 25)

    # Accumulate gradients
    Theta2_grad = (1 / m) * (delta3.T @ a2_bias)         # (10, 26)
    Theta1_grad = (1 / m) * (delta2.T @ a1)              # (25, 401)

    # ---- regularise gradients (exclude bias column) -----------------------
    Theta2_grad_reg = Theta2_grad.copy()
    Theta1_grad_reg = Theta1_grad.copy()
    Theta2_grad_reg[:, 1:] += (lambda_ / m) * Theta2[:, 1:]
    Theta1_grad_reg[:, 1:] += (lambda_ / m) * Theta1[:, 1:]

    # ---- unroll gradient --------------------------------------------------
    grad = unroll_parameters(Theta1_grad_reg, Theta2_grad_reg)

    return J, grad


# ---------------------------------------------------------------------------
# Gradient checking
# ---------------------------------------------------------------------------

def compute_numerical_gradient(cost_func, params, epsilon=1e-4):
    """Approximate the gradient via symmetric finite differences.

    .. math::
        \\frac{\\partial J}{\\partial \\theta_j} \\approx
        \\frac{J(\\theta + \\epsilon e_j)
              - J(\\theta - \\epsilon e_j)}{2\\epsilon}

    This is used **only for debugging** — it is too slow for training.

    Parameters
    ----------
    cost_func : callable
        Function ``cost_func(p)`` returning a scalar cost.
    params : ndarray of shape (n,)
        Point at which to evaluate the gradient.
    epsilon : float
        Perturbation size (default 1e-4).

    Returns
    -------
    ndarray of shape (n,)
        Approximate gradient.
    """
    n = len(params)
    numgrad = np.zeros(n)
    params = params.copy()

    for i in range(n):
        old = params[i]

        params[i] = old + epsilon
        J_plus = cost_func(params)

        params[i] = old - epsilon
        J_minus = cost_func(params)

        numgrad[i] = (J_plus - J_minus) / (2 * epsilon)
        params[i] = old

    return numgrad


def check_nn_gradients(lambda_=0.0):
    r"""Verify the backpropagation gradients against numerical gradients.

    Creates a small network (3→5→3) with synthetic data so the check
    runs quickly.  Prints the relative difference between analytical
    and numerical gradients — values below ``1e-9`` indicate a correct
    backpropagation implementation.

    .. note::

       Gradient checking is a **debugging** tool.  It should be turned
       off before training because numerical gradients are far too slow.

    Parameters
    ----------
    lambda_ : float
        Regularisation strength for the test.

    Returns
    -------
    diff : float
        Relative difference between analytical and numerical gradients.
    """
    rng = np.random.default_rng(42)

    input_size = 3
    hidden_size = 5
    num_labels = 3
    m = 5

    Theta1 = random_initialize_weights(input_size + 1, hidden_size, 0.12)
    Theta2 = random_initialize_weights(hidden_size + 1, num_labels, 0.12)

    # Degenerate Theta1 and Theta2 a bit to expose bugs
    Theta1 = rng.normal(0, 1, (hidden_size, input_size + 1))
    Theta2 = rng.normal(0, 1, (num_labels, hidden_size + 1))

    X_small = rng.normal(0, 1, (m, input_size))
    y_small = np.array([1, 2, 3, 1, 2])

    nn_params = unroll_parameters(Theta1, Theta2)

    # Analytical gradient
    _, grad = nn_cost_function(
        nn_params, input_size, hidden_size, num_labels,
        X_small, y_small, lambda_,
    )

    # Numerical gradient
    def cost_wrapper(p):
        return nn_cost_function(
            p, input_size, hidden_size, num_labels,
            X_small, y_small, lambda_,
        )[0]

    numgrad = compute_numerical_gradient(cost_wrapper, nn_params)

    # Relative difference
    diff = (np.linalg.norm(numgrad - grad)
            / np.linalg.norm(numgrad + grad))

    print(f"Gradient check λ={lambda_:.1f}:  "
          f"analytical grad norm = {np.linalg.norm(grad):.6f},  "
          f"numerical grad norm = {np.linalg.norm(numgrad):.6f},  "
          f"relative diff = {diff:.2e}")

    return diff


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict(Theta1, Theta2, X):
    r"""Classify samples using the trained network.

    Parameters
    ----------
    Theta1 : ndarray of shape (hidden_size, input_size + 1)
    Theta2 : ndarray of shape (num_labels, hidden_size + 1)
    X : ndarray of shape (m, input_size)
        Raw feature matrix.

    Returns
    -------
    ndarray of shape (m, 1)
        Predicted integer labels :math:`\in \{1, \dots, K\}`.
    """
    *_, a3 = forward_propagation(Theta1, Theta2, X)
    preds = np.argmax(a3, axis=1) + 1
    return preds.reshape(-1, 1)


# ---------------------------------------------------------------------------
# Training wrapper
# ---------------------------------------------------------------------------

def train_neural_network(X, y, input_layer_size, hidden_layer_size,
                         num_labels, lambda_=0.0, maxiter=400, method="TNC"):
    """Train a two-layer neural network via ``scipy.optimize.minimize``.

    Parameters
    ----------
    X : ndarray of shape (m, input_size)
        Raw feature matrix.
    y : ndarray of shape (m,) or (m, 1)
        Integer labels.
    input_layer_size, hidden_layer_size, num_labels : int
        Network architecture.
    lambda_ : float
        L2 regularisation strength.
    maxiter : int
        Maximum function evaluations for the optimiser.
    method : str
        Optimisation method (``"TNC"``, ``"L-BFGS-B"``, etc.).

    Returns
    -------
    Theta1, Theta2 : ndarray
        Trained weight matrices.
    result : OptimizeResult
        The full result object from ``scipy.optimize.minimize``.
    """
    Theta1_init = random_initialize_weights(
        input_layer_size + 1, hidden_layer_size, epsilon_init=0.12
    )
    Theta2_init = random_initialize_weights(
        hidden_layer_size + 1, num_labels, epsilon_init=0.12
    )
    nn_params_init = unroll_parameters(Theta1_init, Theta2_init)

    result = minimize(
        fun=lambda p: nn_cost_function(
            p, input_layer_size, hidden_layer_size, num_labels,
            X, y, lambda_,
        )[0],
        x0=nn_params_init,
        jac=lambda p: nn_cost_function(
            p, input_layer_size, hidden_layer_size, num_labels,
            X, y, lambda_,
        )[1],
        method=method,
        options={"maxfun": maxiter, "disp": True},
    )

    Theta1, Theta2 = roll_parameters(
        result.x, input_layer_size, hidden_layer_size, num_labels
    )

    return Theta1, Theta2, result
