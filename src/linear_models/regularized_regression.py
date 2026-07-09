r"""Regularised linear regression, learning curves, and validation curves.

This module provides the tools for diagnosing bias and variance in
linear models: polynomial feature expansion, regularised cost/gradient,
learning curves (error vs. training-set size), and validation curves
(error vs. regularisation strength).

All optimisation uses ``scipy.optimize.minimize``; the cost, gradient,
and curve computations are hand-written NumPy.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

from .linear_regression import _ensure_2d, add_intercept, feature_normalize


# ---------------------------------------------------------------------------
# Regularised cost and gradient
# ---------------------------------------------------------------------------

def linear_reg_cost_function(theta, X, y, lambda_):
    r"""Regularised mean squared error cost and its gradient.

    .. math::
        J(\theta) = \frac{1}{2m} \|X\theta - y\|^2
        + \frac{\lambda}{2m} \sum_{j=1}^{d-1} \theta_j^2

    The bias term :math:`\theta_0` (index 0) is **not** regularised.

    Parameters
    ----------
    theta : ndarray of shape (d,) or (d, 1)
        Parameter vector.
    X : ndarray of shape (m, d)
        Feature matrix (must include intercept column).
    y : ndarray of shape (m,) or (m, 1)
        Target values.
    lambda_ : float
        Regularisation strength (non-negative).

    Returns
    -------
    J : float
        Scalar cost.
    grad : ndarray of shape (d, 1)
        Gradient vector.
    """
    y = _ensure_2d(y)
    theta = _ensure_2d(theta)

    m = len(y)
    errors = X @ theta - y

    # Cost
    J_unreg = (1 / (2 * m)) * np.sum(errors ** 2)
    J_reg = (lambda_ / (2 * m)) * np.sum(theta[1:] ** 2)
    J = float(J_unreg + J_reg)

    # Gradient
    grad = (1 / m) * (X.T @ errors)
    grad[1:] += (lambda_ / m) * theta[1:]

    return J, grad


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_linear_regression(X, y, lambda_=0.0, method="TNC", maxiter=200):
    """Fit a regularised linear regression model.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must include intercept column).
    y : ndarray of shape (m,) or (m, 1)
        Target values.
    lambda_ : float
        L2 regularisation strength.
    method : str
        Optimisation method for ``scipy.optimize.minimize``.
    maxiter : int
        Max function evaluations.

    Returns
    -------
    theta : ndarray of shape (d, 1)
        Learned parameters.
    """
    y_arr = np.asarray(y).flatten()
    initial_theta = np.zeros(X.shape[1])

    result = minimize(
        fun=lambda t: linear_reg_cost_function(t, X, y_arr, lambda_)[0],
        x0=initial_theta,
        jac=lambda t: linear_reg_cost_function(t, X, y_arr, lambda_)[1].flatten(),
        method=method,
        options={"maxfun": maxiter, "disp": False},
    )
    return result.x.reshape(-1, 1)


# ---------------------------------------------------------------------------
# Polynomial features
# ---------------------------------------------------------------------------

def poly_features(X, p):
    r"""Expand a 1-D feature vector into polynomial features up to degree *p*.

    Given :math:`x \in \mathbb{R}^m`, returns:

    .. math::
        X_{\text{poly}} = [x, x^2, x^3, \dots, x^p]

    of shape :math:`(m, p)`.  The output does **not** include a bias
    column — call ``add_intercept`` afterwards.

    Parameters
    ----------
    X : ndarray of shape (m,) or (m, 1)
        Original feature vector.
    p : int
        Maximum polynomial degree.

    Returns
    -------
    ndarray of shape (m, p)
    """
    X = np.asarray(X).flatten()
    return np.column_stack([X ** d for d in range(1, p + 1)])


# ---------------------------------------------------------------------------
# Learning curve
# ---------------------------------------------------------------------------

def learning_curve(X, y, X_val, y_val, lambda_=0.0, method="TNC"):
    r"""Compute training and cross-validation errors as a function of
    training-set size.

    For each training-set size, the model is retrained from scratch
    and evaluated on both the training subset and the full validation
    set.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Training feature matrix (must include intercept column).
    y : ndarray of shape (m,) or (m, 1)
        Training targets.
    X_val : ndarray of shape (m_val, d)
        Validation feature matrix.
    y_val : ndarray of shape (m_val,) or (m_val, 1)
        Validation targets.
    lambda_ : float
        Regularisation strength.
    method : str
        Optimisation method.

    Returns
    -------
    error_train : ndarray of shape (m,)
        Training error for each training-set size.
    error_val : ndarray of shape (m,)
        Cross-validation error for each training-set size.
    """
    y = np.asarray(y).flatten()
    y_val = np.asarray(y_val).flatten()
    m = X.shape[0]

    error_train = np.zeros(m)
    error_val = np.zeros(m)

    for i in range(m):
        # Train on the first i+1 examples
        theta_i = train_linear_regression(
            X[: i + 1], y[: i + 1], lambda_=lambda_, method=method
        )

        # Training error (on the subset used for training)
        preds_train = X[: i + 1] @ theta_i
        error_train[i] = (1 / (2 * (i + 1))
                          * np.sum((preds_train.flatten() - y[: i + 1]) ** 2))

        # Validation error (on the full validation set)
        preds_val = X_val @ theta_i
        error_val[i] = (1 / (2 * len(y_val))
                        * np.sum((preds_val.flatten() - y_val) ** 2))

    return error_train, error_val


# ---------------------------------------------------------------------------
# Validation curve (error vs. λ)
# ---------------------------------------------------------------------------

def validation_curve(X, y, X_val, y_val, lambda_values=None, method="TNC"):
    r"""Compute training and validation errors for a range of λ values.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Training feature matrix (with intercept).
    y : ndarray of shape (m,) or (m, 1)
        Training targets.
    X_val : ndarray of shape (m_val, d)
        Validation feature matrix.
    y_val : ndarray of shape (m_val,) or (m_val, 1)
        Validation targets.
    lambda_values : list of float or None
        Values to test.  If ``None``, a default logarithmic grid is used.
    method : str
        Optimisation method.

    Returns
    -------
    lambda_values : ndarray
    error_train : ndarray
    error_val : ndarray
    """
    if lambda_values is None:
        lambda_values = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]

    y = np.asarray(y).flatten()
    y_val = np.asarray(y_val).flatten()
    m = len(y)
    m_val = len(y_val)

    error_train = np.zeros(len(lambda_values))
    error_val = np.zeros(len(lambda_values))

    for i, lam in enumerate(lambda_values):
        theta_i = train_linear_regression(X, y, lambda_=lam, method=method)

        preds_train = X @ theta_i
        error_train[i] = (1 / (2 * m)
                          * np.sum((preds_train.flatten() - y) ** 2))

        preds_val = X_val @ theta_i
        error_val[i] = (1 / (2 * m_val)
                        * np.sum((preds_val.flatten() - y_val) ** 2))

    return np.array(lambda_values), error_train, error_val


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict(X, theta):
    """Make predictions.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must include intercept).
    theta : ndarray of shape (d,) or (d, 1)

    Returns
    -------
    ndarray of shape (m, 1)
    """
    theta = _ensure_2d(theta)
    return X @ theta


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_fit(min_x, max_x, mu, sigma, theta, p, save_path=None, ax=None,
             xlabel="x", ylabel="y", title=None):
    """Plot a polynomial fit curve over a range of x values.

    This reconstructs the polynomial feature pipeline (feature expansion
    → normalisation → intercept → prediction) on a dense grid so the
    fitted curve appears smooth.

    Parameters
    ----------
    min_x, max_x : float
        Range of x values for the curve.
    mu, sigma : ndarray of shape (p,)
        Mean and std of the polynomial features (from training data).
    theta : ndarray of shape (p + 1, 1)
        Learned parameters (intercept + p polynomial weights).
    p : int
        Polynomial degree.
    save_path : str or None
    ax : matplotlib Axes or None
    xlabel, ylabel : str
    title : str or None
    """
    if ax is None:
        _, ax = plt.subplots()

    x_curve = np.linspace(min_x - 10, max_x + 10, 200)
    X_poly = poly_features(x_curve, p)
    X_poly_norm = (X_poly - mu) / sigma
    X_poly_norm_aug = add_intercept(X_poly_norm)
    y_curve = X_poly_norm_aug @ theta

    ax.plot(x_curve, y_curve, "--", linewidth=2, label=f"Polynomial fit (p={p})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend()

    if save_path is not None:
        ax.figure.savefig(save_path)
