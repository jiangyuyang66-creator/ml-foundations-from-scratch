"""Linear regression implemented from scratch with NumPy.

This module provides the building blocks of linear regression:
ordinary least squares via gradient descent and the normal equation,
feature normalization, and prediction.

All functions are implemented with explicit matrix operations so that
an undergraduate reader can follow every step from the mathematical
formulation to the numerical code.
"""

import warnings

import numpy as np


def add_intercept(X):
    """Prepend a column of ones to the feature matrix for the bias term.

    Given a design matrix X of shape (m, d), this returns a new matrix
    of shape (m, d + 1) whose first column is all ones.  This allows
    the linear model to learn an intercept (bias) term theta_0.

    .. warning::

       Do **not** call this on the output of :func:`map_feature` (from
       ``logistic_regression``) -- that function already includes a
       bias column.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix.  If X is 1-D it is reshaped to (m, 1).

    Returns
    -------
    ndarray of shape (m, d + 1)
        Feature matrix with a leading column of ones.
    """
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    m = X.shape[0]

    # Guard against double-intercept bugs: if the first column already
    # looks like an intercept column, warn the caller.  Only trigger when
    # there are at least 2 rows, so a single-row array whose feature
    # happens to equal 1 does not produce a false positive.
    if m > 1 and X.shape[1] >= 1 and np.allclose(X[:, 0], 1.0):
        warnings.warn(
            "add_intercept: the first column of X is already all ones. "
            "This likely means add_intercept was called on output that "
            "already contains an intercept column (e.g. from map_feature). "
            "Double intercepts create a rank-deficient design matrix.",
            UserWarning,
        )

    return np.column_stack([np.ones(m), X])


def _ensure_2d(arr):
    """Reshape a 1-D array to a column vector ``(m, 1)`` if necessary.

    Parameters
    ----------
    arr : ndarray
        Input array.  If already 2-D it is returned unchanged.

    Returns
    -------
    ndarray
        ``arr`` reshaped to ``(m, 1)`` if it was 1-D, otherwise unchanged.
    """
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    return arr


def compute_cost(X, y, theta):
    """Compute the mean squared error (MSE) cost.

    .. math::
        J(\\theta) = \\frac{1}{2m} \\sum_{i=1}^{m}
        \\left( h_\\theta(x^{(i)}) - y^{(i)} \\right)^2

    where :math:`h_\\theta(x) = X\\theta`.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must already include the intercept column).
    y : ndarray of shape (m, 1) or (m,)
        Target values.  Automatically reshaped to (m, 1) if 1-D.
    theta : ndarray of shape (d, 1) or (d,)
        Parameter vector.  Automatically reshaped to (d, 1) if 1-D.

    Returns
    -------
    float
        The scalar MSE cost.
    """
    y = _ensure_2d(y)
    theta = _ensure_2d(theta)

    m = len(y)
    errors = X @ theta - y
    return ((1 / (2 * m)) * (errors.T @ errors)).item()


def gradient_descent(X, y, theta, alpha, num_iters):
    """Minimise the MSE cost using batch gradient descent.

    The update rule at each iteration is:

    .. math::
        \\theta := \\theta - \\frac{\\alpha}{m} X^T (X\\theta - y)

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must include the intercept column).
    y : ndarray of shape (m, 1) or (m,)
        Target values.
    theta : ndarray of shape (d, 1) or (d,)
        Initial parameter vector.
    alpha : float
        Learning rate.
    num_iters : int
        Number of gradient descent iterations.

    Returns
    -------
    theta : ndarray of shape (d, 1)
        Optimised parameter vector.
    J_history : ndarray of shape (num_iters,)
        Cost at each iteration, for convergence diagnostics.
    """
    y = _ensure_2d(y)
    theta = _ensure_2d(theta)

    m = len(y)
    J_history = np.zeros(num_iters)

    for i in range(num_iters):
        errors = X @ theta - y
        gradient = (1 / m) * (X.T @ errors)
        theta = theta - alpha * gradient
        J_history[i] = (1 / (2 * m)) * np.sum(errors ** 2)

    return theta, J_history


def feature_normalize(X):
    """Normalise features to zero mean and unit variance (z-score).

    For each feature column j:

    .. math::
        x_j^{(i)} := \\frac{x_j^{(i)} - \\mu_j}{\\sigma_j}

    where :math:`\\mu_j` is the mean and :math:`\\sigma_j` the
    population standard deviation of column j.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (without the intercept column).

    Returns
    -------
    X_norm : ndarray of shape (m, d)
        Normalised feature matrix.
    mu : ndarray of shape (d,)
        Mean of each original feature.
    sigma : ndarray of shape (d,)
        Standard deviation of each original feature.
    """
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    mu = X.mean(axis=0)
    sigma = X.std(axis=0, ddof=0)

    # Guard against division by zero for constant features
    sigma[sigma == 0] = 1.0

    X_norm = (X - mu) / sigma
    return X_norm, mu, sigma


def normal_equation(X, y):
    """Solve for theta via the normal equation (closed-form).

    .. math::
        \\theta = (X^T X)^{-1} X^T y

    This gives the exact minimiser of the MSE cost in one step.
    No feature normalisation or iteration is required, but the
    matrix inversion costs :math:`O(d^3)`.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must include the intercept column).
    y : ndarray of shape (m, 1) or (m,)
        Target values.

    Returns
    -------
    theta : ndarray of shape (d, 1)
        Optimal parameter vector.
    """
    y = _ensure_2d(y)

    return np.linalg.solve(X.T @ X, X.T @ y)


def predict(X, theta):
    """Make predictions using the linear model.

    .. math::
        \\hat{y} = X\\theta

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must include the intercept column).
    theta : ndarray of shape (d, 1) or (d,)
        Parameter vector.

    Returns
    -------
    ndarray of shape (m, 1)
        Predicted values.
    """
    theta = _ensure_2d(theta)
    return X @ theta
