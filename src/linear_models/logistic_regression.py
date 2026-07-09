"""Logistic regression implemented from scratch with NumPy and SciPy.

This module provides the building blocks of binary logistic regression:
sigmoid activation, cross-entropy cost, gradient computation, L2
regularisation, polynomial feature mapping, and decision boundary
visualisation.

Parameter optimisation is delegated to `scipy.optimize.minimize`; all
cost and gradient functions are hand-written NumPy.
"""

import warnings

import numpy as np
from scipy.optimize import minimize

# Re-use the add_intercept helper from the linear regression module
from .linear_regression import add_intercept, _ensure_2d

_EPS = 1e-15           # small constant for log-clipping
_SIGMOID_CLIP = 500     # |z| beyond this is clamped; exp(710) overflows float64
_GRID_RES = 100         # default grid resolution for decision-boundary contour


# ---------------------------------------------------------------------------
# Core mathematics
# ---------------------------------------------------------------------------

def sigmoid(z):
    r"""Compute the logistic (sigmoid) function element-wise.

    .. math::
        \sigma(z) = \frac{{1}}{{1 + e^{{-z}}}}

    The input is clipped to [{clip}, {clip}] before exponentiation for
    numerical stability (``exp(710)`` overflows float64).

    Parameters
    ----------
    z : ndarray or scalar
        Input value(s).

    Returns
    -------
    ndarray or scalar
        Sigmoid of the input, same shape as *z*.
    """.format(clip=_SIGMOID_CLIP)
    z = np.clip(np.asarray(z, dtype=float), -_SIGMOID_CLIP, _SIGMOID_CLIP)
    return 1 / (1 + np.exp(-z))


def compute_cost(theta, X, y):
    """Cross-entropy (log-loss) cost for binary logistic regression.

    .. math::
        J(\\theta) = -\\frac{1}{m} \\sum_{i=1}^{m}
        \\left[
            y^{(i)} \\log h_\\theta(x^{(i)})
            + (1 - y^{(i)}) \\log (1 - h_\\theta(x^{(i)}))
        \\right]

    where :math:`h_\\theta(x) = \\sigma(X\\theta)`.

    Parameters
    ----------
    theta : ndarray of shape (d,) or (d, 1)
        Parameter vector.
    X : ndarray of shape (m, d)
        Feature matrix (must include the intercept column).
    y : ndarray of shape (m,) or (m, 1)
        Binary target labels (0 or 1).

    Returns
    -------
    float
        Scalar cost.
    """
    y = _ensure_2d(y)
    theta = _ensure_2d(theta)

    m = len(y)
    h = sigmoid(X @ theta)
    # Clip predictions away from 0 and 1 to avoid log(0)
    h = np.clip(h, _EPS, 1 - _EPS)

    cost = -(1 / m) * (y.T @ np.log(h) + (1 - y).T @ np.log(1 - h))
    return cost.item()


def compute_gradient(theta, X, y):
    """Gradient of the cross-entropy cost w.r.t. theta.

    .. math::
        \\nabla_\\theta J = \\frac{1}{m} X^T (h_\\theta(X) - y)

    Parameters
    ----------
    theta : ndarray of shape (d,) or (d, 1)
        Parameter vector.
    X : ndarray of shape (m, d)
        Feature matrix (must include intercept).
    y : ndarray of shape (m,) or (m, 1)
        Binary target labels.

    Returns
    -------
    ndarray of shape (d, 1)
        Gradient vector.
    """
    y = _ensure_2d(y)
    theta = _ensure_2d(theta)

    m = len(y)
    h = sigmoid(X @ theta)
    grad = (1 / m) * (X.T @ (h - y))
    return grad


# ---------------------------------------------------------------------------
# Regularised variants (L2 / Ridge penalty)
# ---------------------------------------------------------------------------

def compute_regularized_cost(theta, X, y, lambda_):
    """Cross-entropy cost with L2 regularisation.

    .. math::
        J(\\theta) = J_{\\text{unreg}}(\\theta)
        + \\frac{\\lambda}{2m} \\sum_{j=1}^{d} \\theta_j^2

    The bias term :math:`\\theta_0` is **not** regularised.

    Parameters
    ----------
    theta : ndarray of shape (d,) or (d, 1)
    X : ndarray of shape (m, d)
    y : ndarray of shape (m,) or (m, 1)
    lambda_ : float
        Regularisation strength (non-negative).

    Returns
    -------
    float
        Regularised cost.
    """
    theta = _ensure_2d(theta)

    m = len(y)
    unreg_cost = compute_cost(theta, X, y)
    reg_term = (lambda_ / (2 * m)) * np.sum(theta[1:] ** 2)

    return unreg_cost + reg_term


def compute_regularized_gradient(theta, X, y, lambda_):
    """Gradient of the regularised cross-entropy cost.

    .. math::
        \\nabla J = \\frac{1}{m} X^T (h - y)
        + \\frac{\\lambda}{m}
        \\begin{bmatrix} 0 \\\\ \\theta_{1:} \\end{bmatrix}

    Parameters
    ----------
    theta : ndarray of shape (d,) or (d, 1)
    X : ndarray of shape (m, d)
    y : ndarray of shape (m,) or (m, 1)
    lambda_ : float
        Regularisation strength.

    Returns
    -------
    ndarray of shape (d, 1)
        Regularised gradient.
    """
    theta = _ensure_2d(theta)

    m = len(y)
    grad = compute_gradient(theta, X, y)

    # Regularise all parameters except the bias (index 0)
    grad[1:] += (lambda_ / m) * theta[1:]

    return grad


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def map_feature(X, degree=6):
    """Generate polynomial features up to a given degree.

    Given a design matrix :math:`X \\in \\mathbb{R}^{m \\times d}`, this
    returns a matrix whose columns are all monomials
    :math:`\\prod_{k=1}^{d} x_k^{e_k}` with
    :math:`\\sum_{k=1}^{d} e_k \\le \\text{degree}`.

    For backward compatibility, if *X* is 1-D it is treated as a
    single-feature dataset (d = 1).

    The output includes a constant column (ones), so calling
    ``add_intercept`` afterwards is unnecessary.

    Parameters
    ----------
    X : ndarray of shape (m, d) or (m,)
        Feature matrix.  1-D input is reshaped to (m, 1).
    degree : int
        Maximum total degree (default 6).

    Returns
    -------
    ndarray of shape (m, n_cols)
        Polynomial feature matrix, where
        :math:`n_{\\text{cols}} = \\binom{\\text{degree}+d}{d}`.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    m, d = X.shape

    # Build the list of exponent tuples:
    #   {(e1, ..., ed) : sum(e_k) <= degree, e_k >= 0}
    # Traverse by total degree so the order is deterministic.
    exponents = []
    for total in range(degree + 1):
        exponents.extend(_combinations_with_replacement_fixed_sum(d, total))

    n_cols = len(exponents)
    out = np.ones((m, n_cols))

    for col_idx, exp in enumerate(exponents):
        col = np.ones(m)
        for feat_idx, power in enumerate(exp):
            if power > 0:
                col = col * (X[:, feat_idx] ** power)
        out[:, col_idx] = col

    return out


def _combinations_with_replacement_fixed_sum(n_vars, total):
    """Return all tuples of length *n_vars* with non-negative ints summing to *total*."""
    if n_vars == 1:
        return [(total,)]
    result = []
    for first in range(total + 1):
        for rest in _combinations_with_replacement_fixed_sum(n_vars - 1, total - first):
            result.append((first,) + rest)
    return result


def normalize_polynomial_features(mapped, mu=None, sigma=None):
    """Normalise polynomial-mapped features, skipping the bias column.

    When called with only *mapped* (first use), computes per-column
    mean and std on columns 1: and applies z-score normalisation.
    Returns the normalised matrix, mu, sigma.

    When called with *mu* and *sigma* (subsequent uses), applies the
    previously-computed statistics.  This allows the same
    transformation to be reused on a grid when plotting.

    Parameters
    ----------
    mapped : ndarray of shape (m, d)
        Polynomial feature matrix (output of ``map_feature``).
    mu : ndarray of shape (d-1,) or None
        Pre-computed means.  If None, computed from *mapped*.
    sigma : ndarray of shape (d-1,) or None
        Pre-computed standard deviations.  If None, computed from *mapped*.

    Returns
    -------
    mapped_norm : ndarray of shape (m, d)
        Normalised feature matrix (bias column left unchanged).
    mu : ndarray of shape (d-1,)
        Means used for normalisation.
    sigma : ndarray of shape (d-1,)
        Standard deviations used for normalisation.
    """
    mapped = np.asarray(mapped, dtype=float)
    if mu is None:
        mu = mapped[:, 1:].mean(axis=0)
    if sigma is None:
        sigma = mapped[:, 1:].std(axis=0, ddof=0)
        # Guard against division by zero for constant features
        sigma[sigma == 0] = 1.0

    mapped[:, 1:] = (mapped[:, 1:] - mu) / sigma
    return mapped, mu, sigma


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def predict_proba(X, theta):
    r"""Compute class-1 probabilities via the sigmoid.

    .. math::
        P(y = 1 \mid x; \theta) = \sigma(X\theta)

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must include intercept column).
    theta : ndarray of shape (d,) or (d, 1)
        Parameter vector.

    Returns
    -------
    ndarray of shape (m, 1)
        Probabilities in (0, 1).
    """
    theta = _ensure_2d(theta)
    return sigmoid(X @ theta)


def predict(X, theta, threshold=0.5):
    r"""Predict binary class labels.

    .. math::
        \hat{y}^{(i)} =
        \begin{cases}
            1 & \text{if } \sigma(\theta^T x^{(i)}) \ge t \\
            0 & \text{otherwise}
        \end{cases}

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must include intercept column).
    theta : ndarray of shape (d,) or (d, 1)
        Parameter vector.
    threshold : float
        Decision threshold (default 0.5).

    Returns
    -------
    ndarray of shape (m, 1)
        Predicted labels (0 or 1).
    """
    probs = predict_proba(X, theta)
    return (probs >= threshold).astype(int)

def _cost_and_grad(theta_flat, X, y, lambda_):
    """Compute both cost and gradient in a single pass.

    The sigmoid of ``X @ theta`` is evaluated once and shared between
    the cost and gradient, avoiding redundant computation when
    ``scipy.optimize.minimize`` needs both values at the same point.

    Parameters
    ----------
    theta_flat : ndarray of shape (d,)
        Parameter vector (flat, as required by the optimiser).
    X : ndarray of shape (m, d)
    y : ndarray of shape (m, 1)
    lambda_ : float

    Returns
    -------
    cost : float
    grad : ndarray of shape (d,)
    """
    theta = theta_flat.reshape(-1, 1)
    m = len(y)
    h = sigmoid(X @ theta)

    # --- cost ---------------------------------------------------------------
    h_clipped = np.clip(h, _EPS, 1 - _EPS)
    cost = -(1 / m) * (y.T @ np.log(h_clipped)
                       + (1 - y).T @ np.log(1 - h_clipped))
    if lambda_ > 0:
        cost += (lambda_ / (2 * m)) * np.sum(theta[1:] ** 2)
    cost = cost.item()

    # --- gradient -----------------------------------------------------------
    grad = (1 / m) * (X.T @ (h - y))
    if lambda_ > 0:
        grad[1:] += (lambda_ / m) * theta[1:]

    return cost, grad.flatten()


def train_logistic_regression(X, y, lambda_=0.0, maxiter=1000, method="TNC"):
    """Fit a logistic regression model via ``scipy.optimize.minimize``.

    Uses the truncated Newton (TNC) method by default.  The cost and
    gradient are computed by the hand-written NumPy functions above.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must include intercept column).
    y : ndarray of shape (m,) or (m, 1)
        Binary target labels.
    lambda_ : float
        L2 regularisation strength (default 0 = unregularised).
    maxiter : int
        Maximum function evaluations (default 1000).
    method : str
        Optimisation method passed to ``scipy.optimize.minimize``
        (default ``"TNC"``).  Other useful choices include
        ``"L-BFGS-B"``, ``"CG"``, and ``"Newton-CG"``.

    Returns
    -------
    theta : ndarray of shape (d, 1)
        Learned parameter vector.
    """
    X = _ensure_2d(X)
    y = _ensure_2d(y)

    initial_theta = np.zeros((X.shape[1], 1))

    result = minimize(
        fun=lambda t: _cost_and_grad(t, X, y, lambda_),
        x0=initial_theta.flatten(),
        jac=True,
        method=method,
        options={"maxfun": maxiter, "disp": False},
    )

    if not result.success:
        warnings.warn(f"Optimiser may not have converged. {result.message}")

    return result.x.reshape(-1, 1)


# ---------------------------------------------------------------------------
# Visualisation helper
# ---------------------------------------------------------------------------

def plot_decision_boundary(theta, X, y, degree=None, mu=None, sigma=None,
                           ax=None, title=None, xlabel="Feature 1",
                           ylabel="Feature 2", grid_resolution=None,
                           pos_color="k", neg_color="y",
                           boundary_color="b"):
    """Plot a dataset and the logistic regression decision boundary.

    Works for both linear boundaries (``degree=None``) and polynomial
    boundaries (``degree`` specified, ``mu`` / ``sigma`` for feature
    normalisation of the mapped features).  Both cases use a single
    grid-sampling + contour code path; when *degree* is None a degree-1
    polynomial mapping is used, which is equivalent to a linear boundary.

    Parameters
    ----------
    theta : ndarray of shape (d, 1)
        Learned parameters.
    X : ndarray of shape (m, 2)
        **Original** two-feature data (before augmentation).
    y : ndarray of shape (m,) or (m, 1)
        Binary labels.
    degree : int or None
        If int, the polynomial degree for ``map_feature``.
        ``None`` (default) draws a linear boundary via ``degree=1``.
    mu, sigma : ndarray or None
        Mean and std used to normalise the mapped features via
        ``normalize_polynomial_features``.  Required when
        ``degree`` is not None and the model was trained with
        normalised mapped features.
    ax : matplotlib Axes or None
        Axes to draw on; created if None.
    title : str or None
        Plot title.
    xlabel, ylabel : str
        Axis labels.
    grid_resolution : int or None
        Number of points along each axis for the contour grid
        (default 100).
    pos_color, neg_color : str
        Colours for the positive / negative scatter markers.
    boundary_color : str
        Colour for the decision boundary contour.

    Returns
    -------
    ax : matplotlib Axes
    """
    import matplotlib.pyplot as plt

    y = _ensure_2d(y).flatten()
    if grid_resolution is None:
        grid_resolution = _GRID_RES

    if ax is None:
        _, ax = plt.subplots()

    # --- scatter the data -------------------------------------------------
    pos = (y == 1)
    neg = (y == 0)
    ax.scatter(X[pos, 0], X[pos, 1], marker="+", c=pos_color,
               s=60, linewidth=1.5, label="y = 1")
    ax.scatter(X[neg, 0], X[neg, 1], marker="o", c=neg_color,
               s=40, edgecolors="k", linewidth=0.5, label="y = 0")

    # --- decision boundary ------------------------------------------------
    x1_min, x1_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    x2_min, x2_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    # Use a single contour-based code path for both linear and polynomial.
    use_degree = 1 if degree is None else degree

    u = np.linspace(x1_min, x1_max, grid_resolution)
    v = np.linspace(x2_min, x2_max, grid_resolution)
    U, V = np.meshgrid(u, v)
    grid_points = np.column_stack([U.ravel(), V.ravel()])
    grid_mapped = map_feature(grid_points, use_degree)

    # Normalise mapped features if statistics are provided
    if mu is not None and sigma is not None:
        grid_mapped, _, _ = normalize_polynomial_features(
            grid_mapped, mu=mu, sigma=sigma,
        )
    elif degree is not None:
        warnings.warn(
            "plot_decision_boundary: degree is set but mu/sigma are "
            "None. The grid features will NOT be normalised, which "
            "produces an incorrect boundary if the model was trained "
            "with normalised mapped features. Pass the mu and sigma "
            "that were used during training.",
            UserWarning,
        )

    z = sigmoid(grid_mapped @ theta).reshape(U.shape)
    ax.contour(U, V, z, levels=[0.5], colors=boundary_color, linewidths=2)

    ax.set_xlim(x1_min, x1_max)
    ax.set_ylim(x2_min, x2_max)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(loc="best")

    return ax
