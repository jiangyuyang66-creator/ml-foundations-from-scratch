"""One-vs-all multi-class logistic regression from scratch.

Extends binary logistic regression to *K*-class classification by
training *K* independent binary classifiers, each distinguishing
one class from all others.  Prediction picks the class whose
classifier outputs the highest probability.

All binary solvers delegate to :func:`train_logistic_regression`
(in ``logistic_regression.py``).
"""

import numpy as np

from .logistic_regression import (
    train_logistic_regression,
    predict_proba,
)


def one_vs_all(X, y, num_labels, lambda_=0.1, maxiter=1000, method="TNC"):
    """Train *num_labels* binary logistic regression classifiers.

    For each label :math:`k \\in \\{1, \\dots, K\\}`, a binary
    classifier is trained with :math:`y^{(i)} = 1` when the true
    label equals *k* and :math:`0` otherwise.  The learned parameter
    vectors are stacked row-wise into ``all_theta``.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix (must include the intercept column).
    y : ndarray of shape (m,) or (m, 1)
        Integer labels in :math:`\\{1, \\dots, K\\}` (label 10
        represents digit 0 in the digit-recognition dataset).
    num_labels : int
        Number of classes *K*.
    lambda_ : float
        L2 regularisation strength (default 0.1).
    maxiter : int
        Passed through to the binary solver.
    method : str
        Optimisation method passed to ``scipy.optimize.minimize``.

    Returns
    -------
    all_theta : ndarray of shape (K, d)
        Row *k* holds :math:`\\theta^{(k)}` for the *k*-th binary
        classifier.
    """
    if y.ndim == 1:
        y = y.reshape(-1, 1)

    m, d = X.shape           # m samples, d features (incl. intercept)
    all_theta = np.zeros((num_labels, d))

    for k in range(1, num_labels + 1):
        y_binary = (y.flatten() == k).astype(int)
        theta_k = train_logistic_regression(
            X, y_binary, lambda_=lambda_, maxiter=maxiter, method=method
        )
        all_theta[k - 1, :] = theta_k.flatten()

    return all_theta


def predict_one_vs_all(all_theta, X):
    """Predict class labels using the one-vs-all classifiers.

    For each sample, the predicted class is

    .. math::
        \\hat{y}^{(i)} = \\arg\\max_k \\; \\sigma\\big(
            \\theta^{(k)\\,T} x^{(i)} \\big)

    Parameters
    ----------
    all_theta : ndarray of shape (K, d)
        Trained parameters from :func:`one_vs_all`.
    X : ndarray of shape (m, d)
        Feature matrix (must include intercept column).

    Returns
    -------
    ndarray of shape (m, 1)
        Predicted labels :math:`\\in \\{1, \\dots, K\\}`.
    """
    probs = predict_proba(X, all_theta.T)   # (m, K)
    # probs has shape (m, K); argmax over axis 1, then +1 for 1-indexed
    preds = np.argmax(probs, axis=1) + 1
    return preds.reshape(-1, 1)


def compute_multiclass_accuracy(y_true, y_pred):
    """Fraction of correctly classified samples.

    Parameters
    ----------
    y_true : ndarray of shape (m,) or (m, 1)
        Ground-truth integer labels.
    y_pred : ndarray of shape (m,) or (m, 1)
        Predicted integer labels.

    Returns
    -------
    float
        Accuracy in [0, 1].
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return np.mean(y_true == y_pred)
