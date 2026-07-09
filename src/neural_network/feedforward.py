"""Feedforward neural network (forward propagation) from scratch.

This module implements the forward pass of a two-layer neural network
(one hidden layer + output layer) using only NumPy.  The pre-trained
weights are loaded from a ``.mat`` file; backpropagation and training
are covered in Module 04.

Architecture::

    Input (400)  →  Hidden (25, sigmoid)  →  Output (10, sigmoid)
"""

import numpy as np

# Re-use sigmoid from logistic_regression for consistency
from linear_models.logistic_regression import sigmoid


def add_intercept(X):
    """Prepend a column of ones to the feature matrix.

    This is a local copy of the same-named function in
    ``linear_models.linear_regression``; it is duplicated here so
    the feedforward module is self-contained.

    Parameters
    ----------
    X : ndarray of shape (m, d)
        Feature matrix without bias column.

    Returns
    -------
    ndarray of shape (m, d + 1)
        Feature matrix with a leading column of ones.
    """
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    m = X.shape[0]
    return np.column_stack([np.ones(m), X])


def forward_propagation(Theta1, Theta2, X):
    """Perform one forward pass through a two-layer neural network.

    .. math::

        a^{(1)} &= [1 \\;\\; X]                     \\\\
        z^{(2)} &= a^{(1)} \\Theta_1^T              \\\\
        a^{(2)} &= [1 \\;\\; \\sigma(z^{(2)})]      \\\\
        z^{(3)} &= a^{(2)} \\Theta_2^T              \\\\
        a^{(3)} &= \\sigma(z^{(3)})

    where :math:`\\sigma` is the sigmoid function.

    Parameters
    ----------
    Theta1 : ndarray of shape (hidden_size, input_size + 1)
        Weights from input layer to hidden layer.  The extra column
        accounts for the bias unit in the input layer.
    Theta2 : ndarray of shape (num_labels, hidden_size + 1)
        Weights from hidden layer to output layer.  The extra column
        accounts for the bias unit in the hidden layer.
    X : ndarray of shape (m, input_size)
        Raw feature matrix (without intercept column).  Each row is a
        training example (e.g. 400 grayscale pixel intensities).

    Returns
    -------
    a3 : ndarray of shape (m, num_labels)
        Output activations (probabilities for each class).
    """
    # Layer 1: add bias → hidden
    a1 = add_intercept(X)                     # (m, 401)
    z2 = a1 @ Theta1.T                        # (m, 25)
    a2 = sigmoid(z2)                          # (m, 25)

    # Layer 2: add bias → output
    a2 = add_intercept(a2)                    # (m, 26)
    z3 = a2 @ Theta2.T                        # (m, num_labels)
    a3 = sigmoid(z3)                          # (m, num_labels)

    return a3


def predict_neural_network(Theta1, Theta2, X):
    """Classify samples using forward propagation.

    The predicted class is the output unit with the largest activation,
    mapped back to 1‑based labels (label 10 represents digit 0).

    Parameters
    ----------
    Theta1, Theta2 : ndarray
        Trained weight matrices (see :func:`forward_propagation`).
    X : ndarray of shape (m, input_size)
        Raw feature matrix.

    Returns
    -------
    ndarray of shape (m, 1)
        Predicted integer labels in :math:`\\{1, \\dots, 10\\}`.
    """
    a3 = forward_propagation(Theta1, Theta2, X)   # (m, 10)
    # argmax along axis 1 + 1 for 1-indexed labels
    preds = np.argmax(a3, axis=1) + 1
    return preds.reshape(-1, 1)
