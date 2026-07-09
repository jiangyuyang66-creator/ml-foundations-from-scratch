"""Visualisation helpers for the digit-recognition dataset.

Each sample is a 20×20 greyscale image flattened into a 400‑element
row vector.  These helpers reconstruct and display those images.
"""

import os

import matplotlib.pyplot as plt
import numpy as np


def _select_indices(n_total, num_examples):
    """Return a random permutation of indices, trimmed to *num_examples*."""
    if num_examples is None or num_examples > n_total:
        num_examples = n_total
    rng = np.random.default_rng(seed=42)
    return rng.permutation(n_total)[:num_examples]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def display_digit_grid(X, example_width=20, num_examples=100, save_path=None):
    """Display a grid of digit images.

    Parameters
    ----------
    X : ndarray of shape (m, 400)
        Raw feature matrix.  Each row is a flattened 20×20 image.
    example_width : int
        Width (and height) of each square digit image in pixels.
    num_examples : int or None
        How many examples to show (default 100).  ``None`` shows all.
    save_path : str or None
        If given, the figure is saved to this path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    m = X.shape[0]
    idx = _select_indices(m, num_examples)
    n_display = len(idx)

    # Arrange into a roughly square grid
    n_cols = int(np.ceil(np.sqrt(n_display)))
    n_rows = int(np.ceil(n_display / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(1.5 * n_cols, 1.5 * n_rows),
        subplot_kw={"xticks": [], "yticks": []},
    )
    # Always iterate over a flat array of axes
    axes_flat = np.atleast_1d(axes).flatten()

    for i, sample_idx in enumerate(idx):
        img = X[sample_idx, :].reshape(example_width, example_width, order="F")
        axes_flat[i].imshow(img, cmap="gray", vmin=-1, vmax=1)

    # Hide unused subplot slots
    for j in range(n_display, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(f"Random Sample of {n_display} Handwritten Digits", fontsize=14)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path)

    return fig


def plot_misclassified_digits(
    X, y_true, y_pred, example_width=20, max_examples=25, save_path=None
):
    """Show examples where the model's prediction disagreed with the label.

    Parameters
    ----------
    X : ndarray of shape (m, 400)
        Raw feature matrix.
    y_true : ndarray of shape (m,) or (m, 1)
        Ground-truth labels (integers).
    y_pred : ndarray of shape (m,) or (m, 1)
        Predicted labels (integers).
    example_width : int
        Width of each digit image (default 20).
    max_examples : int or None
        Maximum number of misclassified examples to display.
    save_path : str or None
        If given, the figure is saved to this path.

    Returns
    -------
    matplotlib.figure.Figure or None
        Returns the figure, or ``None`` if there are no errors to show.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    wrong_idx = np.where(y_true != y_pred)[0]
    n_wrong = len(wrong_idx)

    if n_wrong == 0:
        print("No misclassified examples — perfect classification!")
        return None

    if max_examples is not None and n_wrong > max_examples:
        rng = np.random.default_rng(seed=42)
        wrong_idx = rng.choice(wrong_idx, size=max_examples, replace=False)
        n_wrong = len(wrong_idx)

    n_cols = min(5, n_wrong)
    n_rows = int(np.ceil(n_wrong / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(1.8 * n_cols, 1.8 * n_rows),
        subplot_kw={"xticks": [], "yticks": []},
    )
    axes_flat = np.atleast_1d(axes).flatten()

    for i, idx in enumerate(wrong_idx):
        img = X[idx, :].reshape(example_width, example_width, order="F")
        axes_flat[i].imshow(img, cmap="gray", vmin=-1, vmax=1)
        axes_flat[i].set_title(
            f"True: {y_true[idx]}  Pred: {y_pred[idx]}", fontsize=9
        )

    for j in range(n_wrong, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        f"Misclassified Digits ({n_wrong} examples)", fontsize=14
    )
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path)

    return fig
