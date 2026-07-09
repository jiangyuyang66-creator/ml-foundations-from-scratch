"""Shared utilities: metrics, data splitting, preprocessing, plotting.

Each utility is implemented from scratch with NumPy/SciPy — no sklearn
wrappers.  Plot helpers such as ``plot_decision_boundary`` are re-exported
here so every module can access them through a single package.
"""

from linear_models.logistic_regression import plot_decision_boundary  # noqa: F401
from utils.visualization import display_digit_grid, plot_misclassified_digits  # noqa: F401
