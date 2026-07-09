# ML Foundations from Scratch

**A ground-up implementation of classic machine learning algorithms — built
with NumPy, understood from first principles, and presented as a research
portfolio.**

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![NumPy](https://img.shields.io/badge/NumPy-✓-013243.svg)](https://numpy.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Motivation

Modern ML frameworks make it easy to call `model.fit()` — and just as easy
to forget **why** it works.  This project is my answer to that problem.

I built every algorithm in this repository from scratch using NumPy, SciPy,
Matplotlib, and Pandas.  No `sklearn.linear_model`.  No `sklearn.ensemble`.
No black boxes.  Each module starts from the mathematics, works through the
numerical implementation, and ends with reproducible experiments.

**What this project is:**
- A self-contained, from-scratch ML implementation portfolio.
- Study notes that connect mathematical derivations to running code.
- Evidence that I can read a textbook chapter and turn it into working,
  documented software — a core skill for any research lab.

**What this project is not:**
- A collection of copied course answers.
- A user-facing ML library.
- Production-optimized code (clarity beats speed here).

---

## Why This Matters for Research Preparation

Graduate research in machine learning — especially in application domains
like **communications and signal processing** — requires more than calling
high-level APIs.  It demands:

- **Mathematical fluency**: deriving gradients, understanding convexity,
  diagnosing convergence.
- **Implementation confidence**: translating equations into vectorized
  NumPy without framework hand-holding.
- **Experimental rigor**: designing reproducible benchmarks, interpreting
  learning curves, debugging numerical issues.
- **Communication**: presenting results clearly in LaTeX, figures, and
  structured notebooks.

This repository is the evidence that I have built those skills from the
ground up.

---

## Module Overview

| # | Module | Core Concepts | Status |
|---|---|---|---|
| 01 | **Linear Regression** | OLS, normal equation, gradient descent, feature scaling, cost surfaces | ✅ Complete |
| 02 | **Logistic Regression** | Sigmoid, cross-entropy, MLE, decision boundaries, L2 regularization | ✅ Complete |
| 03 | **Multi-class Classification & Feedforward NN** | One-vs-all, forward propagation, hidden layers, universal approximation | ✅ Complete |
| 04 | **Neural Network Backpropagation** | Chain rule, gradient checking, parameter learning, loss curves | ✅ Complete |
| 05 | **Regularized Regression & Bias-Variance** | Polynomial regression, Ridge, learning curves, bias-variance trade-off | ✅ Complete |

Each module includes:
- A **learning notes document** in `docs/` with full mathematical context.
- A **NumPy implementation** in `src/` with clean, documented code.
- A **Jupyter notebook** in `notebooks/` with experiments and visualizations.
- **Generated figures** saved to `figures/`.

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the detailed per-module plan.

---

## Completed Modules

### 01 — Linear Regression ✅

**Objective:** Implement ordinary least squares from scratch — gradient
descent, the normal equation, and feature normalisation — using only NumPy.

**Implemented functions** (`src/linear_models/linear_regression.py`):

| Function | Role |
|---|---|
| `add_intercept(X)` | Prepend bias column |
| `compute_cost(X, y, theta)` | MSE cost |
| `gradient_descent(X, y, theta, α, iters)` | Batch GD with cost history |
| `feature_normalize(X)` | Z-score normalisation |
| `normal_equation(X, y)` | Closed-form solution |
| `predict(X, theta)` | Prediction |

**Generated figures:**
- `figures/linear_regression_fit.png` — scatter + fitted line
- `figures/cost_curve.png` — cost vs. iteration
- `figures/learning_rate_comparison.png` — four learning rates overlaid

**Key learning points:**
- Why feature normalisation is essential when features have different scales.
- How the learning rate controls convergence speed and stability.
- Trade-off between gradient descent ($O(d)$ per step, iterative) and the
  normal equation ($O(d^3)$, one-shot).
- The importance of verifying against a closed-form baseline.

**Files:**
[`src/linear_models/linear_regression.py`](src/linear_models/linear_regression.py) ·
[`notebooks/01_linear_regression.ipynb`](notebooks/01_linear_regression.ipynb) ·
[`docs/01_linear_regression.md`](docs/01_linear_regression.md) ·
[`tests/test_linear_regression.py`](tests/test_linear_regression.py)

### 02 — Logistic Regression ✅

**Objective:** Extend linear models to binary classification — sigmoid
activation, cross-entropy cost, L2 regularisation, and polynomial feature
mapping — using NumPy and SciPy.

**Implemented functions** (`src/linear_models/logistic_regression.py`):

| Function | Role |
|---|---|
| `sigmoid(z)` | Logistic activation with numerical clipping |
| `compute_cost(theta, X, y)` | Cross-entropy loss |
| `compute_gradient(theta, X, y)` | Gradient of cross-entropy |
| `compute_regularized_cost(theta, X, y, λ)` | L2-regularised cost (bias excluded) |
| `compute_regularized_gradient(theta, X, y, λ)` | L2-regularised gradient |
| `map_feature(X, degree)` | Polynomial feature expansion |
| `predict(X, theta)` | Binary prediction at threshold 0.5 |
| `train_logistic_regression(X, y, λ)` | Training via `scipy.optimize.minimize` |
| `plot_decision_boundary(theta, X, y, …)` | Linear & polynomial boundary plots |

**Generated figures:**
- `figures/logistic_regression_boundary.png` — linear decision boundary
- `figures/regularized_logistic_regression_boundary.png` — non-linear boundary (λ = 1)
- `figures/regularized_logistic_lambda_comparison.png` — four λ values compared

**Key learning points:**
- Why cross-entropy (not MSE) is the correct loss for classification.
- How the sigmoid provides a probabilistic interpretation.
- How polynomial feature mapping enables non-linear boundaries.
- How L2 regularisation controls the bias-variance trade-off — visible
  directly in the decision boundary.

**Files:**
[`src/linear_models/logistic_regression.py`](src/linear_models/logistic_regression.py) ·
[`notebooks/02_logistic_regression.ipynb`](notebooks/02_logistic_regression.ipynb) ·
[`docs/02_logistic_regression.md`](docs/02_logistic_regression.md) ·
[`tests/test_logistic_regression.py`](tests/test_logistic_regression.py)

### 03 — Multi-class Classification & Feedforward Neural Network ✅

**Objective:** Extend binary classification to multi-class via one-vs-all,
then implement forward propagation for a two-layer neural network — all
with NumPy.

**Implemented functions:**

| Module | Functions |
|---|---|
| `multiclass_logistic_regression.py` | `one_vs_all`, `predict_one_vs_all`, `compute_multiclass_accuracy` |
| `feedforward.py` | `forward_propagation`, `predict_neural_network` |
| `visualization.py` | `display_digit_grid`, `plot_misclassified_digits` |

**Generated figures:**
- `figures/digit_samples.png` — 100 random handwritten digits
- `figures/misclassified_digits.png` — misclassified examples with true/pred labels

**Key learning points:**
- How one-vs-all reduces a K-class problem to K binary problems.
- Matrix dimension flow through a multi-layer network (400→25→10).
- Hidden units as learned feature detectors — transforming raw pixels into a richer representation.
- Error analysis: looking at *what* the model gets wrong, not just accuracy.

**Files:**
[`src/linear_models/multiclass_logistic_regression.py`](src/linear_models/multiclass_logistic_regression.py) ·
[`src/neural_network/feedforward.py`](src/neural_network/feedforward.py) ·
[`src/utils/visualization.py`](src/utils/visualization.py) ·
[`notebooks/03_multiclass_and_feedforward_nn.ipynb`](notebooks/03_multiclass_and_feedforward_nn.ipynb) ·
[`docs/03_multiclass_and_feedforward_nn.md`](docs/03_multiclass_and_feedforward_nn.md) ·
[`tests/test_multiclass_and_feedforward.py`](tests/test_multiclass_and_feedforward.py)

### 04 — Neural Network Backpropagation ✅

**Objective:** Implement backpropagation — the chain-rule algorithm that
computes gradients through a multi-layer network — and use it to train a
two-layer neural network from scratch.

**Implemented functions** (`src/neural_network/backpropagation.py`):

| Function | Role |
|---|---|
| `sigmoid_gradient(z)` | σ'(z) = σ(z)(1−σ(z)) |
| `one_hot_encode(y, K)` | 1-of-K label encoding |
| `random_initialize_weights(...)` | Symmetry-breaking init |
| `nn_cost_function(params, ..., λ)` | Forward + backward pass (cost & gradient) |
| `compute_numerical_gradient(f, p)` | Finite-difference gradient (debug) |
| `check_nn_gradients(λ)` | Analytical vs. numerical gradient verification |
| `train_neural_network(X, y, ..., λ)` | Training via `scipy.optimize.minimize` |
| `roll_parameters` / `unroll_parameters` | Reshape between flat vector and Θ matrices |

**Generated figures:**
- `figures/04_misclassified_digits.png` — error analysis after training

**Key learning points:**
- Backpropagation = chain rule applied to a computational graph.
- Gradient checking (relative diff < 1e-9) is the gold-standard verification.
- Bias terms are excluded from L2 regularisation.
- Symmetry breaking via random initialisation is essential.

**Files:**
[`src/neural_network/backpropagation.py`](src/neural_network/backpropagation.py) ·
[`notebooks/04_backpropagation.ipynb`](notebooks/04_backpropagation.ipynb) ·
[`docs/04_backpropagation.md`](docs/04_backpropagation.md) ·
[`tests/test_backpropagation.py`](tests/test_backpropagation.py)

### 05 — Regularised Regression & Bias-Variance ✅

**Objective:** Diagnose model performance with learning curves and
validation curves; understand the bias-variance trade-off through
regularised polynomial regression.

**Implemented functions** (`src/linear_models/regularized_regression.py`):

| Function | Role |
|---|---|
| `linear_reg_cost_function(theta, X, y, λ)` | Regularised MSE cost + gradient |
| `train_linear_regression(X, y, λ)` | Training via `scipy.optimize.minimize` |
| `learning_curve(X, y, X_val, y_val, λ)` | Error vs. training-set size |
| `poly_features(X, p)` | Polynomial expansion to degree p |
| `validation_curve(X, y, X_val, y_val, λs)` | Error vs. regularisation strength |
| `plot_fit(min_x, max_x, μ, σ, θ, p)` | Polynomial fit curve visualisation |

**Generated figures (7):**
`ex5_dataset.png`, `linear_fit_bias_variance.png`,
`learning_curve_linear_regression.png`, `polynomial_fit.png`,
`learning_curve_polynomial.png`,
`polynomial_fit_lambda_{0,1,100}.png`, `validation_curve.png`

**Key learning points:**
- Learning curves diagnose high bias (both curves high, small gap) vs.
  high variance (train low, CV high, large gap).
- Validation curves select optimal hyper-parameters via principled grid search.
- Polynomial features + regularisation = capacity + control.
- Train/validation/test split is essential for honest evaluation.

**Files:**
[`src/linear_models/regularized_regression.py`](src/linear_models/regularized_regression.py) ·
[`notebooks/05_bias_variance.ipynb`](notebooks/05_bias_variance.ipynb) ·
[`docs/05_bias_variance.md`](docs/05_bias_variance.md) ·
[`tests/test_regularized_regression.py`](tests/test_regularized_regression.py)

---

## Repository Structure

```
ml-foundations-from-scratch/
├── README.md                   # You are here
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Project metadata
│
├── src/                        # Reusable library code (NumPy from scratch)
│   ├── linear_models/          # Linear/logistic regression, Ridge
│   ├── neural_network/         # Feedforward NN, backpropagation
│   ├── tree/                   # Decision tree, random forest, AdaBoost
│   ├── svm/                    # SVM with SMO solver
│   ├── clustering/             # K-means, Gaussian mixture models
│   ├── decomposition/          # PCA
│   └── utils/                  # Metrics, data splitting, preprocessing, plots
│
├── notebooks/                  # Jupyter notebooks with math + experiments
├── notebooks_original/         # Reference notebooks (read-only, preserved)
├── docs/                       # Formal learning notes for each module
├── data/                       # Static datasets (.txt, .mat)
├── figures/                    # Generated plots and visualizations
└── tests/                      # Unit tests for src/
```

---

## Getting Started

```bash
# Clone the repository
git clone https://github.com/Yuyang-Jiang/ml-foundations-from-scratch.git
cd ml-foundations-from-scratch

# Install dependencies
pip install -r requirements.txt

# Run tests
python -m pytest tests/ -v

# Launch notebooks
jupyter notebook
```

**Requirements:** Python 3.10+, NumPy, SciPy, Matplotlib, Pandas, Jupyter.

---

## Current Progress

| Module | Code | Notebook | Figures | Tests | Notes |
|---|---|---|---|---|---|
| 01 — Linear Regression | ✅ | ✅ | ✅ | ✅ | ✅ |
| 02 — Logistic Regression | ✅ | ✅ | ✅ | ✅ | ✅ |
| 03 — Multi-class & FFNN | ✅ | ✅ | ✅ | ✅ | ✅ |
| 04 — Backpropagation | ✅ | ✅ | ✅ | ✅ | ✅ |
| 05 — Regularization & Bias-Variance | ✅ | ✅ | ✅ | ✅ | ✅ |

> ⬜ = not started &nbsp;|&nbsp; 🔄 = in progress &nbsp;|&nbsp; ✅ = complete

---

## Future Extension — ML for Communications and Signal Processing

This repository is the **first phase** of a larger research direction.
The five core modules establish the ML fundamentals.  The natural next
step is to apply these techniques to problems in wireless communications:

- **Channel estimation** — using linear regression and regularization
  for pilot-based channel estimation in OFDM systems.
- **Modulation recognition** — logistic regression and neural networks
  for automatic modulation classification (AMC).
- **MIMO detection** — casting symbol detection as a multi-class
  classification problem.
- **Learning-based decoding** — neural belief propagation for LDPC /
  Polar codes.
- **End-to-end learned communication systems** — autoencoder-style
  transmitter-receiver pairs.

These extensions will bridge classical ML and modern communication
research, demonstrating the ability to transfer fundamental knowledge
across domains — a key skill for graduate-level research.

---

## References

- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning.*
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning.*
- Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective.*
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning.*

---

*Maintained by Yuyang Jiang — built from scratch, one algorithm at a time.*
