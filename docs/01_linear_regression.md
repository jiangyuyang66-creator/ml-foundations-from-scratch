# 01 — Linear Regression

**Module status:** ✅ Complete &nbsp;|&nbsp; **Date:** 2026-07-09

---

## Learning Objective

Understand linear regression as the simplest supervised learning model —
ordinary least squares (OLS), the normal equation, and gradient descent
optimisation.  Build intuition for model fitting, cost functions,
convergence diagnostics, and the role of feature scaling.

---

## Mathematical Formulation

### Hypothesis

$$
h_\theta(x) = \theta_0 + \theta_1 x_1 + \cdots + \theta_d x_d = \theta^T x
$$

We prepend a column of ones to the design matrix $X$ so that $\theta_0$
serves as the intercept (bias) term.  After augmentation,
$X \in \mathbb{R}^{m \times (d+1)}$, $\theta \in \mathbb{R}^{d+1}$.

### Cost function (mean squared error)

$$
J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} \left( h_\theta(x^{(i)}) - y^{(i)} \right)^2
          = \frac{1}{2m} (X\theta - y)^T (X\theta - y)
$$

The factor $1/2$ cancels the $2$ from the derivative — a convenience that
does not change the location of the minimum.

### Gradient

$$
\nabla_\theta J = \frac{1}{m} X^T (X\theta - y)
$$

The proof is a two-line matrix derivative: expand the quadratic form, apply
$\frac{\partial}{\partial \theta} (\theta^T A \theta) = 2A\theta$ for
symmetric $A$, and simplify.

### Batch gradient descent

$$
\theta := \theta - \alpha \nabla_\theta J
$$

- $\alpha$: learning rate.
- Batch: we use the **entire** training set to compute each gradient step.
- Convergence is guaranteed for convex $J$ with an appropriately chosen
  $\alpha$ (or a decaying learning rate schedule).

### Normal equation (closed-form)

$$
\theta = (X^T X)^{-1} X^T y
$$

Derived by setting $\nabla_\theta J = 0$ and solving for $\theta$.  This
is the **exact** minimiser — no iteration, no learning rate, no
normalisation required.  Cost: $O(d^3)$ for the matrix inversion.

### Feature normalisation (z-score)

$$
x_j^{(i)} := \frac{x_j^{(i)} - \mu_j}{\sigma_j}
$$

where $\mu_j$ and $\sigma_j$ are the mean and population standard
deviation of feature $j$.  Normalisation makes the cost contours roughly
circular, dramatically accelerating gradient descent.

---

## Core Implementation (`src/linear_models/linear_regression.py`)

Six NumPy functions, each documented with its mathematical formula:

| Function | Purpose | Key detail |
|---|---|---|
| `add_intercept(X)` | Prepend a column of ones | Handles 1-D and 2-D inputs |
| `compute_cost(X, y, theta)` | MSE cost | Auto-reshapes `y` and `theta` to column vectors |
| `gradient_descent(X, y, theta, alpha, num_iters)` | Batch GD | Returns `(theta_opt, J_history)` |
| `feature_normalize(X)` | Z-score normalisation | Guards against division by zero for constant features |
| `normal_equation(X, y)` | Closed-form solution | Uses `np.linalg.inv` |
| `predict(X, theta)` | Predict | Thin wrapper around `X @ theta` |

All functions use vectorised NumPy operations — no Python `for`-loops
over training examples (except the iteration loop in gradient descent).

### Design decisions

- `y` is consistently reshaped to `(m, 1)` inside each function, so the
  caller can pass 1-D arrays without worrying.
- `feature_normalize` uses `ddof=0` (population std) to match the
  convention of the reference dataset.
- `compute_cost` returns a Python `float` (via `.item()`) rather than a
  0-d array, so it can be used transparently in print statements and
  comparisons.

---

## Experiments

### Dataset 1 — Univariate (ex1data1.txt)

- 97 samples: city population → restaurant profit.
- Gradient descent with $\alpha = 0.01$, 1500 iterations.
- Final cost: converges smoothly.

**Figures:**
- `figures/linear_regression_fit.png` — scatter + fitted line.
- `figures/cost_curve.png` — monotonic decrease of $J(\theta)$.
- `figures/learning_rate_comparison.png` — four $\alpha$ values overlaid.

### Dataset 2 — Multivariate (ex1data2.txt)

- 47 samples: (size, bedrooms) → house price.
- Features normalised before gradient descent.
- Prediction for 1650 sqft / 3 bedrooms agrees between gradient descent
  and the normal equation to high precision.

### Key findings

1. **Learning rate matters.** $\alpha = 0.001$ is too slow;
   $\alpha = 0.01$ is near-optimal; $\alpha = 0.03$ is borderline.
2. **Normalisation is essential for multivariate data.** Without it,
   gradient descent would need a tiny $\alpha$ and many more iterations.
3. **GD and normal equation agree** — confirming the implementation is
   correct.
4. **Cost curves are the first diagnostic** — they reveal problems
   (oscillation, divergence, slow convergence) before looking at
   predictions.

---

## Research Preparation Notes

This module is not just an implementation exercise.  It trains several
skills that are directly transferable to graduate-level research:

### Mathematical modelling
Translating a problem statement ("fit a line to data") into a formal
optimisation problem ($\min_\theta J(\theta)$) and deriving the gradient
by hand is the essential first step of any ML research project.  If you
cannot write down the objective and its gradient, you cannot implement
it — and you certainly cannot improve it.

### Vectorised implementation
Writing $\nabla_\theta J$ as `(1/m) * X.T @ (X @ theta - y)` rather
than a nested loop is the difference between code that takes seconds
and code that takes milliseconds.  Vectorisation is not an optimisation
trick — it is the *correct* way to express linear algebra in code, and
it is expected in any research lab.

### Experimental hygiene
We tested against the normal equation (a ground-truth baseline), checked
that cost decreases monotonically, and compared learning rates
systematically.  These habits — verify against a known solution, sanity-check
intermediate quantities, ablate hyper-parameters — prevent silent bugs
that would invalidate research results.

### Reproducibility
Every figure is saved to disk with a descriptive filename.  The notebook
imports from a version-controlled `src/` package rather than defining
functions inline.  A colleague (or a future self) can reproduce every
result by running `pytest` and then stepping through the notebook.

---

## Files

| File | Purpose |
|---|---|
| `src/linear_models/linear_regression.py` | Core implementation (6 functions) |
| `notebooks/01_linear_regression.ipynb` | Experiments + visualisation |
| `docs/01_linear_regression.md` | This document |
| `tests/test_linear_regression.py` | 21 unit tests |
| `figures/linear_regression_fit.png` | Scatter + fitted line |
| `figures/cost_curve.png` | Cost vs. iteration |
| `figures/learning_rate_comparison.png` | Four learning rates |

---

## Next Module

[02 — Logistic Regression](02_logistic_regression.md) — extending linear
models to binary classification with the sigmoid function and cross-entropy
loss.

---

*Part of the [ML Foundations from Scratch](../README.md) project.*
