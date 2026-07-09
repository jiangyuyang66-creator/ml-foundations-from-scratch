# 05 — Regularised Regression & Bias-Variance

**Module status:** ✅ Complete &nbsp;|&nbsp; **Date:** 2026-07-09

---

## Learning Objective

Diagnose model performance using learning curves and validation curves;
understand the bias-variance trade-off through regularised polynomial
regression.  Build the tools to answer "why is my model performing
poorly?" and "what should I do about it?"

---

## Mathematical Formulation

### Regularised linear regression

$$
J(\theta) = \frac{1}{2m} \|X\theta - y\|^2
           + \frac{\lambda}{2m} \sum_{j=1}^{d} \theta_j^2
$$

$$
\nabla_\theta J = \frac{1}{m} X^T (X\theta - y)
                 + \frac{\lambda}{m} \begin{bmatrix} 0 \\ \theta_{1:} \end{bmatrix}
$$

Bias term θ₀ is excluded from regularisation.

### Polynomial features

For a 1-D feature vector x and degree p:

$$
X_{\text{poly}} = [x, x^2, \dots, x^p] \in \mathbb{R}^{m \times p}
$$

After expansion, features are normalised to zero mean / unit variance
before adding the intercept column.

### Learning curve

For each training-set size i = 1, …, m:
1. Train on examples 1:i
2. Compute training error on examples 1:i
3. Compute validation error on the full validation set

### Validation curve

For each λ in a logarithmic grid:
1. Train on the full training set with that λ
2. Compute error on training set
3. Compute error on validation set

---

## Core Implementation (`src/linear_models/regularized_regression.py`)

| Function | Purpose |
|---|---|
| `linear_reg_cost_function(theta, X, y, λ)` | Regularised MSE cost + gradient |
| `train_linear_regression(X, y, λ)` | Training via `scipy.optimize.minimize` |
| `learning_curve(X, y, X_val, y_val, λ)` | Error vs. training-set size |
| `poly_features(X, p)` | Expand to degree-p polynomial |
| `validation_curve(X, y, X_val, y_val, λs)` | Error vs. regularisation strength |
| `plot_fit(min_x, max_x, μ, σ, θ, p)` | Plot polynomial fit curve |

---

## Experiments

### Dataset

Dam water-flow data (`ex5data1.mat`): 12 training, 21 validation,
21 test examples.  Single feature (water level change) predicting
water outflow.

### Key results

| Analysis | Finding |
|---|---|
| **Linear model (p=1)** | High bias — cannot capture non-linear trend |
| **Polynomial model (p=8, λ=0)** | High variance — wiggly curve, perfect on train, poor on CV |
| **Optimal λ (from validation curve)** | λ ≈ 3 (minimises CV error) |
| **Test error at optimal λ** | Reported in notebook |

### Diagnostic rules

| Pattern | Diagnosis | Prescription |
|---|---|---|
| Both curves high, small gap | High bias | More features / complexity |
| Train low, CV high, large gap | High variance | Regularisation or more data |

### Figures (7 total)

| Figure | Content |
|---|---|
| `ex5_dataset.png` | Training / validation / test data |
| `linear_fit_bias_variance.png` | Linear model — clear underfit |
| `learning_curve_linear_regression.png` | High bias diagnosis |
| `polynomial_fit.png` | Degree-8 polynomial, λ=0 — overfitting |
| `learning_curve_polynomial.png` | High variance diagnosis |
| `polynomial_fit_lambda_{0,1,100}.png` | Regularisation comparison |
| `validation_curve.png` | Selecting optimal λ |

---

## Research Preparation Notes

### Diagnostic thinking
"Low accuracy" is not a diagnosis — it is a symptom.  Learning curves
and validation curves transform symptoms into diagnoses (high bias,
high variance) and diagnoses into prescriptions (more features, more
regularisation, more data).  This structured approach to model
improvement is the hallmark of a trained ML practitioner, not a
framework user.

### Experimental design
The three-way split (train / validation / test) is not arbitrary.
Training data fits parameters.  Validation data selects
hyper-parameters.  Test data evaluates the final model — touched
exactly once.  Violating this separation (e.g., using test data to
pick λ) produces overly optimistic performance estimates and is one
of the most common errors in applied ML papers.

### Bias-variance as a unifying framework
Bias and variance are not just about linear regression.  The same
concepts govern neural network architecture design (wider/deeper →
lower bias, more regularisation → lower variance), ensemble methods
(bagging reduces variance, boosting reduces bias), and kernel methods
(kernel width controls the bias-variance trade-off).  Understanding
it in the simplest setting (polynomial regression) builds the
intuition for every subsequent model.

### Closing the loop
This module concludes the five core modules of *ML Foundations from
Scratch*.  Together they cover the complete ML workflow: model
formulation (01), probabilistic classification (02), multi-layer
representations (03), gradient-based learning (04), and model
diagnosis (05).  Each was built from scratch with NumPy, verified
with tests, and documented for future reference.

---

## Files

| File | Purpose |
|---|---|
| `src/linear_models/regularized_regression.py` | Regularised regression + diagnostic curves |
| `notebooks/05_bias_variance.ipynb` | Experiments + 7 figures |
| `docs/05_bias_variance.md` | This document |
| `tests/test_regularized_regression.py` | 14 unit tests |

---

*Part of the [ML Foundations from Scratch](../README.md) project.*
