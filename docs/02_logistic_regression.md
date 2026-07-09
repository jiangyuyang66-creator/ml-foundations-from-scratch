# 02 — Logistic Regression

**Module status:** ✅ Complete &nbsp;|&nbsp; **Date:** 2026-07-09

---

## Learning Objective

Extend linear models from regression to binary classification using the
logistic (sigmoid) function.  Understand maximum likelihood estimation,
cross-entropy loss, L2 regularisation, polynomial feature mapping, and
the bias-variance trade-off as visualised through decision boundaries.

---

## Mathematical Formulation

### Sigmoid function

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

- Maps $\mathbb{R}$ to $(0, 1)$.
- $\sigma(0) = 0.5$, $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.
- Numerically stable by clipping $z$ to $[-500, 500]$ before
  exponentiation (``exp(710)`` overflows float64).

### Hypothesis

$$
h_\theta(x) = \sigma(\theta^T x) = P(y = 1 \mid x; \theta)
$$

After augmentation with an intercept column, $X \in \mathbb{R}^{m \times d}$,
$\theta \in \mathbb{R}^d$.

### Cross-entropy cost

Derived from the Bernoulli log-likelihood $\ell(\theta) = \prod_i h_\theta(x^{(i)})^{y^{(i)}} (1 - h_\theta(x^{(i)}))^{1 - y^{(i)}}$:

$$
J(\theta) = -\frac{1}{m} \sum_{i=1}^{m}
\left[
    y^{(i)} \log h_\theta(x^{(i)})
    + (1 - y^{(i)}) \log (1 - h_\theta(x^{(i)}))
\right]
$$

This cost is **convex** for logistic regression, unlike MSE + sigmoid.
Predictions $h$ are clipped to $[\varepsilon, 1-\varepsilon]$ with
$\varepsilon = 10^{-15}$ to avoid $\log(0)$.

### Gradient

$$
\nabla_\theta J = \frac{1}{m} X^T (h_\theta(X) - y)
$$

The gradient has the **identical functional form** as linear regression.
The only difference is inside $h_\theta$: identity for linear, sigmoid
for logistic.  This elegant parallel is one reason logistic regression
fits naturally after linear regression.

### L2 Regularisation

$$
J_{\text{reg}}(\theta) = J(\theta)
    + \frac{\lambda}{2m} \sum_{j=1}^{d} \theta_j^2
$$

$$
\nabla J_{\text{reg}} = \frac{1}{m} X^T (h - y)
    + \frac{\lambda}{m} \begin{bmatrix} 0 \\ \theta_{1:} \end{bmatrix}
$$

The bias term $\theta_0$ is excluded from the penalty — regularising it
would make the model depend on the origin, which is arbitrary.

### Polynomial feature mapping

For problems where classes are not linearly separable:

$$
\text{map\_feature}(x_1, x_2, d) = \{
    x_1^{p} x_2^{q} \mid p + q \le d \}
$$

For $d = 6$, this yields $C(8, 2) = 28$ features.  The mapped features
(except the bias column) are normalised to zero mean / unit variance
before training — otherwise gradient-based optimisation struggles with
features like $x_1^6$ vs. $x_1$.

### Optimisation

We use `scipy.optimize.minimize` with the TNC (truncated Newton) method.
The cost and gradient are our own NumPy functions; only the optimisation
loop is delegated.

---

## Core Implementation (`src/linear_models/logistic_regression.py`)

| Function | Purpose | Key detail |
|---|---|---|
| `sigmoid(z)` | Logistic activation | Clips input to [-500, 500] for numerical safety |
| `compute_cost(theta, X, y)` | Cross-entropy cost | Clips predictions to avoid $\log(0)$ |
| `compute_gradient(theta, X, y)` | Gradient | Vectorised: `(1/m) Xᵀ(h - y)` |
| `compute_regularized_cost(theta, X, y, λ)` | L2-regularised cost | Excludes $\theta_0$ from penalty |
| `compute_regularized_gradient(theta, X, y, λ)` | Regularised gradient | Adds $(\lambda/m)\theta_{1:}$ |
| `map_feature(x1, x2, degree)` | Polynomial expansion | Returns $C(d+2, 2)$ columns |
| `predict(theta, X, threshold)` | Binary prediction | Threshold at 0.5 (default) |
| `train_logistic_regression(X, y, λ)` | Training wrapper | Calls `scipy.optimize.minimize` |
| `plot_decision_boundary(theta, X, y, …)` | Visualisation | Handles linear and polynomial boundaries |

### Design decisions

- **Numerical stability:** `sigmoid` clips $z$ before `exp`; `compute_cost`
  clips $h$ after sigmoid.  Two layers of defence.
- **Bias excluded from regularisation:** `theta[1:]` is used everywhere;
  this matches textbook conventions and `sklearn`'s behaviour (when
  `fit_intercept=True`).
- **`map_feature` includes a bias column** — the user should not call
  `add_intercept` again.
- **Polynomial normalisation:** only columns `1:` are normalised; the
  bias column (index 0) is left as ones.

---

## Experiments

### Dataset 1 — Linear boundary (ex2data1.txt)

- 100 samples: two exam scores → admission (0/1).
- Unregularised logistic regression, linear features.
- Training accuracy: ~89%.
- Linear decision boundary clearly separates the classes.

**Figure:** `figures/logistic_regression_boundary.png`

### Dataset 2 — Non-linear boundary (ex2data2.txt)

- 118 samples: two microchip test scores → pass/fail.
- Polynomial feature mapping (degree 6, 28 features), then normalised.
- Regularised with $\lambda = 1$.

**Figure:** `figures/regularized_logistic_regression_boundary.png`

### Lambda comparison

| $\lambda$ | Behavior | Accuracy |
|---|---|---|
| 0 | Overfits — complex, wiggly boundary | Highest on train, poor generalisation |
| 1 | Sweet spot — smooth, circular | Good balance |
| 10 | Slightly underfit — too simple | Missing edge cases |
| 100 | Severely underfit — nearly linear | Poor |

**Figure:** `figures/regularized_logistic_lambda_comparison.png`

---

## Research Preparation Notes

### Probabilistic thinking
Logistic regression is our first encounter with a **probabilistic model**
trained via maximum likelihood.  Writing down $P(y \mid x; \theta)$ as a
Bernoulli distribution, forming the log-likelihood, and deriving the
gradient is the template for virtually every supervised learning method
from naive Bayes to deep generative models.

### Feature engineering as a research skill
`map_feature` transforms a 2-D linearly inseparable problem into a
28-D linearly separable one.  This is a microcosm of kernel methods
(SVMs) and the hidden-layer representations learned by neural networks.
Understanding *why* it works — the curse of dimensionality becomes a
blessing when you can regularise — is essential research intuition.

### Regularisation as model selection
Varying $\lambda$ and observing the decision boundary is the simplest
possible demonstration of the bias-variance trade-off.  This module
makes it visual: you can *see* overfitting (wiggly boundary) and
underfitting (nearly linear boundary) in the same 2-D plot.  Later
modules (05) quantify this with learning curves.

### Numerical hygiene
The `log(0)` and `exp(overflow)` issues are real.  Every production ML
codebase has `clip` or `eps` constants scattered through loss functions.
Learning where and why to guard against numerical instability — rather
than cargo-culting `1e-8` — is a mark of maturity.

---

## Files

| File | Purpose |
|---|---|
| `src/linear_models/logistic_regression.py` | Core implementation (9 functions) |
| `notebooks/02_logistic_regression.ipynb` | Experiments + visualisation |
| `docs/02_logistic_regression.md` | This document |
| `tests/test_logistic_regression.py` | 30 unit tests |
| `figures/logistic_regression_boundary.png` | Linear boundary |
| `figures/regularized_logistic_regression_boundary.png` | Non-linear boundary (λ = 1) |
| `figures/regularized_logistic_lambda_comparison.png` | Four λ values compared |

---

## Next Module

[03 — Multi-class Classification & Feedforward Neural Network](03_multiclass_nn.md)
— extending from binary to multi-class with one-vs-all and a shallow
feedforward network.

---

*Part of the [ML Foundations from Scratch](../README.md) project.*
