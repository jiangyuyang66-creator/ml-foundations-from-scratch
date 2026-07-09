# 03 — Multi-class Classification & Feedforward Neural Network

**Module status:** ✅ Complete &nbsp;|&nbsp; **Date:** 2026-07-09

---

## Learning Objective

Extend binary logistic regression to multi-class classification using
one-vs-all, then implement forward propagation for a two-layer
feedforward neural network.  Understand matrix dimension flow through
multiple layers, the role of hidden units as learned feature detectors,
and the practice of error analysis on misclassified examples.

---

## Mathematical Formulation

### One-vs-all logistic regression

For a *K*-class problem, train *K* independent binary classifiers.
The *k*-th classifier uses labels:

$$
y_k^{(i)} = \begin{cases}
1 & \text{if } y^{(i)} = k \\
0 & \text{otherwise}
\end{cases}
$$

Each classifier learns a parameter vector $\theta^{(k)} \in \mathbb{R}^{d}$.
At prediction time:

$$
\hat{y} = \arg\max_k \; \sigma\big(\theta^{(k)\,T} x\big)
$$

All $\theta^{(k)}$ are stacked row-wise into `all_theta` of shape
$(K, d)$.  The prediction `predict_proba(X, all_theta.T)` yields an
$(m, K)$ matrix of probabilities; `argmax` along axis 1 (plus 1 for
1‑based indexing) produces the final labels.

### Feedforward neural network architecture

```
Input (400)  →  Hidden (25, sigmoid)  →  Output (10, sigmoid)
```

For a single example $x \in \mathbb{R}^{400}$:

$$
\begin{aligned}
a^{(1)} &= [1 \;\; x]                       & (1 \times 401) \\
z^{(2)} &= a^{(1)} \Theta_1^T                & (1 \times  25) \\
a^{(2)} &= [1 \;\; \sigma(z^{(2)})]        & (1 \times  26) \\
z^{(3)} &= a^{(2)} \Theta_2^T                & (1 \times  10) \\
a^{(3)} &= \sigma(z^{(3)})                   & (1 \times  10)
\end{aligned}
$$

Vectorisation turns this into a single matrix expression for the full
batch of $m$ examples:

```python
a1 = add_intercept(X)           # (m, 401)
a2 = add_intercept(sigmoid(a1 @ Theta1.T))  # (m, 26)
a3 = sigmoid(a2 @ Theta2.T)     # (m, 10)
```

### Matrix dimension flow

| Layer | Variable | Shape | Meaning |
|---|---|---|---|
| Input | $a^{(1)}$ | $(m, 401)$ | Raw pixels (400) + bias (1) |
| Hidden (pre) | $z^{(2)}$ | $(m, 25)$ | $a^{(1)} \Theta_1^T$ |
| Hidden (post) | $a^{(2)}$ | $(m, 26)$ | $\sigma(z^{(2)})$ + bias |
| Output (pre) | $z^{(3)}$ | $(m, 10)$ | $a^{(2)} \Theta_2^T$ |
| Output (post) | $a^{(3)}$ | $(m, 10)$ | $\sigma(z^{(3)})$ — class probabilities |

---

## Core Implementation

### `src/linear_models/multiclass_logistic_regression.py`

| Function | Purpose | Key detail |
|---|---|---|
| `one_vs_all(X, y, K, λ)` | Train K binary classifiers | Delegates to `train_logistic_regression` for each class |
| `predict_one_vs_all(all_theta, X)` | Predict via argmax | Uses `predict_proba(X, all_theta.T)` for vectorised scoring |
| `compute_multiclass_accuracy(y_true, y_pred)` | Accuracy | `np.mean(y_true == y_pred)` |

### `src/neural_network/feedforward.py`

| Function | Purpose | Key detail |
|---|---|---|
| `forward_propagation(Θ1, Θ2, X)` | Full forward pass | Returns $(m, 10)$ activation matrix |
| `predict_neural_network(Θ1, Θ2, X)` | Classify | `argmax(a3, axis=1) + 1` |
| `add_intercept(X)` | Prepend bias column | Duplicated for module self-containment |

### `src/utils/visualization.py`

| Function | Purpose |
|---|---|
| `display_digit_grid(X, ...)` | Grid of random digit images |
| `plot_misclassified_digits(X, y_true, y_pred, ...)` | Show errors with true/pred labels |

---

## Experiments

### Dataset

5,000 handwritten digits (0–9) from `ex3data1.mat`.  Each is a 20×20
greyscale image flattened to a 400‑dimensional vector.  Label `10`
represents the digit `0`.

### One-vs-all logistic regression

- 10 binary classifiers, each with 401 parameters (400 pixels + bias).
- Regularisation: $\lambda = 0.1$.
- Optimisation: `scipy.optimize.minimize` (TNC) per classifier.

### Feedforward neural network

- Pre-trained weights from `ex3weights.mat`.
- Architecture: 400 → 25 (sigmoid) → 10 (sigmoid).
- 10,235 total parameters (25×401 + 10×26).

### Key results

| Method | Training Accuracy |
|---|---|
| One-vs-all logistic regression | ~94–95% |
| Feedforward neural network | ~97–98% |

The neural network outperforms one-vs-all because the hidden layer
learns 25 non-linear feature detectors that transform the raw pixels
into a richer representation.  The logistic regression sees only
linear combinations of pixels.

### Figures

- `figures/digit_samples.png` — 100 random handwritten digits.
- `figures/misclassified_digits.png` — examples the neural network got wrong.

---

## Research Preparation Notes

### Reduction as a problem-solving strategy
One-vs-all is an instance of a powerful research pattern: reduce a
hard problem to several easier ones.  Multi-class → K binary problems.
The same pattern appears in error-correcting output codes, hierarchical
classification, and multi-label learning.  Recognising when a problem
decomposes — and when it does not — is a meta-skill that pays dividends
across research domains.

### Dimensional reasoning
Tracking the shape of every matrix through a multi-layer computation
is not optional — it is *the* debugging technique for neural networks.
A single shape mismatch (`(m, 401) @ (25, 400)` instead of
`(m, 401) @ (25, 401).T`) produces an inscrutable error or, worse,
silently wrong results.  This module forces the habit of annotating
every variable with its expected shape.

### Error analysis as a research practice
Accuracy is a summary statistic.  Error analysis — looking at
individual mistakes, forming hypotheses about *why* they occur
(ambiguous handwriting, unusual stroke width, digit similarity) —
is what separates a paper that reports a number from a paper that
advances understanding.  Module 05 will formalise this with learning
curves and bias-variance decomposition.

### From forward to backward
This module implements only the forward pass.  Module 04 adds
backpropagation — the algorithm that computes gradients through the
same matrix dimensions, enabling the network to *learn* its weights
rather than relying on pre-trained ones.  Understanding the forward
pass first, in isolation, makes backpropagation far easier to grasp.

---

## Files

| File | Purpose |
|---|---|
| `src/linear_models/multiclass_logistic_regression.py` | One-vs-all training + prediction |
| `src/neural_network/feedforward.py` | Forward propagation implementation |
| `src/utils/visualization.py` | Digit grid display + misclassification plot |
| `notebooks/03_multiclass_and_feedforward_nn.ipynb` | Experiments + visualisation |
| `docs/03_multiclass_and_feedforward_nn.md` | This document |
| `tests/test_multiclass_and_feedforward.py` | 16 unit tests |
| `figures/digit_samples.png` | 100 random digits |
| `figures/misclassified_digits.png` | Misclassified examples |

---

## Next Module

[04 — Neural Network Backpropagation](04_backpropagation.md) — computing
gradients through the network to train weights from scratch.

---

*Part of the [ML Foundations from Scratch](../README.md) project.*
