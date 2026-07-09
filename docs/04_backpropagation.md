# 04 — Neural Network Backpropagation

**Module status:** ✅ Complete &nbsp;|&nbsp; **Date:** 2026-07-09

---

## Learning Objective

Implement backpropagation — the algorithm that computes gradients through
a multi-layer neural network — and use it to train a two-layer network
on handwritten digits from scratch.  Verify correctness with numerical
gradient checking, then train via `scipy.optimize.minimize`.

---

## Mathematical Formulation

### Architecture

```
Input (400) → Hidden (25, sigmoid) → Output (10, sigmoid)
```

### Forward propagation

For batch of *m* examples:

$$
\begin{aligned}
a^{(1)} &= [\mathbf{1} \;\; X]                         & (m \times 401) \\
z^{(2)} &= a^{(1)} \Theta_1^T                           & (m \times  25) \\
a^{(2)} &= [\mathbf{1} \;\; \sigma(z^{(2)})]           & (m \times  26) \\
z^{(3)} &= a^{(2)} \Theta_2^T                           & (m \times  10) \\
a^{(3)} &= \sigma(z^{(3)})                               & (m \times  10)
\end{aligned}
$$

### Cost (regularised cross-entropy)

$$
J(\Theta) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=1}^{K}
\left[
    y_k^{(i)} \log a_k^{(3)}
    + (1 - y_k^{(i)}) \log (1 - a_k^{(3)})
\right]
+ \frac{\lambda}{2m} \left[
    \sum_{j,k \ge 2} (\Theta_{1,jk})^2
    + \sum_{j,k \ge 2} (\Theta_{2,jk})^2
\right]
$$

Bias weights (column 0 of each Θ) are excluded from regularisation.

### Backpropagation (fully vectorised)

$$
\begin{aligned}
\delta^{(3)} &= a^{(3)} - Y                                    & (m \times 10) \\
\delta^{(2)} &= (\delta^{(3)} \, \Theta_2[:, 1:]) \odot \sigma'(z^{(2)}) & (m \times 25) \\[4pt]
\nabla_{\Theta_2} J &= \frac{1}{m} \, \delta^{(3)\,T} a^{(2)}   & (10 \times 26) \\
\nabla_{\Theta_1} J &= \frac{1}{m} \, \delta^{(2)\,T} a^{(1)}   & (25 \times 401)
\end{aligned}
$$

Regularised gradients: add :math:`\frac{\lambda}{m} \Theta_{:,1:}` to
each gradient, leaving column 0 (bias) untouched.

**Key detail:** :math:`\Theta_2[:, 1:]` in the δ² formula — the bias
column of Θ₂ is skipped because the bias unit in the hidden layer
(always value 1) does not receive error from the output layer.

### Matrix dimension reference

| Variable | Shape | Meaning |
|---|---|---|
| X | (5000, 400) | Raw pixel intensities |
| a¹ | (5000, 401) | Input + bias column of ones |
| z² | (5000, 25) | Hidden layer pre-activation |
| a² | (5000, 26) | Hidden activation + bias column |
| z³ | (5000, 10) | Output pre-activation |
| a³ | (5000, 10) | Output probabilities |
| δ³ | (5000, 10) | Output error: a³ − Y |
| δ² | (5000, 25) | Hidden error (backpropagated) |
| ∇Θ₂ | (10, 26) | Gradient w.r.t. output weights |
| ∇Θ₁ | (25, 401) | Gradient w.r.t. hidden weights |

---

## Core Implementation (`src/neural_network/backpropagation.py`)

| Function | Purpose | Key detail |
|---|---|---|
| `sigmoid_gradient(z)` | σ'(z) = σ(z)(1−σ(z)) | Used in δ² computation |
| `one_hot_encode(y, K)` | Convert labels to 1-of-K | Label 10 → column 9 |
| `random_initialize_weights(L_in, L_out, ε)` | Uniform [−ε, +ε] | Symmetry breaking |
| `unroll_parameters(Θ1, Θ2)` | Flatten to 1‑D | For `scipy.optimize.minimize` |
| `roll_parameters(vec, ...)` | Reshape back to Θ1, Θ2 | Inverse of unroll |
| `forward_propagation(Θ1, Θ2, X)` | Full forward pass | Returns all intermediate values |
| `nn_cost_function(params, ..., λ)` | Cost + gradient | **Does both forward and backward** |
| `compute_numerical_gradient(f, p, ε)` | Symmetric finite differences | Debug only — O(n) cost |
| `check_nn_gradients(λ)` | Analytical vs. numerical | Prints relative diff; < 1e-9 = correct |
| `train_neural_network(X, y, ..., λ)` | Training via `scipy.optimize.minimize` | Wraps `nn_cost_function` |
| `predict(Θ1, Θ2, X)` | Classify | argmax(a³) + 1 |

### Design decisions

- **Log clipping:** `np.clip(a3, 1e-15, 1-1e-15)` before `np.log` prevents
  `log(0)` → `-inf`.
- **Bias exclusion:** regularisation sums over `Theta[:, 1:]`; gradient
  penalty added only to `grad[:, 1:]`.
- **Vectorised backprop:** all *m* examples processed in one matrix
  operation — no Python loops over training examples.
- **Gradient checking on a tiny network** (3→5→3, 5 examples) so it runs
  in milliseconds during tests.

---

## Experiments

### Dataset

Same 5,000 handwritten digits (20×20 pixels → 400 features) as Module 03.
Labels 1–10 (10 = digit 0).

### Gradient checking

| λ | Analytical ‖∇J‖ | Numerical ‖∇J‖ | Relative diff |
|---|---|---|---|
| 0 | ~6.3 | ~6.3 | < 1e-9 |
| 3 | ~4.2 | ~4.2 | < 1e-9 |

Both pass the < 1e-9 threshold — backpropagation is correct.

### Training results

| Metric | Value |
|---|---|
| Architecture | 400 → 25 → 10 |
| Regularisation | λ = 1 |
| Optimiser | TNC (max 400 function evals) |
| Training accuracy | ~95–98% (varies with random init) |
| Pre-trained accuracy | ~97.5% (reference) |

### Figures

- `figures/04_misclassified_digits.png` — misclassified examples after training.

---

## Research Preparation Notes

### The chain rule as a computational primitive
Backpropagation is not magic — it is the systematic application of the
chain rule to a directed acyclic graph.  Understanding this at the
NumPy level means you can debug any deep learning framework, because
they all do exactly the same thing under the hood.  The skill
transfers directly to implementing custom layers, loss functions, and
gradient-based optimisation in PyTorch/TensorFlow.

### Gradient checking as scientific method
The numerical-vs.-analytical gradient comparison is a microcosm of the
scientific method: form a hypothesis ("my gradient code is correct"),
design an independent measurement (finite differences), compare, and
conclude.  The habit of independently verifying computational results —
rather than trusting output because "the loss went down" — is what
separates reliable research from irreproducible results.

### Regularisation as a modelling choice
Excluding bias terms from the L2 penalty is not arbitrary — it reflects
the fact that bias terms shift the activation function, and their scale
should not be constrained by a penalty that assumes "smaller weights
are better."  Making deliberate, justified choices about what to
regularise (and why) is a modelling skill that applies to every
subsequent research project.

### From two layers to deep networks
This module implements backpropagation for exactly two layers.  The
same pattern — forward pass storing activations, backward pass computing
deltas — generalises to arbitrary depth.  Modern frameworks automate
this via autograd, but the underlying principle is unchanged.  Having
built it once by hand means you will never be mystified by `loss.backward()`.

---

## Files

| File | Purpose |
|---|---|
| `src/neural_network/backpropagation.py` | Full backprop + training pipeline |
| `notebooks/04_backpropagation.ipynb` | Experiments + gradient check + training |
| `docs/04_backpropagation.md` | This document |
| `tests/test_backpropagation.py` | 25 unit tests (incl. gradient checks) |
| `figures/04_misclassified_digits.png` | Error analysis |

---

## Next Module

[05 — Regularised Regression & Bias-Variance](05_regularization_bias_variance.md)
— polynomial regression, Ridge, learning curves, and the bias-variance
trade-off.

---

*Part of the [ML Foundations from Scratch](../README.md) project.*
