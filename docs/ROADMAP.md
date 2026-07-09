# Project Roadmap

This document outlines the five core modules of **ML Foundations from
Scratch**.  Each module is a self-contained learning unit that includes
mathematical derivation, NumPy implementation, experiments, and a
research-oriented write-up suitable for a GitHub portfolio.

---

## Module 01 — Linear Regression

### Learning Objective
Understand linear regression as the simplest supervised learning model:
ordinary least squares (OLS), the normal equation, and gradient descent
optimization.  Build intuition for model fitting, cost functions, and the
role of feature scaling.

### Mathematical Formulation
- Hypothesis: \( h_\theta(x) = \theta^T x \)
- Mean squared error cost: \( J(\theta) = \frac{1}{2m} \sum (h_\theta(x^{(i)}) - y^{(i)})^2 \)
- Gradient: \( \nabla_\theta J = \frac{1}{m} X^T (X\theta - y) \)
- Normal equation: \( \theta = (X^T X)^{-1} X^T y \)
- Feature normalization (z-score)

### NumPy Implementation
`src/linear_models/`:
- `LinearRegression` class with `fit()` (normal equation + batch gradient descent),
  `predict()`, and `score()`.
- Univariate and multivariate support.
- Cost history tracking for convergence diagnosis.

### Experiment and Visualization
- Synthetic 1D data: scatter + regression line overlay.
- Real dataset (`ex1data1.txt`, `ex1data2.txt`): learning curves, convergence
  plots, contour plots of the cost surface.
- Comparison between normal equation and gradient descent.

### Research-Oriented Notes
- Why the normal equation has \(O(d^3)\) complexity and when gradient descent
  is preferred.
- The convexity of the MSE cost and why it guarantees a unique global minimum.
- The role of learning rate — what happens when it is too large / too small.

### GitHub Presentation Outcome
- Clean, documented code in `src/linear_models/`.
- Notebook with LaTeX derivations and publishable figures.
- Entry in root `README.md` progress tracker.

---

## Module 02 — Logistic Regression

### Learning Objective
Extend linear models to binary classification via the logistic (sigmoid)
function.  Understand maximum likelihood estimation, the cross-entropy loss,
and decision boundaries.

### Mathematical Formulation
- Sigmoid: \( \sigma(z) = 1 / (1 + e^{-z}) \)
- Hypothesis: \( h_\theta(x) = \sigma(\theta^T x) \)
- Cross-entropy loss (log-likelihood):
  \( J(\theta) = -\frac{1}{m} \sum \left[ y^{(i)} \log h_\theta(x^{(i)}) + (1-y^{(i)}) \log (1 - h_\theta(x^{(i)})) \right] \)
- Gradient: identical in form to linear regression — \( \frac{1}{m} X^T (h_\theta(X) - y) \)
- Regularization (L2): \( J_{reg}(\theta) = J(\theta) + \frac{\lambda}{2m} \sum_{j=1}^d \theta_j^2 \)

### NumPy Implementation
`src/linear_models/`:
- `LogisticRegression` class with `fit()`, `predict()`, `predict_proba()`.
- Batch gradient descent with optional L2 regularization.
- Decision boundary visualization helper.

### Experiment and Visualization
- Synthetic 2D binary classification: scatter + decision boundary contour.
- Real dataset (`ex2data1.txt`, `ex2data2.txt`): feature mapping for
  non-linear boundaries, effect of regularization parameter \(\lambda\).

### Research-Oriented Notes
- Why MSE is a poor choice for classification (non-convex with sigmoid).
- The probabilistic interpretation — logistic regression as a
  discriminative model that estimates \( P(y=1 \mid x; \theta) \).
- Connection to the generalized linear model (GLM) framework.

### GitHub Presentation Outcome
- Documented `LogisticRegression` in `src/linear_models/`.
- Notebook with decision-boundary figures at multiple \(\lambda\).
- README progress update.

---

## Module 03 — Multi-class Classification and Feedforward Neural Network

### Learning Objective
Move from binary classification to multi-class (one-vs-all) and from a
single neuron to a shallow feedforward neural network.  Understand the
universal approximation intuition and the role of non-linear activations.

### Mathematical Formulation
- One-vs-all: train \(K\) binary classifiers; predict \(\arg\max_k \theta_k^T x\).
- Feedforward: \( a^{(1)} = x \), \( z^{(2)} = \Theta^{(1)} a^{(1)} \),
  \( a^{(2)} = g(z^{(2)}) \), \( z^{(3)} = \Theta^{(2)} a^{(2)} \),
  \( h_\Theta(x) = g(z^{(3)}) \).
- Sigmoid activation for hidden/output layers.
- Cross-entropy loss for multi-class: \( -\frac{1}{m} \sum_i \sum_k y_k^{(i)} \log (h_\Theta(x^{(i)}))_k \)

### NumPy Implementation
`src/neural_network/`:
- `NeuralNetwork` class with configurable hidden layer size.
- Vectorized forward propagation.
- Prediction for multi-class labels.

### Experiment and Visualization
- Handwritten digit recognition (`ex3data1.mat`): accuracy, per-digit
  analysis, confusion matrix.
- Visualizing learned hidden-layer weights as "templates."
- Comparison between one-vs-all logistic regression and the neural network.

### Research-Oriented Notes
- Why hidden layers enable non-linear decision boundaries without manual
  feature mapping.
- The computational cost of one-vs-all vs. a single softmax output layer.
- Weight symmetry and why random initialization matters.

### GitHub Presentation Outcome
- `NeuralNetwork` class in `src/neural_network/`.
- Notebook comparing one-vs-all LR vs. NN, with weight visualizations.
- README progress update.

---

## Module 04 — Neural Network Backpropagation

### Learning Objective
Master backpropagation — the algorithm that makes training deep networks
computationally feasible.  Implement gradient computation from scratch,
verify with gradient checking, and train a two-layer network end-to-end.

### Mathematical Formulation
- Chain rule decomposition: \( \frac{\partial J}{\partial \Theta^{(l)}} = \delta^{(l+1)} (a^{(l)})^T \)
- Output error: \( \delta^{(3)} = a^{(3)} - y \) (for sigmoid + cross-entropy)
- Hidden error: \( \delta^{(2)} = (\Theta^{(2)})^T \delta^{(3)} \odot g'(z^{(2)}) \)
- Sigmoid derivative: \( g'(z) = g(z)(1 - g(z)) \)
- Gradient checking: \( \frac{\partial J}{\partial \theta} \approx \frac{J(\theta + \epsilon) - J(\theta - \epsilon)}{2\epsilon} \)

### NumPy Implementation
`src/neural_network/`:
- Add `backward()` method to `NeuralNetwork`.
- Gradient checking utility for debugging.
- Training loop: forward → backward → parameter update.
- Configurable learning rate and number of iterations.

### Experiment and Visualization
- Handwritten digit recognition (`ex4data1.mat`): training loss curve,
  accuracy over epochs.
- Gradient checking verification — confirming analytical gradients match
  numerical gradients within tolerance.
- Effect of hidden layer size on accuracy.

### Research-Oriented Notes
- Why backpropagation is just the chain rule applied systematically.
- The importance of gradient checking — and why it is only a debugging tool,
  not used during actual training.
- Symmetry breaking: why all-zero initialization fails.

### GitHub Presentation Outcome
- Full two-layer NN training in `src/neural_network/`.
- Notebook with loss curves and gradient-checking proof.
- README progress update.

---

## Module 05 — Regularized Regression and Bias-Variance

### Learning Objective
Deepen the understanding of model generalization: implement polynomial
regression with L2 regularization, diagnose bias-variance trade-off
through learning curves, and learn to select hyperparameters.

### Mathematical Formulation
- Polynomial feature mapping: map \(x \in \mathbb{R}\) to
  \([1, x, x^2, \dots, x^p]\).
- Ridge (L2) cost: \( J(\theta) = \frac{1}{2m} \sum (h_\theta(x^{(i)}) - y^{(i)})^2 + \frac{\lambda}{2m} \sum_{j=1}^d \theta_j^2 \)
- Learning curves: plot \(J_{train}\) and \(J_{cv}\) vs. training set size.
- Bias-variance decomposition: \( \mathbb{E}[(y - \hat{f}(x))^2] = \text{Bias}^2 + \text{Variance} + \text{Noise} \)

### NumPy Implementation
`src/linear_models/`:
- Polynomial feature generation utility.
- `RidgeRegression` class with closed-form solution:
  \( \theta = (X^T X + \lambda I')^{-1} X^T y \).
- Learning curve computation helper.

### Experiment and Visualization
- Real dataset (`ex5data1.mat`): polynomial fits of varying degree.
- Learning curves showing high-bias (underfitting) vs. high-variance
  (overfitting) regimes.
- Effect of \(\lambda\) on coefficient shrinkage.
- Cross-validation error as a function of \(\lambda\).

### Research-Oriented Notes
- Why train error alone is insufficient for model selection.
- The structural correspondence: high bias ↔ underfitting,
  high variance ↔ overfitting.
- How regularization controls the effective degrees of freedom.
- Practical guidance: diagnosing bias/variance from learning curves.

### GitHub Presentation Outcome
- `RidgeRegression` and polynomial utilities in `src/linear_models/`.
- Notebook with publication-quality learning curves and bias-variance
  analysis.
- Final README progress update — all five modules complete.

---

## Timeline

| Module | Topic | Status |
|---|---|---|
| 01 | Linear Regression | 🔲 Pending |
| 02 | Logistic Regression | 🔲 Pending |
| 03 | Multi-class Classification & Feedforward NN | 🔲 Pending |
| 04 | Neural Network Backpropagation | 🔲 Pending |
| 05 | Regularized Regression & Bias-Variance | 🔲 Pending |

---

## Future Directions

Beyond the five core modules, the project is designed to extend naturally
into **machine learning for communications and signal processing** —
channel estimation, modulation recognition, MIMO detection, and
learning-based decoding — connecting classical ML foundations to modern
wireless communication research.

*This roadmap was last updated on 2026-07-09.*
