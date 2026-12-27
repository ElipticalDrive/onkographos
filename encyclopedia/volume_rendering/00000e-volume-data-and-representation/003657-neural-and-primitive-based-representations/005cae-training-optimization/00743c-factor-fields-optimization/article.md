# Factor Fields Optimization

Also called: Factor Fields Training

## Overview
Factor Fields Optimization is a training method for neural and primitive-based volume representations that jointly optimizes network weights, feature grids, and latent codes [S1, unofficial]. It models signals as a product of factor fields, regularizing the solution via stochastic dropout to encourage sparsity and prevent co-adaptation of features [S1, unofficial]. It distinguishes itself by using a structured factorization (basis and coefficient factors) with DCT-initialized bases, enabling efficient joint optimization of multiple signals by sharing projection and basis parameters while keeping coefficient factors distinct [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of signals to reconstruct (single or multiple), a coordinate transformation function $\Phi$, and hyperparameters: dropout probability $\mu$ and number of features $K$ [S1, unofficial].
*   **Outputs:** Optimized parameters for the projection function, basis factors, and coefficient factors [S1, unofficial].

**Data Structures:**
1.  **Basis Factors:** Functions initialized using the Discrete Cosine Transform (DCT) [S1, unofficial].
2.  **Coefficient Factors:** Functions with parameters initialized randomly [S1, unofficial].
3.  **Projection Function:** A mapping with parameters initialized randomly [S1, unofficial].
4.  **Factor Product:** The model output computed as the element-wise product of factor fields: $\bigodot_i f_i$ [S1, unofficial].

**Numbered Steps:**
1.  **Initialization:** Initialize basis factors using the Discrete Cosine Transform (DCT) [S1, unofficial]. Initialize parameters of coefficient factors and the projection MLP randomly [S1, unofficial].
2.  **Forward Pass:** For a sample point $\mathbf{x}$, compute projected coordinates $\mathbf{z} = \Phi(\mathbf{x})$ [S1, unofficial]. Evaluate each factor field $f_i(\mathbf{z})$ [S1, unofficial]. Compute the factor product $y = \bigodot_i f_i(\mathbf{z})$ [S1, unofficial].
3.  **Regularization (Dropout):** Generate a random binary vector $\mathbf{m}$ where each element is $1$ with probability $1-\mu$ and $0$ with probability $\mu$ [S1, unofficial]. Apply dropout by element-wise multiplication: $y_{\text{reg}} = y \odot \mathbf{m}$ [S1, unofficial]. This forces the signal to be represented with random combinations of features at every iteration, encouraging sparsity and preventing co-adaptation of features [S1, unofficial].
4.  **Loss Computation:** Compute the reconstruction loss $\mathcal{L}_{\text{rec}}$ and add a parameter regularizer $\Psi(\theta)$ to form the total objective $\mathcal{L} = \mathcal{L}_{\text{rec}} + \Psi(\theta)$ [S1, unofficial].
5.  **Optimization:** Update parameters using stochastic gradient descent [S1, unofficial].
6.  **Multi-Signal Handling:** When optimizing multiple signals jointly, share the parameters of the projection function and basis factors across signals [S1, unofficial]. Do not share the parameters of the coefficient factors across signals [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def init_dct_basis(num_features, dimension):
    """Initialize basis factors using DCT."""
    basis = np.zeros((num_features, dimension))
    for k in range(num_features):
        for n in range(dimension):
            basis[k, n] = np.cos(np.pi * (2 * n + 1) * k / (2 * dimension))
    return basis

def evaluate_factors(projection_params, coeff_params, basis, x):
    """Evaluate factor fields and compute product."""
    z = projection_mlp_forward(x, projection_params)
    coeffs = coeff_mlp_forward(z, coeff_params)
    # Factor product over i: element-wise product of factor outputs
    factor_product = np.prod(coeffs, axis=0, keepdims=True)
    return factor_product

def apply_dropout(y, mu):
    """Apply stochastic dropout regularization."""
    mask = (np.random.rand(*y.shape) > mu).astype(np.float32)
    return y * mask

def sgd_step(params, grads, lr):
    """Update parameters using stochastic gradient descent."""
    return params - lr * grads

def train_step(x, target, projection_params, coeff_params, basis, mu, lr):
    """Single optimization step."""
    y = evaluate_factors(projection_params, coeff_params, basis, x)
    y_reg = apply_dropout(y, mu)
    loss = np.mean((y_reg - target) ** 2)
    grads_proj, grads_coeff = compute_gradients(loss, x, target, projection_params, coeff_params, basis, mu)
    projection_params = sgd_step(projection_params, grads_proj, lr)
    coeff_params = sgd_step(coeff_params, grads_coeff, lr)
    return loss, projection_params, coeff_params

def train_jointly(signals, x_samples, targets, projection_params, coeff_params_list, basis, mu, lr, epochs):
    """Train on multiple signals sharing projection and basis."""
    for epoch in range(epochs):
        for signal_idx, (x, target) in enumerate(zip(x_samples, targets)):
            loss, projection_params, coeff_params_list[signal_idx] = train_step(
                x, target, projection_params, coeff_params_list[signal_idx], basis, mu, lr
            )
```

**Parameters:**
*   $\mu$: Dropout probability. Typical values not given in the sources [S1, unofficial].
*   $K$: Number of features. Typical values not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   Not given in the sources.

## Subtopics

### Max-Reduction Criterion
A criterion for factorization used in the Mixture Graph data structure that prunes the search space quicker than the max-occurrence criterion [S2]. Compared to the max-occurrence criterion, max-reduction is significantly faster (2.5x–2.7x) and results in slightly better (negligible) error and a negligibly smaller number of nodes ($\le 1$ permille) [S2]. It is chosen when faster construction time is prioritized over marginal gains in node count [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given for Factor Fields specifically [S1, unofficial].
*   **Strengths:** Encourages sparsity via dropout; enables joint optimization of multiple signals by sharing bases; DCT initialization improves solution quality [S1, unofficial].
*   **Limitations:** Dropout introduces noise during training; requires careful tuning of $\mu$ [S1, unofficial].
*   **When to use:** When reconstructing multiple related signals or when sparsity is desired to prevent overfitting [S1, unofficial].
*   **When not to use:** Not given in the sources [S1, unofficial].

## Background
Factor Fields were introduced in the paper "Factor Fields: A Unified Framework for Neural Fields and Beyond" [S1, unofficial]. The method builds on prior neural field representations like Occupancy Networks, DeepSDF, and NeRF, which use MLPs as signal representations [S1, unofficial]. The max-reduction criterion variant was introduced in "The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms" [S2].

## Sources
[S1] Factor Fields: A Unified Framework for Neural Fields and Beyond, https://doi.org/10.48550/arxiv.2302.01226, fetched 2026-10-26 (unofficial)
[S2] The Mixture Graph-A Data Structure for Compressing, Rendering, and Querying Segmentation Histograms, https://doi.org/10.1109/tvcg.2020.3030451, fetched 2026-10-26
