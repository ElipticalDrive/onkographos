# Splat Regression

Also called: Splat Function Training, Splat Model, Splat Regression Model (SRM), finite splat model, k-splat model

## Overview
Splat Regression is a function approximator that represents a target function as a weighted superposition of heterogeneous, anisotropic bump functions called splats [S1, unofficial]. It solves low-dimensional regression and approximation problems by optimizing the parameters of these splats (position, shape, and value) using Wasserstein-Fisher-Rao gradient flows [S1, unofficial]. It is distinguished from its siblings, such as Gaussian Mixture Models, by its explicit formulation as a measure on the Bures-Wasserstein manifold, allowing for non-isotropic shapes and a unified theoretical framework that recovers 3D Gaussian Splatting as a special case [S1, unofficial].

## How it works
**Inputs:**
*   Training data consists of $n$ samples $(x_i, y_i)$ where $x_i \sim U([0,1]^d)$ and $y_i$ is the target value (scalar or vector) [S1, unofficial].
*   Hyperparameters include $k$ (number of splats, typically 10–400), $\rho$ (mother splat density, typically $\mathcal{N}(0, I)$), learning rate $\epsilon$ (e.g., $10^{-4}$), iteration count (e.g., $10^4$), and optional bandwidth $h_n$ for KDE variants [S1, unofficial].

**Outputs:**
*   A set of $k$ splat parameters $\{(v_i, A_i, b_i)\}_{i=1}^k$, where $v_i \in \mathbb{R}^p$ is the value vector, $A_i \in \mathbb{R}^{d \times d}$ is the linear transformation (covariance generator), and $b_i \in \mathbb{R}^d$ is the center [S1, unofficial].

**Data Structures:**
The model is defined by a discrete measure $\mu = \sum_{i=1}^k \delta_{(v_i, A_i, b_i)}$ on the space of splat parameters [S1, unofficial].
*   $v_i$: Vector of output values (weights) [S1, unofficial].
*   $b_i$: Center position vector [S1, unofficial].
*   $A_i$: Linear transformation matrix where the covariance is $\Sigma_i = A_i A_i^T$ [S1, unofficial].

**Algorithm:**
The model function $f_\mu(x)$ is computed as:
$$ f_\mu(x) = \sum_{i=1}^k v_i \rho(A_i^{-1}(x - b_i)) |\det A_i^{-1}| $$
where $\rho$ is the mother splat density (typically a standard Gaussian $\mathcal{N}(0, I)$) [S1, unofficial].

Training minimizes the loss $L(f_\mu) = \frac{1}{n} \sum_{i=1}^n \|f_\mu(x_i) - y_i\|^2$ using Wasserstein-Fisher-Rao gradient descent [S1, unofficial]. The gradients of the loss functional $F(f_\mu)$ with respect to the parameters are:

1.  **Value Gradient ($v$):**
    $$ \nabla^W_v F(f_\mu)(v, A, b) = \int \delta F[f_\mu](x) \rho_{A,b}(x) \pi(dx) $$
    where $\delta F[f_\mu](x)$ is the functional derivative (for MSE, $\delta F[f_\mu](x) = 2(f_\mu(x) - y)$ for the sample at $x$) [S1, unofficial].

2.  **Covariance Gradient ($A$):**
    $$ \nabla^W_A F(f_\mu)(v, A, b) = \int \langle \delta F[f_\mu](x), v \rangle (I + \nabla_x \log \rho_{A,b}(x)(x - b)^T A^{-T}) \rho_{A,b}(x) \pi(dx) $$
    [S1, unofficial].

3.  **Center Gradient ($b$):**
    $$ \nabla^W_b F(f_\mu)(v, A, b) = - \int \langle \delta F[f_\mu](x), v \rangle \nabla_x \log \rho_{A,b}(x) \rho_{A,b}(x) \pi(dx) $$
    [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def splat_forward(x_batch, v, A, b):
    """Computes f_mu(x) for a batch of inputs."""
    f_mu = np.zeros((x_batch.shape[0], v.shape[1]))
    for i in range(v.shape[0]):
        A_inv = np.linalg.inv(A[i])
        det_A_inv = np.abs(np.linalg.det(A_inv))
        x_diff = x_batch - b[i]
        z = x_diff @ A_inv.T
        rho = np.exp(-0.5 * np.sum(z**2, axis=1, keepdims=True)) * (2 * np.pi)**(-x_batch.shape[1]/2)
        f_mu += v[i] * rho * det_A_inv
    return f_mu

def splat_gradients(x_batch, y_batch, v, A, b):
    """Computes gradients for v, A, b using Wasserstein formulas."""
    d = x_batch.shape[1]
    n = x_batch.shape[0]
    grad_v = np.zeros_like(v)
    grad_A = np.zeros_like(A)
    grad_b = np.zeros_like(b)

    f_mu = splat_forward(x_batch, v, A, b)
    delta = 2.0 * (f_mu - y_batch) # Functional derivative for MSE

    for i in range(v.shape[0]):
        A_inv = np.linalg.inv(A[i])
        det_A_inv = np.abs(np.linalg.det(A_inv))
        x_diff = x_batch - b[i]
        z = x_diff @ A_inv.T
        rho = np.exp(-0.5 * np.sum(z**2, axis=1, keepdims=True)) * (2 * np.pi)**(-d/2)
        # nabla_x log rho for Gaussian: -A^{-T} A^{-1} (x-b)
        log_rho_grad = - (x_diff @ A_inv.T @ A_inv.T)

        # Gradient w.r.t v: integral approximated by sample mean
        grad_v[i] = np.mean(delta * rho * det_A_inv, axis=0)

        # Gradient w.r.t b: -E[ <delta, v> nabla_x log rho rho ]
        inner_prod = np.sum(delta * v[i], axis=1, keepdims=True)
        grad_b[i] = -np.mean(inner_prod * log_rho_grad * rho * det_A_inv, axis=0)

        # Gradient w.r.t A: E[ <delta, v> (I + nabla_x log rho (x-b)^T A^{-T}) rho ]
        outer = log_rho_grad[:, :, np.newaxis] * x_diff[:, np.newaxis, :]
        term_matrix = np.eye(d)[np.newaxis, :, :] + (outer @ A_inv.T[np.newaxis, :, :])
        grad_A[i] = np.mean(inner_prod[:, :, np.newaxis] * term_matrix * rho * det_A_inv, axis=0)

    return grad_v, grad_A, grad_b

def train_splat_regression(x_data, y_data, k, lr=1e-4, iterations=10000):
    """Trains a k-splat model."""
    d = x_data.shape[1]
    p = y_data.shape[1]
    
    # Initialization: v=0, b uniform in [0,1], A=0.1*I
    b = np.random.uniform(0, 1, size=(k, d))
    A = np.array([0.1 * np.eye(d)] * k)
    v = np.zeros((k, p))
    
    for t in range(iterations):
        grad_v, grad_A, grad_b = splat_gradients(x_data, y_data, v, A, b)
        v -= lr * grad_v
        A -= lr * grad_A
        b -= lr * grad_b
        
    return v, A, b
```

**Edge Cases and Pitfalls:**
*   **Overfitting:** Due to high expressivity, splat models are susceptible to overfitting, requiring regularization [S1, unofficial].
*   **Initialization:** Poor initialization can lead to suboptimal fits; Chebyshev grids or uniform random initialization are used [S1, unofficial].
*   **Singularity:** If $A_i$ becomes singular, the density is undefined; regularization or constraints on $A$ may be needed [G].
*   **Dimensionality:** The method is designed for low-dimensional problems ($d$ small) [S1, unofficial].

## Subtopics

### Wasserstein-Fisher-Rao Gradient Flow Optimization
An optimization algorithm for fitting splat models that treats parameters as a mixing measure $\mu$ on the Bures-Wasserstein manifold [S1, unofficial]. It differs from ReLU network optimization because the first-layer neurons are elements of a Bures-Wasserstein manifold, creating a fundamentally different parameter space geometry [S1, unofficial].

## Operating characteristics
*   **Complexity:** Time complexity per iteration is $O(k \cdot n \cdot d)$ for the forward pass and $O(k \cdot n \cdot d^2)$ for the $A$ gradient, where $k$ is splats, $n$ samples, and $d$ input dimension [G]. Memory is $O(k(p + d^2 + d))$ [G].
*   **Performance:** Outperforms MLPs and KANs in low-dimensional regression and physics-informed tasks by an order of magnitude in fitting error with fewer parameters [S1, unofficial].
*   **Strengths:** High interpretability, local scale/direction adjustment, universal approximation capability [S1, unofficial].
*   **Limitations:** Susceptible to overfitting, requires careful initialization, primarily for low-dimensional data [S1, unofficial].

## Background
Splat Regression Models were introduced by Mara Daniels and Philippe Rigollet at MIT in 2025 [S1, unofficial]. The work provides a unified theoretical framework for Gaussian Splatting, disambiguating the inverse problem, model, and optimization algorithm [S1, unofficial]. It builds on the theory of Wasserstein-Fisher-Rao gradient flows and the Bures-Wasserstein metric [S1, unofficial].

## Sources
[S1] Splat Regression Models, https://doi.org/10.48550/arxiv.2511.14042, fetched 2026-10-26 (unofficial)
