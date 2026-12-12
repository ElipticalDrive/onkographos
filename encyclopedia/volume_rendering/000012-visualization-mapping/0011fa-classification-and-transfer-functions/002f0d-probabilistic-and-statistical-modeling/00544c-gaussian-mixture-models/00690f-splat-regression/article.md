# Splat Regression

Also called: Splat Function Training, Splat Model, Splat Regression Model, finite splat model, k-splat model

## Overview
Splat Regression Models (SRM) are highly expressive function approximators that represent a target function as a mixture of heterogeneous, anisotropic "bump" functions called splats, each weighted by an output vector [S1, unofficial]. Unlike standard neural networks that use fixed activation functions, SRMs locally adjust the scale, direction, and position of each component, allowing them to fit multi-scale features with high interpretability and accuracy [S1, unofficial]. They are particularly effective for low-dimensional regression, estimation, and physics-informed fitting problems, often outperforming Multilayer Perceptrons (MLP) and Kolmogorov-Arnold Networks (KAN) in convergence speed and parameter efficiency [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $n$ training samples $\{(x_i, y_i)\}_{i=1}^n$ where $x_i \in \mathbb{R}^d$ and $y_i \in \mathbb{R}^p$ [S1, unofficial].
*   **Output:** A function $f_\mu: \mathbb{R}^d \to \mathbb{R}^p$ defined by the learned parameters of the splat model [S1, unofficial].

**Data Structures:**
The model is parameterized by a discrete measure $\mu$ consisting of $k$ splats [S1, unofficial]. For each splat $i \in \{1, \dots, k\}$, the parameters are:
*   $v_i \in \mathbb{R}^p$: The value or weight vector [S1, unofficial].
*   $b_i \in \mathbb{R}^d$: The center (position) vector [S1, unofficial].
*   $A_i \in \mathbb{R}^{d \times d}$: The linear transformation matrix (shape matrix) [S1, unofficial].

**Mother Splat:**
The model relies on a "mother splat" density $\rho: \mathbb{R}^d \to \mathbb{R}$, which is a centered, isotropic, bounded Lipschitz function with finite first moment and bounded derivatives [S1, unofficial]. In experiments, $\rho$ is typically a standard Gaussian $\mathcal{N}(0, I_d)$ [S1, unofficial].

**Model Function:**
The function $f_\mu(x)$ is computed as a superposition of transformed mother splats:
$$ f_\mu(x) = \sum_{i=1}^k v_i \rho(A_i^{-1}(x - b_i)) |\det A_i^{-1}| $$
where $|\det A_i^{-1}|$ ensures proper volume normalization under the affine transformation [S1, unofficial].

**Optimization (Wasserstein-Fisher-Rao Gradient Flow):**
Training minimizes a loss functional $F(f_\mu)$ (e.g., Mean Squared Error) by optimizing the mixing measure $\mu$ using Wasserstein-Fisher-Rao (WFR) gradient flows [S1, unofficial]. The gradients of the loss $F$ with respect to the parameters $(v, A, b)$ of a single splat component are derived from the functional derivative $\delta F(x) = \frac{\delta F}{\delta f}(x)$ [S1, unofficial]:

1.  **Gradient w.r.t. value $v$:**
    $$ \nabla^W_v F(f_\mu)(v, A, b) = \int \delta F(x) \rho_{A,b}(x) \pi(dx) $$
2.  **Gradient w.r.t. covariance generator $A$:**
    $$ \nabla^W_A F(f_\mu)(v, A, b) = \int \langle \delta F(x), v \rangle \left(I + \nabla_x \log \rho_{A,b}(x)(x - b)^T A^{-T}\right) \rho_{A,b}(x) \pi(dx) $$
3.  **Gradient w.r.t. mean $b$:**
    $$ \nabla^W_b F(f_\mu)(v, A, b) = - \int \langle \delta F(x), v \rangle \nabla_x \log \rho_{A,b}(x) \rho_{A,b}(x) \pi(dx) $$

Here, $\rho_{A,b}(x) = \rho(A^{-1}(x - b)) |\det A^{-1}|$ and $\pi$ is the data distribution measure [S1, unofficial]. The term $\nabla_x \log \rho_{A,b}(x)$ is the score function of the splat density [G].

**Pseudocode:**
The following pseudocode outlines the training loop for a k-splat model using gradient descent with the derived gradients [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def evaluate_splat_model(X, params):
    """
    Evaluates f_mu(X) for a batch of points X.
    params: list of tuples (v, A_inv, det_A_inv, b) for each splat.
    """
    n_samples, d_dim = X.shape
    k = len(params)
    p_dim = params[0][0].shape[0]
    
    f_x = np.zeros((n_samples, p_dim))
    
    for i in range(k):
        v_i, A_inv_i, det_A_inv_i, b_i = params[i]
        
        diff = X - b_i
        z = diff @ A_inv_i.T  # (n, d)
        
        # Evaluate mother splat density rho(z) for Gaussian N(0, I)
        log_rho = -0.5 * np.sum(z**2, axis=1)
        rho_vals = np.exp(log_rho)
        
        contribution = v_i[np.newaxis, :] * rho_vals[:, np.newaxis] * det_A_inv_i
        f_x += contribution
        
    return f_x

def compute_gradients(loss_func, X, y_true, params):
    """
    Computes gradients for all splat parameters.
    """
    n_samples, d_dim = X.shape
    k = len(params)
    p_dim = params[0][0].shape[0]
    
    y_pred = evaluate_splat_model(X, params)
    
    # For MSE Loss L = 1/n sum (y_pred - y_true)^2
    # delta F(x) = 2/n * (y_pred(x) - y_true(x))
    residuals = y_pred - y_true
    delta_F = 2.0 / n_samples * residuals  # (n, p)
    
    grads = []
    
    for i in range(k):
        v_i, A_i, det_A_inv_i, b_i = params[i]
        A_inv_i = np.linalg.inv(A_i)
        
        diff = X - b_i
        z = diff @ A_inv_i.T
        log_rho = -0.5 * np.sum(z**2, axis=1)
        rho_vals = np.exp(log_rho)
        
        # Score function: grad_x log rho_{A,b}(x)
        grad_log_rho = - (z @ A_inv_i) # (n, d)
        
        # Gradient w.r.t v_i
        grad_v = np.mean(delta_F * rho_vals[:, np.newaxis], axis=0) # (p,)
        
        # Gradient w.r.t b_i
        inner_prod = np.sum(delta_F * v_i[np.newaxis, :], axis=1) # (n,)
        grad_b = -np.mean(inner_prod[:, np.newaxis] * grad_log_rho * rho_vals[:, np.newaxis], axis=0) # (d,)
        
        # Gradient w.r.t A_i
        term1 = np.mean(inner_prod * rho_vals) * np.eye(d_dim) # (d, d)
        
        weighted_grad_log_rho = grad_log_rho * rho_vals[:, np.newaxis] # (n, d)
        weighted_inner = inner_prod * rho_vals # (n,)
        
        C = np.einsum('n,ni,nj->ij', weighted_inner, grad_log_rho, diff) # (d, d)
        term2 = C @ A_inv_i.T # (d, d)
        
        grad_A = term1 + term2 # (d, d)
        
        grads.append((grad_v, grad_A, grad_b))
        
    return grads

def train_splat_model(X, y, k, lr, n_iters):
    """
    Trains a k-splat model.
    """
    d_dim = X.shape[1]
    p_dim = y.shape[1]
    
    # Initialization
    b_params = np.random.uniform(0, 1, size=(k, d_dim))
    A_params = np.array([0.1 * np.eye(d_dim) for _ in range(k)])
    v_params = np.zeros((k, p_dim))
    
    splat_params = []
    for i in range(k):
        A_inv = np.linalg.inv(A_params[i])
        det_A_inv = np.linalg.det(A_inv)
        splat_params.append((v_params[i], A_params[i], det_A_inv, b_params[i]))
        
    for t in range(n_iters):
        grads = compute_gradients(None, X, y, splat_params)
        
        new_splat_params = []
        for i in range(k):
            grad_v, grad_A, grad_b = grads[i]
            
            new_v = v_params[i] - lr * grad_v
            new_b = b_params[i] - lr * grad_b
            new_A = A_params[i] - lr * grad_A
            
            new_A_inv = np.linalg.inv(new_A)
            new_det_A_inv = np.linalg.det(new_A_inv)
            
            new_splat_params.append((new_v, new_A, new_det_A_inv, new_b))
            
        splat_params = new_splat_params
        v_params = [p[0] for p in splat_params]
        A_params = [p[1] for p in splat_params]
        b_params = [p[3] for p in splat_params]
        
    return splat_params
```

**Edge Cases and Pitfalls:**
*   **Overfitting:** Due to high expressivity, SRMs are susceptible to overfitting, particularly on noisy data. Regularization is required to achieve good generalization [S1, unofficial].
*   **Initialization:** Poor initialization can lead to suboptimal convergence. Chebyshev grid initialization for means $b_i$ and specific scaling for covariances $A_i$ is recommended for 1D problems [S1, unofficial].
*   **Singularity:** The matrix $A_i$ must remain invertible. If $A_i$ becomes singular, the determinant term and inverse become undefined. Numerical stability checks should be implemented [G].

## Subtopics

### Wasserstein-Fisher-Rao Gradient Flow Optimization
An optimization algorithm for fitting splat models that treats the model parameters as a hierarchical "distribution over distributions" (a mixing measure $\mu$). It computes gradient updates in parameter space using Wasserstein-Fisher-Rao geometry, leveraging the Bures-Wasserstein manifold structure of the splat space [S1, unofficial]. It differs from optimizing ReLU networks because the first-layer output neurons are represented as elements of a Bures-Wasserstein manifold, creating a fundamentally different parameter space geometry [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   **Evaluation:** $O(k \cdot n \cdot d)$ per forward pass, where $k$ is the number of splats, $n$ is the number of samples, and $d$ is the input dimension [G].
*   **Training:** Each gradient step requires computing integrals (approximated by Monte Carlo samples) for each splat, leading to $O(k \cdot n \cdot d^2)$ complexity per iteration due to matrix operations in the $A$ gradient [G].
*   **Memory:** $O(k \cdot (p + d^2 + d))$ to store parameters [G].

**Measured Performance:**
*   In 1D regression tasks, a $k=30$ splat model significantly outperforms Chebyshev interpolation with $m=30$ nodes and Haar wavelet projection with $m=255$ parameters [S1, unofficial].
*   In 2D regression and physics-informed learning (Allen-Cahn equation), a $k=50$ splat model outperforms MLP and KAN architectures by an order of magnitude in fitting error while using significantly fewer parameters [S1, unofficial].
*   Splat models achieve order-of-magnitude lower fitting error than MLPs and KANs for the same parameter count in noisy regression tasks [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** High interpretability, ability to fit multi-scale features, universal approximation capability for low-dimensional problems, fast convergence [S1, unofficial].
*   **Limitations:** Susceptible to overfitting without regularization, primarily effective for low-dimensional data ($d$ small), optimization geometry is complex [S1, unofficial].

**When to Use:**
*   Low-dimensional approximation, regression, and physics-informed fitting problems [S1, unofficial].

**When Not to Use:**
*   Not given in the sources.

## Background
Splat Regression Models were introduced by Mara Daniels and Philippe Rigollet from MIT Mathematics in the paper "Splat Regression Models" (arXiv:2511.14042, November 2025) [S1, unofficial]. The work provides a unified theoretical framework for function approximation, recovering 3D Gaussian Splatting as a special case. It connects the model to optimal transport theory, specifically the Bures-Wasserstein metric, and establishes its properties as a universal approximator [S1, unofficial].

## Sources
[S1] Splat Regression Models, https://doi.org/10.48550/arxiv.2511.14042, fetched 2026-10-26 (unofficial)
