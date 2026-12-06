# Splat Regression

Also called: Splat Function Training, Splat Model, Splat Regression Model, finite splat model, k-splat model

## Overview
Splat Regression is a probabilistic modeling technique that represents a target function as a linear combination of anisotropic bump functions, termed "splats," each weighted by an output vector [S1, unofficial]. It solves the problem of fitting complex, potentially discontinuous functions by optimizing over the space of mixing measures using Wasserstein-Fisher-Rao gradient flows [S1, unofficial]. Unlike standard Gaussian Mixture Models which often assume isotropic components or fixed shapes, splat regression allows each component to locally adjust its scale and direction (covariance) to achieve high accuracy and interpretability [S1, unofficial]. It is distinguished from siblings like the Gaussian Sum Transfer Function by its explicit formulation of the splat as a transport of a mother distribution, enabling the use of optimal transport theory for optimization [S1, unofficial].

## How it works
**Inputs and Outputs**
- **Input**: A dataset of $n$ samples $(x_i, y_i)$ where $x_i \in \mathbb{R}^d$ and $y_i \in \mathbb{R}^p$, and a target number of splats $k$ [S1, unofficial].
- **Output**: A set of parameters $\{(v_j, A_j, b_j)\}_{j=1}^k$ defining the splat model $f_\mu(x)$ [S1, unofficial].

**Data Structures**
The model is defined by a mixing measure $\mu$ on the space $\mathbb{R}^p \times BW_\rho(\mathbb{R}^d)$, where $BW_\rho(\mathbb{R}^d)$ is the set of splats [S1, unofficial]. Each splat component $j$ is parameterized by:
- $v_j \in \mathbb{R}^p$: The value vector (amplitude/output weight) [S1, unofficial].
- $A_j \in \mathbb{R}^{d \times d}$: The covariance matrix factor (shape/scale/direction) [S1, unofficial]. The covariance is $\Sigma_j = A_j A_j^T$ [S1, unofficial].
- $b_j \in \mathbb{R}^d$: The mean vector (center) [S1, unofficial].

The splat density $\rho_{A,b}(x)$ is defined as the pushforward of a centered isotropic mother splat $\rho$ (typically standard normal $\mathcal{N}(0, I_d)$) by the affine map $x \mapsto Ax + b$ [S1, unofficial].

**Algorithm Steps**
1. **Initialization**: Initialize the means $b_j$ and covariance factors $A_j$ for $j=1 \dots k$ [S1, unofficial].
   - For 1D problems ($d=1$), set $b_j = \cos\left(\frac{\pi(2j + 1)}{2k}\right)$ (Chebyshev grid) [S1, unofficial].
   - Set $A_j = \frac{|b_{j-1} - b_{j+1}|}{2}$ with boundary conditions $b_{-1} = 0$ and $b_{k+1} = 1$ [S1, unofficial].
   - For $d > 1$ (e.g., 2D), initialize $b_j \sim \mathcal{U}([0, 1]^d)$ and $A_j = 0.1 I_d$ [S1, unofficial].
   - Initialize $v_j = 0$ [S1, unofficial].
2. **Loss Definition**: Define the loss function $F(f_\mu)$, typically Mean Squared Error (MSE) over the training data:
   $$ F(f_\mu) = \frac{1}{n} \sum_{i=1}^n \| f_\mu(x_i) - y_i \|_2^2 $$
   where $f_\mu(x) = \sum_{j=1}^k v_j \rho_{A_j, b_j}(x)$ [S1, unofficial].
3. **Gradient Computation**: Compute the Wasserstein-Fisher-Rao gradients for the parameters $(v, A, b)$ with respect to the measure $\mu$ [S1, unofficial]. The gradients are computed using Wasserstein-Fisher-Rao geometry, involving the first variation $\delta F(x)$ of the loss functional [S1, unofficial]:
   - Gradient w.r.t. $v_j$:
     $$ \nabla^{W}_{v_j} F = \int \delta F(x) \rho_{A_j, b_j}(x) \pi(dx) $$
   - Gradient w.r.t. $b_j$:
     $$ \nabla^{W}_{b_j} F = - \int \langle \delta F(x), v_j \rangle \nabla_x \log \rho_{A_j, b_j}(x) \rho_{A_j, b_j}(x) \pi(dx) $$
   - Gradient w.r.t. $A_j$:
     $$ \nabla^{W}_{A_j} F = \int \langle \delta F(x), v_j \rangle \left( I + \nabla_x \log \rho_{A_j, b_j}(x)(x - b_j)^T A_j^{-T} \right) \rho_{A_j, b_j}(x) \pi(dx) $$
     where $\nabla_x \log \rho_{A,b}(x) = -A^{-T}(x-b)$ for Gaussian splats [G].
4. **Update**: Update the parameters $(v_j, A_j, b_j)$ along the computed gradient flow using standard optimizers (e.g., Adam) or specific Wasserstein-Fisher-Rao gradient descent steps [S1, unofficial].
5. **Iteration**: Repeat steps 2-4 until convergence [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def splat_regression(x_data, y_data, k, num_iterations, learning_rate, d):
    """
    Fits a Splat Regression model to data.
    x_data: (n, d) array of inputs
    y_data: (n, p) array of targets
    k: number of splats
    num_iterations: training steps
    learning_rate: step size
    d: input dimension
    """
    n, p = y_data.shape
    
    # Initialization
    if d == 1:
        b = np.cos(np.pi * (2 * np.arange(k) + 1) / (2 * k))
        b_ext = np.concatenate(([0], b, [1]))
        A = np.abs(b_ext[:-2] - b_ext[2:]) / 2
        A = A.reshape(-1, 1, 1) # (k, 1, 1)
    else:
        b = np.random.uniform(0, 1, (k, d)) # [S1, unofficial]
        A = np.tile(np.eye(d), (k, 1, 1)) * 0.1 # [S1, unofficial]
        
    v = np.zeros((k, p)) # (k, p)
    
    for step in range(num_iterations):
        # Compute differences (x_i - b_j)
        diff = x_data[np.newaxis, :, :] - b[:, np.newaxis, :] # (k, n, d)
        
        # Compute inverse covariance matrices (A A^T)^-1
        cov_inv = np.linalg.inv(A @ A.transpose(0, 2, 1)) # (k, d, d)
        
        # Compute Mahalanobis distance squared
        dist_sq = np.sum((diff @ cov_inv) * diff, axis=2) # (k, n)
        
        # Compute log densities
        log_det = np.log(np.abs(np.linalg.det(A))) # (k,)
        log_rho = -0.5 * dist_sq - 0.5 * d * np.log(2 * np.pi) - log_det[:, np.newaxis] # (k, n)
        rho = np.exp(log_rho) # (k, n)
        
        # Forward pass: f_mu(x) = sum_j v_j * rho_j(x)
        f_mu = rho.T @ v # (n, p)
        
        # Compute loss gradient (first variation) delta F(x)
        error = f_mu - y_data # (n, p)
        delta_F = 2.0 / n * error # (n, p)
        
        # Gradient for v: sum_i delta_F(x_i) * rho_j(x_i)
        grad_v = rho.T @ delta_F # (k, p)
        
        # Inner product <delta_F(x_i), v_j>
        inner_prod = np.sum(delta_F * v[:, np.newaxis, :], axis=2) # (k, n)
        
        # Gradient of log density w.r.t x: - (A A^T)^-1 (x - b)
        grad_log_rho = - (diff @ cov_inv) # (k, n, d)
        
        # Gradient for b: - sum_i <delta_F, v_j> * grad_log_rho_j_i * rho_j(x_i)
        grad_b = - np.sum(inner_prod[:, :, np.newaxis] * grad_log_rho, axis=1) # (k, d)
        
        # Gradient for A: sum_i <delta_F, v_j> * (I + grad_log_rho_j_i @ (x_i - b_j)^T) * A_j^-T * rho_j(x_i)
        M = np.eye(d)[np.newaxis, :, :] + np.einsum('knd,kne->kde', grad_log_rho, diff) # (k, d, d)
        A_inv_T = np.linalg.inv(A).transpose(0, 2, 1) # (k, d, d)
        term = M @ A_inv_T # (k, d, d)
        grad_A = np.sum(inner_prod[:, :, np.newaxis, np.newaxis] * rho[:, :, np.newaxis, np.newaxis] * term[np.newaxis, :, :, :], axis=1) # (k, d, d)
        
        # Update parameters
        v -= learning_rate * grad_v
        b -= learning_rate * grad_b
        A -= learning_rate * grad_A
        
    return v, A, b
```

**Edge Cases and Pitfalls**
- **Singular Covariance**: If $A_j A_j^T$ becomes singular, the density is undefined. Regularization or constraints on $A$ may be needed [G].
- **High Dimensions**: The Chebyshev initialization is specified for 1D. For $d > 1$, uniform initialization is used [S1, unofficial].
- **Numerical Stability**: Computing the inverse of $A$ and the determinant can be numerically unstable if $A$ is ill-conditioned. Using the Cholesky decomposition or log-determinants is recommended [G].

## Subtopics

### Wasserstein-Fisher-Rao Gradient Flow Optimization
An optimization algorithm for fitting splat models that treats the model parameters as a hierarchical 'distribution over distributions' (a mixing measure $\mu$) [S1, unofficial]. It computes gradient updates in parameter space using Wasserstein-Fisher-Rao gradient flows [S1, unofficial].
- **Steps**:
  1. Interpret splat parameters $(v, A, b)$ as elements of a mixing measure $\mu$ on $\mathbb{R}^p \times BW_\rho(\mathbb{R}^d)$ [S1, unofficial].
  2. Define the loss function on the training dataset [S1, unofficial].
  3. Compute the gradient of the loss with respect to $\mu$ using Wasserstein-Fisher-Rao geometry [S1, unofficial].
  4. Update $\mu$ along the gradient flow [S1, unofficial].
- **Comparison**: Differs from optimizing ReLU networks because the first-layer output neurons in Splat models are represented as elements of a Bures-Wasserstein manifold, creating a fundamentally different parameter space geometry [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Each iteration involves computing densities for all $k$ splats and $n$ data points, which is $O(k \cdot n \cdot d^3)$ due to matrix inversions and multiplications [G]. Gradient updates are $O(k \cdot n \cdot d^2)$ or $O(k \cdot d^3)$ depending on implementation [G].
- **Memory Complexity**: $O(k \cdot n)$ to store densities and gradients, plus $O(k \cdot d^2)$ for parameters [G].
- **Performance**: In 1D regression tasks (e.g., fitting a sawtooth function with 1000 samples), splat regression outperforms Haar wavelet decomposition and Chebyshev polynomial interpolation [S1, unofficial].
- **Strengths**: High interpretability, ability to model anisotropic features, unified framework for Gaussian Splatting [S1, unofficial].
- **Limitations**: Optimization geometry is complex (Bures-Wasserstein manifold), initialization sensitivity (Chebyshev init is slightly less performant than others in some cases) [S1, unofficial].
- **When to Use**: Low-dimensional regression, inverse problems, and scenarios requiring interpretable, locally adaptive basis functions [S1, unofficial].
- **When Not to Use**: High-dimensional data where the curse of dimensionality makes density estimation difficult, or when real-time inference is critical and pre-trained models are not available [G].

## Background
Splat Regression was introduced in the paper "Splat Regression Models" (2025) [S1, unofficial]. It lies at the intersection of computer graphics, machine learning, and optimal transport theory [S1, unofficial]. The work recovers 3D Gaussian Splatting as a special case, providing a unified theoretical framework that disambiguates the inverse problem, the model, and the optimization algorithm [S1, unofficial]. It builds on the theory of Wasserstein-Fisher-Rao gradient flows and the Bures-Wasserstein metric [S1, unofficial].

## Sources
[S1] Splat Regression Models, https://doi.org/10.48550/arxiv.2511.14042, fetched 2026-10-26 (unofficial)
