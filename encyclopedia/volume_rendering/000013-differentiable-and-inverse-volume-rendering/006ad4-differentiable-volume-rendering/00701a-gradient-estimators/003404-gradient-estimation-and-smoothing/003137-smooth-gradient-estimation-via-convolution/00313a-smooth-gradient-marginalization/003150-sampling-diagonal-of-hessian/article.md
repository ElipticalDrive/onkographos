# Sampling Diagonal of Hessian

Also called: Diagonal Hessian PDF Derivation

## Overview
Sampling Diagonal of Hessian is a technique for constructing a probability density function (PDF) from the second-order derivative (Hessian) of a Gaussian function, enabling importance sampling of the diagonal elements of the Hessian matrix in differentiable volume rendering [S1]. It sets itself apart from standard gradient estimators by utilizing curvature information (second derivatives) rather than first-order gradients to determine sampling weights, which is particularly relevant for higher-order differentiable rendering and optimization [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** The standard deviation $\sigma$ of the 1D Gaussian $N(\tau_i)$ [S1].
*   **Output:** A Cumulative Distribution Function (CDF) $P^H_{ii}(\tau_i)$ and a scaling constant $\beta$, allowing for the generation of samples $\tau_i$ distributed according to the magnitude of the diagonal Hessian element [S1].

**Data Structures:**
*   No complex data structures are required; the method relies on scalar arithmetic and standard mathematical functions (exponential, square root) [S1].

**Steps:**
1.  **Identify Roots:** Determine the roots of the second-order derivative of the Gaussian. The second-order derivative is zero when $\tau_i = \pm \sigma$ [S1].
2.  **Calculate Scaling Constant $\beta$:** Compute $\beta$ using the first-order gradient of the Gaussian evaluated at $-\sigma$ [S1]. The formula is derived from the requirement that the integral of the positivized PDF over $[-\sigma, \sigma]$ is twice the integral outside this range, ensuring the CDF reaches $1/2$ at $\tau_i = -\sigma$ [S1].
    $$ \beta = \frac{1}{4 \nabla N(-\sigma)} $$
    [S1]
3.  **Construct the PDF:** The PDF for the diagonal Hessian is defined as the absolute value of the scaled second-order derivative:
    $$ p^H_{ii}(\tau_i) = |\beta \nabla^2 N(\tau_i)| $$
    [S1]
    The 1D Gaussian second-order derivative is given by:
    $$ \nabla^2 N(\tau_i) = \left( \frac{1}{\sigma^2} - \frac{\tau_i^2}{\sigma^4} \right) N(\tau_i) $$
    [S1]
4.  **Construct the CDF:** Define the CDF $P^H_{ii}(\tau_i)$ piecewise to ensure it is non-decreasing and integrates to 1 [S1]. The function $\nabla N(\tau_i)$ is the first-order gradient of the Gaussian [S1].
    $$
    P^H_{ii}(\tau_i) =
    \begin{cases}
    \beta \nabla N(\tau_i) & \text{if } \tau_i < -\sigma \\
    \frac{1}{2} + \beta \nabla N(\tau_i) & \text{if } \tau_i \in [-\sigma, \sigma] \\
    1 - \beta \nabla N(\tau_i) & \text{if } \tau_i > \sigma
    \end{cases}
    $$
    [S1]
    *Note:* The source states that for $\tau_i \in [-\sigma, \sigma]$, the function value of the raw gradient term is negative, requiring positivization via the piecewise construction to form a valid CDF [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def gaussian_pdf(t, sigma):
    """Standard 1D Gaussian PDF."""
    return (1.0 / (sigma * math.sqrt(2 * math.pi))) * math.exp(-0.5 * (t / sigma) ** 2)

def gaussian_gradient(t, sigma):
    """First-order derivative of the 1D Gaussian."""
    return -(t / (sigma ** 2)) * gaussian_pdf(t, sigma)

def sample_diagonal_hessian(sigma):
    """
    Samples tau_i from the distribution defined by the diagonal Hessian magnitude.
    Uses inverse transform sampling on the constructed CDF.
    """
    # Step 1: Calculate beta
    grad_neg_sigma = gaussian_gradient(-sigma, sigma)
    beta = 1.0 / (4.0 * grad_neg_sigma)
    
    # Step 2: Generate uniform random number u in [0, 1]
    u = random.uniform(0, 1)
    
    # Step 3: Inverse CDF sampling using bisection [G]
    # We solve CDF(tau) = u for tau using the piecewise definition.
    
    if u < beta * gaussian_gradient(-sigma, sigma):
        # Case 1: tau_i < -sigma
        # Solve beta * grad(tau_i) = u
        tau = bisection(lambda t: beta * gaussian_gradient(t, sigma) - u, -10.0 * sigma, -sigma)
    elif u < 0.5:
        # Case 2: tau_i in [-sigma, sigma]
        # Solve 0.5 + beta * grad(tau_i) = u  =>  beta * grad(tau_i) = u - 0.5
        target = (u - 0.5) / beta
        tau = bisection(lambda t: beta * gaussian_gradient(t, sigma) - target, -sigma, sigma)
    else:
        # Case 3: tau_i > sigma
        # Solve 1 - beta * grad(tau_i) = u  =>  beta * grad(tau_i) = 1 - u
        target = (1.0 - u) / beta
        tau = bisection(lambda t: beta * gaussian_gradient(t, sigma) - target, sigma, 10.0 * sigma)
        
    return tau

def bisection(f, a, b, tol=1e-6, max_iter=100):
    """Standard bisection root finder [G]."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("Function must have opposite signs at endpoints")
    for _ in range(max_iter):
        m = (a + b) / 2.0
        fm = f(m)
        if abs(fm) < tol or (b - a) / 2.0 < tol:
            return m
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return (a + b) / 2.0
```

## Subtopics

### Gram Matrix Accumulation
A related technique used in SplatQ for pruning 3D Gaussians, which computes the Gram matrix $R_b = J_b^T J_b$ and diagonal scores $D_i$ for a block by accumulating outer products of the sampled opacity Jacobian $J_b$ over batches [S2, unofficial]. It differs from Sampling Diagonal of Hessian by operating on the Jacobian of the rendering equation (opacity response) rather than the analytic Hessian of the Gaussian basis function itself [S2, unofficial]. It is chosen when block-wise pruning based on interaction-aware quadratic selection is required [S2, unofficial]. The diagonal score $D_i$ is calculated as $(R_b)_{ii} = \sum_{(v,p) \in P_b} \sum_{q=1}^3 (J_b)_{(v,p,q),i}^2$ [S2, unofficial]. A pitfall is that if no valid pixels are sampled across selected views, the matrix remains zero-initialized [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The derivation of the PDF and CDF is $O(1)$ per sample [S1]. The sampling process itself requires numerical root-finding if a closed-form inverse is not used, which is typically $O(k)$ where $k$ is the number of iterations for convergence [G]. Memory complexity is $O(1)$ as only scalar values are stored [G].

**Measured Performance:**
Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Provides a principled way to sample based on curvature (Hessian), which can be more informative than gradient magnitude for optimization landscapes involving second-order effects [S1].
*   **Limitations:** Requires computing second derivatives. The CDF inversion is not closed-form, necessitating numerical methods which can be slower and less stable than direct sampling from standard distributions [S1].

**When to use/not use:**
Use when higher-order differentiable rendering or Hessian-based optimization (e.g., Adahessian) is employed [S1]. Not suitable for first-order gradient estimators where standard gradient-based sampling suffices [S1].

## Background
The method originates from the paper "Stochastic Gradient Estimation for Higher-Order Differentiable Rendering" [S1]. It builds upon the concept of marginalizing the probability density function over dimensions to sample individual components of a multi-dimensional Gaussian gradient [S1]. The derivation relies on the properties of the Gaussian second-order derivative, specifically its roots at $\pm \sigma$ and its symmetry [S1].

## Sources
[S1] Stochastic Gradient Estimation for Higher-Order Differentiable Rendering, https://doi.org/10.1109/iccv51701.2025.02618, fetched 2026-10-29
[S2] SplatQ: Interaction-Aware Pruning of 3D Gaussian Splatting via Quadratic Selection, https://arxiv.org/abs/2610.13503, fetched 2026-10-29 (unofficial)
