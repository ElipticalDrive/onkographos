# Direct Nonlinear CT Reconstruction via Gradient Descent

Also called: Direct Gradient-Based Nonlinear Reconstruction, Direct Inversion of Beer-Lambert Model, Gradient Descent for Nonlinear CT Reconstruction, Nonlinear CT Gradient Descent, Nonlinear Tomographic Reconstruction, Nonlinear Tomography Reconstruction

## Overview
Direct Nonlinear CT Reconstruction solves the inverse problem of computed tomography by optimizing a least-squares loss directly against the nonlinear Beer-Lambert law, bypassing the logarithmic preprocessing step required by linear methods [S1]. Unlike conventional approaches that invert the nonlinearity via $\hat{y}_i = -\ln(1-y_i)$—which becomes numerically unstable near total absorption ($y_i \approx 1$) and causes metal artifacts—this method treats the forward model as a differentiable operator and uses gradient descent to converge to the global optimum despite the problem's nonconvexity [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Raw measurement vector $y \in [0, 1]^m$, where $m$ is the number of rays. Each $y_i$ represents the normalized transmitted X-ray intensity (ratio of detected to source intensity) [S2, unofficial].
*   **Input:** Measurement matrix $A \in \mathbb{R}^{m \times n}$, where $A_{ij}$ represents the path length or weight of the $j$-th voxel along the $i$-th ray. In the theoretical analysis, $A$ is modeled as random Gaussian; in practice, it corresponds to the discretized Radon transform (ray-structured) [S1].
*   **Output:** Reconstructed signal vector $x \in \mathbb{R}^n$, representing the attenuation coefficients of the $n$ voxels [S1].

**Data Structures:**
*   $x$: Dense vector of size $n$.
*   $y$: Dense vector of size $m$.
*   $A$: Sparse or dense matrix of size $m \times n$.

**Forward Model:**
The nonlinear forward projection maps the signal $x$ to the predicted measurements $\hat{y}$ using the Beer-Lambert law:
$$
\hat{y} = 1 - \exp(-Ax)
$$
Here, $Ax$ computes the line integrals representing attenuation, and the exponential term models the Beer-Lambert decay of X-ray intensity [S1][S2, unofficial].

**Loss Function:**
The objective is to minimize the squared error between the raw measurements and the forward model prediction:
$$
L(x) = \frac{1}{2} \| y - (1 - \exp(-Ax)) \|_2^2
$$
This least-squares loss is differentiable and serves as the optimization target [S1].

**Algorithm Steps:**
1.  **Initialization:** Initialize the estimate $z_0 = 0_n$ (a zero vector of dimension $n$) [S1].
2.  **Step Size Calculation:** Determine the initial step size $\mu_1$ based on the unknown true signal norm $\|x\|_2$. In practice, $\|x\|_2$ must be estimated from the measurements $y$ (e.g., via averaging) [S1].
    $$
    \mu_1 = \frac{4 \exp\left(-\frac{\|x\|_2^2}{2}\right)}{\text{erfc}\left(\frac{\|x\|_2}{\sqrt{2}}\right)}
    $$
    where $\text{erfc}$ is the complementary error function [S1].
3.  **Iteration:** For $t = 1, 2, \dots$:
    a. Compute the gradient of the loss with respect to the current estimate $z_{t-1}$:
    $$
    \nabla L(z_{t-1}) = A^\top \left( (1 - \exp(-Az_{t-1})) - y \right) \odot \exp(-Az_{t-1})
    $$
    where $\odot$ denotes element-wise multiplication [G]. The term $(1 - \exp(-Az_{t-1})) - y$ is the residual in measurement space, and $\exp(-Az_{t-1})$ is the Jacobian of the forward model [S1, G].
    b. Update the estimate:
    $$
    z_t = z_{t-1} - \mu_t \nabla L(z_{t-1})
    $$
    c. Update the step size for the next iteration ($t > 1$):
    $$
    \mu_t = \mu e^{-5\|x\|_{\ell_2}}
    $$
    where $\mu \le c$ is a constant bound [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def direct_nonlinear_ct_reconstruction(A, y, x_norm_estimate):
    """
    Reconstructs signal x from raw nonlinear CT measurements y using gradient descent.
    
    Args:
        A (np.ndarray): Measurement matrix of shape (m, n).
        y (np.ndarray): Raw measurements of shape (m,), values in [0, 1].
        x_norm_estimate (float): Estimated L2 norm of the true signal x.
        
    Returns:
        np.ndarray: Reconstructed signal x of shape (n,).
    """
    n = A.shape[1]
    # Initialize z to zero vector
    z = np.zeros(n)
    
    # Calculate initial step size mu_1
    erfc_val = math.erfc(x_norm_estimate / math.sqrt(2))
    mu_1 = (4 * math.exp(-(x_norm_estimate**2) / 2)) / erfc_val
    
    # Base step size constant mu <= c
    mu = 1.0  # Constant bound c; value not specified in sources [S1]
    
    # Number of iterations not specified in sources; determined by convergence tolerance
    max_iter = 1000 
    
    for t in range(1, max_iter + 1):
        # Forward projection: y_hat = 1 - exp(-A @ z)
        Ax = A @ z
        y_hat = 1 - np.exp(-Ax)
        
        # Residual in measurement space
        residual = y_hat - y
        
        # Jacobian of the forward model: diag(exp(-Ax))
        # Gradient = A^T * (residual * exp(-Ax))
        jacobian_term = np.exp(-Ax)
        grad = A.T @ (residual * jacobian_term)
        
        # Update step size
        if t == 1:
            mu_t = mu_1
        else:
            # mu_t = mu * exp(-5 * ||x||_l2)
            mu_t = mu * math.exp(-5 * x_norm_estimate)
            
        # Gradient Descent Update
        z = z - mu_t * grad
        
    return z
```

**Parameters:**
*   $\|x\|_2$: The L2 norm of the true signal. This is required for step size calculation but is a priori unknown. It must be estimated from the measurements $y$ [S1].
*   $\mu$: A constant scaling factor for the step size decay, bounded by a constant $c$ [S1].

**Edge Cases and Pitfalls:**
*   **Numerical Instability of Logarithm:** Conventional methods fail when $y_i \approx 1$ (total absorption) because $\ln(1-y_i)$ approaches $-\infty$. This method avoids this by operating directly on $y$ [S1].
*   **Nonconvexity:** The problem is nonconvex, but gradient descent provably converges to the global optimum if the number of measurements $m$ is sufficiently large (near $n$) [S1].
*   **Step Size Sensitivity:** The step size formula depends on the unknown signal norm, requiring estimation [S1].

## Operating characteristics
*   **Convergence:** Converges to the global optimum at a geometric rate [S1].
*   **Sample Complexity:** Requires a near-minimal number of measurements, on the order of $n$ (the dimension of the signal) [S1]. In compressive sensing settings with structural priors, fewer measurements may suffice [S1].
*   **Strengths:** Eliminates metal artifacts caused by the ill-conditioned logarithmic preprocessing in linear methods. Robust to high-density materials and low-dose scans where $y_i$ is close to 1 [S1].
*   **Limitations:** The optimization is nonconvex. The step size formula depends on the unknown signal norm, requiring estimation. Computationally more expensive per iteration than linear filtered backprojection due to the exponential and matrix-vector multiplications [S1].

## Background
This method was introduced in the paper "Gradient Descent Provably Solves Nonlinear Tomographic Reconstruction" [S1]. It addresses the long-standing issue in CT reconstruction where the Beer-Lambert law's nonlinearity is typically linearized via logarithms, leading to artifacts [S1]. The work proves that direct optimization of the nonlinear model is feasible and globally convergent, challenging the assumption that linearization is necessary for stable reconstruction [S1].

## Sources
[S1] Gradient Descent Provably Solves Nonlinear Tomographic Reconstruction., https://doi.org/10.1109/tit.2026.3677729, fetched 2026-10-27
[S2] Concluding Report: Quantitative Tomography Simulations and Reconstruction Algorithms, https://digital.library.unt.edu/ark:/67531/metadc1402437/?q=tomographic reconstruction, fetched 2026-10-28 (unofficial)
