# Cholesky Parameterisation for Gaussian Splats

Also called: Cholesky Decomposition for Covariance, Cholesky-based Covariance Parameterization

## Overview
This method parameterizes the 3D Gaussian covariance matrix using Cholesky decomposition to guarantee positive-definiteness by construction during gradient-based optimization [S1, unofficial]. It stores $D(D+1)/2$ elements per splat (6 for 3D), ensuring the covariance matrix remains valid without requiring post-hoc projection or regularization [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Unconstrained optimization variables representing the Cholesky factor elements and amplitude parameters [S1, unofficial].
*   **Output:** A valid, positive-definite $3 \times 3$ covariance matrix $\Sigma$ and a non-negative amplitude $\alpha$ for each Gaussian splat [S1, unofficial].

**Data Structures:**
For a 3D Gaussian, the covariance matrix $\Sigma$ is factorized as $\Sigma = L L^T$, where $L$ is a lower triangular matrix with positive diagonal entries [G]. The Cholesky parameterization stores the 6 unique elements of $L$ directly in the splat's attribute buffer [S1, unofficial].
$$
L = \begin{bmatrix}
l_{11} & 0 & 0 \\
l_{21} & l_{22} & 0 \\
l_{31} & l_{32} & l_{33}
\end{bmatrix}
$$

**Steps:**
1.  **Initialize Parameters:** Store 6 unconstrained real numbers for the lower triangular Cholesky factor $L$ [S1, unofficial].
2.  **Enforce Diagonal Positivity:** The diagonal elements $l_{ii}$ are parameterized to ensure positivity:
    $$ l_{ii} = \sigma_{min} + \text{softplus}(z_i) $$
    where $z_i$ is the learned unconstrained variable, $\text{softplus}(x) = \ln(1 + e^x)$, and $\sigma_{min}$ is a fixed constant [S1, unofficial].
3.  **Construct Covariance:** Compute $\Sigma = L L^T$ [S1, unofficial].
4.  **Parameterize Amplitude:** The amplitude $\alpha$ is made non-negative using a softplus activation on a learned variable $a$, and is optionally upper-bounded by a configurable maximum $a_{max}$:
    $$ \alpha = \min(\text{softplus}(a), a_{max}) $$
    [S1, unofficial].
5.  **Compute Density:** Evaluate the truncated density function for rendering:
    $$ a_k \max\left(0, \exp\left(-\frac{1}{2}\|L_k^{-1}(x - \mu_k)\|^2\right) - \frac{c_T}{1 - c_T}\right) $$
    where $c_T = \exp(-T/2)$ and $T = 2.75$ standard deviations [S1, unofficial].

**Formulas and Definitions:**
*   $\Sigma = L L^T$: Covariance matrix reconstruction [S1, unofficial].
*   $l_{ii} = \sigma_{min} + \text{softplus}(z_i)$: Diagonal parameterization [S1, unofficial].
*   $\sigma_{min} = 1/\sqrt{12}$ voxels: The minimum standard deviation floor, representing the standard deviation of a uniform voxel [S1, unofficial]. This ensures no splat is narrower than a voxel’s own spread [S1, unofficial].
*   $\alpha = \min(\text{softplus}(a), a_{max})$: Amplitude parameterization with upper bound [S1, unofficial].

**Parameters:**
*   $\sigma_{min}$: Minimum standard deviation floor. Typical value: $1/\sqrt{12}$ voxels [S1, unofficial].
*   $a_{max}$: Maximum amplitude bound. Configurable, not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Precision:** The softplus function can suffer from overflow or underflow for large positive or negative inputs. Use numerically stable implementations (e.g., `log1p(exp(x))` for softplus) [G].
*   **Degenerate Input:** If $l_{ii}$ becomes too small, the Gaussian becomes extremely narrow, potentially causing numerical instability in rasterization. The $\sigma_{min}$ floor prevents splats from becoming narrower than a voxel's spread [G].
*   **Boundary Conditions:** The Cholesky factorization is undefined for non-positive-definite matrices. By construction, this method avoids this issue, but gradient updates must not violate the softplus constraint (which they will not if implemented correctly) [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def softplus(x):
    """Numerically stable softplus activation."""
    return math.log1p(math.exp(x)) if x > 0 else x + math.log1p(math.exp(-x))

def cholesky_covariance_from_params(L_elements, sigma_min=1.0 / math.sqrt(12)):
    """
    Reconstructs a 3x3 covariance matrix from 6 Cholesky elements.
    
    Args:
        L_elements: List or array of 6 floats [l11, l21, l22, l31, l32, l33]
        sigma_min: Minimum standard deviation floor (default: 1/sqrt(12))
        
    Returns:
        Sigma: 3x3 list of lists representing the covariance matrix
    """
    l11 = sigma_min + softplus(L_elements[0])
    l21 = L_elements[1]
    l22 = sigma_min + softplus(L_elements[2])
    l31 = L_elements[3]
    l32 = L_elements[4]
    l33 = sigma_min + softplus(L_elements[5])
    
    # Compute Sigma = L @ L.T correctly for lower triangular L
    s11 = l11 * l11
    s12 = l11 * l21
    s13 = l11 * l31
    s22 = l21 * l21 + l22 * l22
    s23 = l21 * l31 + l22 * l32
    s33 = l31 * l31 + l32 * l32 + l33 * l33
    
    Sigma = [[s11, s12, s13],
             [s12, s22, s23],
             [s13, s23, s33]]
    return Sigma

def compute_amplitude(amplitude_log, a_max=None):
    """
    Computes non-negative amplitude with optional upper bound.
    
    Args:
        amplitude_log: Float containing log-amplitude
        a_max: Optional maximum amplitude bound
        
    Returns:
        alpha: Float representing the amplitude
    """
    alpha = softplus(amplitude_log)
    if a_max is not None:
        alpha = min(alpha, a_max)
    return alpha
```

## Subtopics

### [Spatial-Orthogonal Cholesky Parameterization](9292-spatial-orthogonal-cholesky-parameterization.md)
Combines Cholesky factorization with skew-symmetric rotation matrices to preserve explicit 3D spatial interpretability. It is used in Universal Beta Splatting (UBS) for cross-dimensional correlations.

### [Half-Precision Rasterization with Cholesky Covariance and Local Coordinates](23038-half-precision-rasterization-with-cholesky-covariance-and-lo.md)
Optimizes rasterization for fp16 by using Cholesky factors to prevent numerical instability and overflow. It builds on this method to ensure positive-definiteness while prioritizing memory efficiency.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Strengths:** Guarantees positive-definiteness by construction, simplifying optimization [S1, unofficial].
*   **Limitations:** Loses explicit spatial rotation structure compared to quaternion-based methods [G].
*   **When to Use:** When positive-definiteness is critical and explicit rotation parameterization is not required [G].
*   **When Not to Use:** When explicit control over rotation is needed, or when generalizing to dimensions beyond 3D where quaternion parameterization is more natural [G].

## Background
This method is described in the Luxar paper, which applies Gaussian splatting to microscopy and multidimensional scientific data visualization [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
