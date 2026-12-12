# SART Proximal Operator

Also called: Modified SART, SART with Proximal Term

## Overview
The SART Proximal Operator is an iterative solver for tomographic reconstruction that incorporates prior information and regularization into the Simultaneous Algebraic Reconstruction Technique (SART) framework [S2, unofficial]. It solves the least-squares problem defined by the proximal operator of the data fidelity term, allowing the inclusion of an initial volume estimate $u$ [S1]. Unlike standard SART, which initializes the volume to zero and lacks an auxiliary variable, this method maintains an auxiliary variable $y$ to handle the proximal term, enabling the solution of augmented systems [S2, unofficial]. It builds on [Simultaneous Algebraic Reconstruction Technique (SART)](10119-simultaneous-algebraic-reconstruction-technique-sart.md) by modifying the update equations to account for the shift introduced by the prior $u$ [S2, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
*   $A \in \mathbb{R}^{m \times n}$: Forward projection operator matrix, where $m$ is the number of projection pixels and $n$ is the number of voxels [S2, unofficial].
*   $p \in \mathbb{R}^m$: Original projection measurements [S2, unofficial].
*   $u \in \mathbb{R}^n$: Input volume estimate or prior [S2, unofficial].
*   $\lambda \in \mathbb{R}$: Regularization parameter [S2, unofficial].
*   $\alpha \in \mathbb{R}$: Relaxation coefficient [S1].
*   $T$: Total number of outer iterations [S2, unofficial].
*   $S_1, \dots, S_N$: Partition of the projection data into subsets (projections) [S2, unofficial].

**Outputs:**
*   $x \in \mathbb{R}^n$: The reconstructed volume [S2, unofficial].

### Data Structures
*   $x \in \mathbb{R}^n$: Volume reconstruction array [S2, unofficial].
*   $y \in \mathbb{R}^m$: Auxiliary variable array, where $m$ is the total number of projection pixels [S2, unofficial].
*   $A$: The projection matrix is not stored explicitly. It is accessed procedurally via forward projection operations to avoid infeasible memory costs [S1].
*   $p$: Projection data array [S2, unofficial].

### Formulas
The method solves the proximal operator problem:
$$ \text{prox}_{\mu F}(u) = \arg \min_v \left( \frac{1}{2} \|Wv - p\|^2 + \frac{1}{2\mu} \|v - u\|^2 \right) $$
with the analytical solution involving $(\mu W^T W + I)^{-1} (\mu W^T p + u)$ [S1]. The implementation uses SART to solve this system procedurally [S1].

The algorithm operates on scaled variables $\tilde{p} = \sqrt{2\lambda} p$ and $\tilde{A} = \sqrt{2\lambda} A$ [S2, unofficial]. The residual term $c_i^{(t)}$ for projection $i$ in subset $S$ at iteration $t$ is:
$$ c_i^{(t)} = \frac{\tilde{p}_i - \sum_k \tilde{a}_{ik} x_k^{(t)} - y_i^{(t)}}{\sum_k \tilde{a}_{ik} + 1} $$
Substituting the scaled variables:
$$ c_i^{(t)} = \frac{\sqrt{2\lambda} p_i - \sqrt{2\lambda} \sum_k a_{ik} x_k^{(t)} - y_i^{(t)}}{\sqrt{2\lambda} \sum_k a_{ik} + 1} $$
The updates for $y$ and $x$ are:
$$ y_j^{(t+1)} = y_j^{(t)} + \alpha c_j^{(t)} \quad \text{for } j \in S $$
$$ x_j^{(t+1)} = x_j^{(t)} + \alpha \frac{\sum_{i \in S} c_i^{(t)} a_{ij}}{\sum_{i \in S} a_{ij}} \quad \text{for } j = 1 \dots n $$
Note: In the $y$ update, only one index $y_j$ is updated per projection pixel $i$, specifically where $j=i$ in the context of the auxiliary variable mapping [S2, unofficial].

### Parameters
*   $\lambda$: Regularization parameter. Typical values are not specified in the sources [S1][S2, unofficial].
*   $\alpha$: Relaxation coefficient. Typical values are not specified in the sources [S1][S2, unofficial].
*   $T$: Number of outer iterations. Typical values are not specified in the sources [S1][S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_weight(A, i, k):
    """Procedural lookup of the weight a_ik for ray i and voxel k [G]."""
    return A.get_weight(i, k)

def sart_proximal_operator(A, p, u, lambda_param, alpha, T, subsets, m, n):
    """
    Implements the SART Proximal Operator [S2, unofficial].
    Args:
        A: Procedural forward projection operator.
        p: Projection data array of size m.
        u: Initial volume estimate of size n.
        lambda_param: Regularization parameter λ.
        alpha: Relaxation coefficient α.
        T: Number of outer iterations.
        subsets: List of N subsets of projection indices.
        m: Number of projection pixels.
        n: Number of voxels.
    Returns:
        x: Reconstructed volume of size n.
    """
    sqrt_2_lambda = math.sqrt(2 * lambda_param)
    p_scaled = [sqrt_2_lambda * val for val in p]
    
    # Precompute row sums for scaled A: sum_k (sqrt_2_lambda * a_ik)
    row_sums_scaled = [0.0] * m
    for i in range(m):
        s = 0.0
        for k in range(n):
            s += ray_weight(A, i, k)
        row_sums_scaled[i] = sqrt_2_lambda * s
        
    x = list(u)
    y = [0.0] * m
    
    for t in range(1, T + 1):
        for S in subsets:
            # Compute Ax for current x, scaled
            Ax_S = [0.0] * len(S)
            for idx, i in enumerate(S):
                val = 0.0
                for k in range(n):
                    val += ray_weight(A, i, k) * x[k]
                Ax_S[idx] = sqrt_2_lambda * val
            
            # Compute residual c_i^(t)
            c_S = [0.0] * len(S)
            for idx, i in enumerate(S):
                c_S[idx] = (p_scaled[i] - Ax_S[idx] - y[i]) / (row_sums_scaled[i] + 1.0)
            
            # Update y: y_j^(t+1) = y_j^(t) + alpha * c_j^(t) for j in S
            for idx, i in enumerate(S):
                y[i] += alpha * c_S[idx]
            
            # Compute column sums for subset S: sum_{i in S} a_ij
            col_sums_S = [0.0] * n
            for i in S:
                for j in range(n):
                    col_sums_S[j] += ray_weight(A, i, j)
            
            # Compute backprojection: sum_{i in S} c_i^(t) * a_ij
            backproj = [0.0] * n
            for idx, i in enumerate(S):
                c_val = c_S[idx]
                for j in range(n):
                    backproj[j] += c_val * ray_weight(A, i, j)
            
            # Update x: x_j^(t+1) = x_j^(t) + alpha * (backproj[j] / col_sums_S[j])
            for j in range(n):
                denom = col_sums_S[j]
                if denom == 0.0:
                    denom = 1.0
                x[j] += alpha * (backproj[j] / denom)
                    
    return x
```

### Edge Cases and Pitfalls
*   **Memory Usage**: Storing the volume $x$ (e.g., $256^3$ voxels, 4 bytes/voxel = 64 MB) and the auxiliary variable $y$ (e.g., 360 projections of $2000 \times 1500$ pixels, 4 bytes/px $\approx$ 4 GB) requires significant RAM [S2, unofficial]. Total memory can reach $\sim$12 GB if multiple versions are kept [S2, unofficial].
*   **Rank Deficiency**: If the projection matrix $W$ is not full rank, the inverse in the analytical proximal solution is well-conditioned due to the addition of the identity matrix $I$ [S1]. The SART implementation handles this implicitly through the iterative process [G].
*   **Initialization**: Standard SART initializes $x$ to 0. This method initializes $x$ with the prior $u$ [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: Each iteration involves a forward projection and a backprojection, similar to standard SART [S2, unofficial].
*   **Memory Complexity**: $O(n + m)$ for storing $x$ and $y$ [S2, unofficial]. This is higher than standard SART which only requires $O(n)$ [S2, unofficial].
*   **Strengths**: Incorporates prior information $u$ effectively. Avoids explicit storage of the large system matrix $A$ by using procedural projection operations [S1].
*   **Limitations**: Higher memory footprint due to auxiliary variable $y$ [S2, unofficial]. Requires careful tuning of $\lambda$ and $\alpha$ [G].
*   **When to use**: When solving the proximal operator for a data fidelity term in a larger optimization framework, or when prior knowledge of the volume is available [S1][S2, unofficial].
*   **When not to use**: When memory is severely constrained and $m$ is very large, making the storage of $y$ prohibitive [S2, unofficial].

## Background
The SART Proximal Operator was introduced in the context of GPU-accelerated 3D tomographic reconstruction from noisy electron microscopy tilt-series [S1]. It is based on the observation that the proximal operator for the data fidelity term can be solved using SART, which allows for procedural representation of the projection matrix to avoid infeasible memory costs [S1]. The method was further detailed in research on industrial computed tomography using proximal algorithms, where it was compared to standard SART [S2, unofficial]. The approach leverages the well-conditioned nature of the proximal operator's Hessian due to the regularization term [S1].

## Sources
[S1] GPU Accelerated 3D Tomographic Reconstruction and Visualization From Noisy Electron Microscopy Tilt-Series., https://doi.org/10.1109/tvcg.2022.3230445, fetched 2026-10-28
[S2] Industrial Computed Tomography using Proximal Algorithm, https://doi.org/10.25781/kaust-th10i, fetched 2026-10-27 (unofficial)
