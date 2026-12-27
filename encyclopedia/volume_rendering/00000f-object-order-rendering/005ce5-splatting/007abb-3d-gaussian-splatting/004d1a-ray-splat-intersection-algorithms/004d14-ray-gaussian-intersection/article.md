# Ray-Gaussian Intersection

Also called: 1D Gaussian projection along camera ray, VoGE Ray Tracing

## Overview
Ray-Gaussian Intersection computes the contribution of a 3D Gaussian primitive along a viewing ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{v}$ by projecting the 3D covariance and center onto the ray, reducing the 3D density to a 1D Gaussian function [S1]. This reduction enables exact integration or sampling along the ray parameter $t$ [S1]. It operates directly on the analytic Gaussian form, differing from [QuadBox](9231-quadbox.md) which uses bounding volumes, and from [3D Gaussian Ray Tracing](8101-3d-gaussian-ray-tracing.md) which focuses on different traversal strategies [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- $\mathbf{p} \in \mathbb{R}^3$: The mean (center) of the 3D Gaussian [S1].
- $\boldsymbol{\Sigma} \in \mathbb{R}^{3 \times 3}$: The covariance (or precision) matrix of the 3D Gaussian [S1].
- $\mathbf{v} \in \mathbb{R}^3$: The direction vector of the camera ray [S1].

**Outputs:**
- $t_i \in \mathbb{R}$: The signed distance along the ray where the Gaussian density is maximized [S1].
- $k_i \in \mathbb{R}$: The curvature (inverse variance) of the projected 1D Gaussian along the ray [S1].

### Data Structures
In batched implementations, inputs are stored as `isigmas` (M, 3, 3), `mus` (M, 3), and `rays` (N, 3) [S2, unofficial]. Outputs are stored as `total_len` (N, M), `total_act` (N, M), and `total_dsd` (N, M) [S2, unofficial].

### Steps and Formulas
The core operation projects the 3D Gaussian onto the 1D ray space [S1]. Along the ray $\mathbf{r}(t) = \mathbf{o} + t\mathbf{v}$, the density becomes $\rho(t) = \exp(-k_i (t - t_i)^2)$ [S1].

**1. Compute the intersection point $t_i$:**
The point $t_i$ where the density is maximized is found by solving for the minimum of the quadratic form [S1]:
$$ t_i = \frac{\mathbf{p}^T \boldsymbol{\Sigma}^{-1} \mathbf{v}}{\mathbf{v}^T \boldsymbol{\Sigma}^{-1} \mathbf{v}} $$

**2. Compute the curvature $k_i$:**
The curvature term, which represents the inverse variance of the projected 1D Gaussian, is given by [S1]:
$$ k_i = \mathbf{v}^T \boldsymbol{\Sigma}^{-1} \mathbf{v} $$

**Alternative Formulation (VoGE/Innerdot3d):**
Some implementations compute intermediate quadratic forms to facilitate gradient backpropagation without explicit matrix inversion in the forward pass [S2, unofficial]. These intermediate values are:
$$ k_{\sigma k} = \mathbf{r}^T \boldsymbol{\Sigma} \mathbf{r} $$
$$ m_{\sigma k} = \boldsymbol{\mu}^T \boldsymbol{\Sigma} \mathbf{r} $$
$$ m_{\sigma m} = \boldsymbol{\mu}^T \boldsymbol{\Sigma} \boldsymbol{\mu} $$
Note that in this formulation, the input matrix $\boldsymbol{\Sigma}$ is used directly in the quadratic forms, which in standard Gaussian rendering represents the precision matrix $\boldsymbol{\Sigma}^{-1}$ [S1][S2, unofficial]. The code calculates:
$$ \text{total\_len} = \frac{m_{\sigma k}}{k_{\sigma k}} $$
$$ \text{total\_act} = m_{\sigma m} - \frac{m_{\sigma k}^2}{k_{\sigma k}} $$
$$ \text{total\_dsd} = k_{\sigma k} $$
Here, `total_len` corresponds to $t_i$, `total_dsd` corresponds to $k_i$, and `total_act` represents the activation metric [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def ray_gaussian_intersection(p: np.ndarray, Sigma: np.ndarray, v: np.ndarray) -> tuple:
    """
    Computes intersection point t_i and curvature k_i for a 3D Gaussian along a ray.
    Follows the standard formulation [S1].
    """
    # Ensure unit direction vector [G]
    v_norm = np.linalg.norm(v)
    if v_norm < 1e-9:
        return 0.0, 0.0
    v = v / v_norm

    # Compute inverse covariance matrix
    Sigma_inv = np.linalg.inv(Sigma)

    # Compute curvature k_i = v^T * Sigma_inv * v
    k_i = float(v @ (Sigma_inv @ v))

    # Guard against division by zero [G]
    if k_i < 1e-9:
        return 0.0, 0.0

    # Compute intersection point t_i = (p^T * Sigma_inv * v) / k_i
    numerator = float(p @ (Sigma_inv @ v))
    t_i = numerator / k_i

    return t_i, k_i

def ray_gaussian_intersection_batched(p_batch: np.ndarray, Sigma_batch: np.ndarray, v_batch: np.ndarray) -> tuple:
    """
    Batched forward pass matching VoGE layout [S2, unofficial].
    Computes total_len, total_act, total_dsd for N rays and M Gaussians.
    """
    # Normalize rays [G]
    v_norms = np.linalg.norm(v_batch, axis=1, keepdims=True)
    v_norms = np.maximum(v_norms, 1e-9)
    v_unit = v_batch / v_norms

    # Compute quadratic forms directly on the input matrix [S2, unofficial]
    # Note: In standard Gaussian rendering, this matrix represents the precision (inverse covariance) [S1]
    # k_sig_k = v^T * Sigma * v  -> Shape (N, M)
    temp = np.einsum('mij,nj->mni', Sigma_batch, v_unit)
    total_dsd = np.einsum('nj,mjn->nm', v_unit, temp)

    # m_sig_k = p^T * Sigma * v -> Shape (N, M)
    numerator = np.einsum('mj,mjn->nm', p_batch, temp)

    # Avoid division by zero [G]
    safe_dsd = np.maximum(total_dsd, 1e-9)
    total_len = numerator / safe_dsd

    # m_sig_m = p^T * Sigma * p -> Shape (M,)
    temp_p = np.einsum('mij,mj->mi', Sigma_batch, p_batch)
    m_sig_m = np.einsum('mi,mi->m', temp_p, p_batch)
    m_sig_m = m_sig_m[np.newaxis, :]

    # total_act = m_sig_m - m_sig_k^2 / k_sig_k
    total_act = m_sig_m - (numerator ** 2) / safe_dsd

    return total_len, total_act, total_dsd

# Backward pass gradients as defined in [S2, unofficial]:
# grad_k_sig_k = (grad_total_len * m_sig_k - grad_total_act * m_sig_k) / k_sig_k^2 + grad_total_dsd
# grad_m_sig_k = (grad_total_len - 2 * grad_total_act * m_sig_k) / k_sig_k
# grad_m_sig_m = grad_total_act
# These gradients are propagated back to the input buffers via the Innerdot3dBackward operation [S2, unofficial].
```

### Edge Cases and Pitfalls
- **Degenerate Direction:** If the ray direction $\mathbf{v}$ is near-zero or orthogonal to the Gaussian's principal axes, the denominator $\mathbf{v}^T \boldsymbol{\Sigma}^{-1} \mathbf{v}$ approaches zero, requiring a guard to prevent division by zero [G].

## Operating characteristics
- **Time Complexity:** $O(N \cdot M)$ for $N$ rays and $M$ Gaussians, computed in parallel across thread blocks [S2, unofficial].
- **Memory Complexity:** $O(N \cdot M)$ to store the intermediate `total_len`, `total_act`, and `total_dsd` tensors [S2, unofficial].

## Background
The method originates from the 3D Gaussian Splatting formulation [S1]. The analytical derivation of the 1D Gaussian projection along the ray is detailed in [S1], which references "Approximate Differentiable Rendering with Algebraic Surfaces" for proof details. The formulation has been adopted in implementations such as VoGE for efficient batched computation [S2, unofficial].

## Sources
[S1] GVKF: Gaussian Voxel Kernel Functions for Highly Efficient Surface Reconstruction in Open Scenes, https://doi.org/10.52202/079017-3328, fetched 2026-10-26
[S2] Angtian/VoGE, https://github.com/Angtian/VoGE, fetched 2026-11-03 (unofficial)
