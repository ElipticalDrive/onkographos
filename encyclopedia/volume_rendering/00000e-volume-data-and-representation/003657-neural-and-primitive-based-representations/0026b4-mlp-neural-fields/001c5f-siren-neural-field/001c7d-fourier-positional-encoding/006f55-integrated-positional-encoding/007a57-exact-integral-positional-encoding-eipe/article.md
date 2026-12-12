# Exact Integral Positional Encoding (EIPE)

Also called: Exact Integral Positional Encoding (EIPE) for Sine/Cosine

## Overview
Exact Integral Positional Encoding (EIPE) computes the exact integral of sine and cosine positional encoding functions over a pyramidal frustum, providing a precise volumetric feature representation for neural radiance fields [S1]. It sets itself apart from its parent, Integrated Positional Encoding (IPE), by using a closed-form determinant-based solution derived via the divergence theorem, which ensures numerical stability and accuracy for elongated frustums and distant objects where IPE approximations degrade [S1].

## How it works
**Inputs:**
- A pyramidal frustum defined by a set of triangular faces $\mathcal{T}$ [S1].
- For each triangle $\tau \in \mathcal{T}$, the vertices $\mathbf{P}_{\tau,0}, \mathbf{P}_{\tau,1}, \mathbf{P}_{\tau,2}$ and the outward normal $\mathbf{N}_\tau$ [S1].
- The positional encoding frequency level $l$ [S1].
- The coordinate index $k \in \{0, 1, 2\}$ corresponding to the $x, y, z$ axis [S1].

**Outputs:**
- The integral of the positional encoding function over the frustum volume [S1]. For sine: $I_{\sin}$. For cosine: $I_{\cos}$.

**Data Structures:**
- $\mathbf{X}_\tau$: A $3 \times 3$ matrix where columns are the vertex coordinates of triangle $\tau$: $\mathbf{X}_\tau = [\mathbf{P}_{\tau,0} \quad \mathbf{P}_{\tau,1} \quad \mathbf{P}_{\tau,2}]$ [S1].
- $\mathbf{e}_k$: The canonical basis vector in $\mathbb{R}^3$ for the $k$-th coordinate (e.g., $[1, 0, 0]^\top$ for $x$) [S1].
- $\mathbf{1}$: A column vector $[1, 1, 1]^\top$ [S1].

**Formulas:**
The integral is computed by summing contributions from each triangular face $\tau$ of the frustum boundary [S1].

For the sine function $\sin(2^l x_k)$:
$$ \iiint \sin(2^l \mathbf{x}_k) dV = \frac{1}{2^{3l}} \sum_{\tau \in \mathcal{T}} \sigma_{k,\tau} \mathbf{N}_\tau \cdot \mathbf{e}_k $$

For the cosine function $\cos(2^l x_k)$:
$$ \iiint \cos(2^l \mathbf{x}_k) dV = \frac{1}{2^{3l}} \sum_{\tau \in \mathcal{T}} \xi_{k,\tau} \mathbf{N}_\tau \cdot \mathbf{e}_k $$

The coefficients $\sigma_{k,\tau}$ and $\xi_{k,\tau}$ are calculated using determinants [S1]:

$$ \sigma_{k,\tau} = \frac{\det([\mathbf{1} \quad \mathbf{X}_\tau^\top \mathbf{e}_k \quad \cos(2^l \mathbf{X}_\tau^\top \mathbf{e}_k)])}{\det([\mathbf{1} \quad \mathbf{X}_\tau^\top \mathbf{e}_k \quad (\mathbf{X}_\tau^\top \mathbf{e}_k)^{\circ 2}])} $$

$$ \xi_{k,\tau} = -\frac{\det([\mathbf{1} \quad \mathbf{X}_\tau^\top \mathbf{e}_k \quad \sin(2^l \mathbf{X}_\tau^\top \mathbf{e}_k)])}{\det([\mathbf{1} \quad \mathbf{X}_\tau^\top \mathbf{e}_k \quad (\mathbf{X}_\tau^\top \mathbf{e}_k)^{\circ 2}])} $$

Where:
- $\mathbf{X}_\tau^\top \mathbf{e}_k$ is a vector containing the $k$-th coordinates of the three vertices of triangle $\tau$ [S1]. Let this vector be $\mathbf{x}_\tau = [x_{\tau,0}, x_{\tau,1}, x_{\tau,2}]^\top$ [S1].
- $(\cdot)^{\circ 2}$ denotes element-wise squaring [S1].
- The denominator $\det([\mathbf{1} \quad \mathbf{x}_\tau \quad \mathbf{x}_\tau^{\circ 2}])$ is non-zero if the vertices have distinct $k$-coordinates [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_eipe_coefficients(vertices_k, l):
    """
    Computes sigma and xi coefficients for a single triangle's projection on axis k.
    
    Args:
        vertices_k: Array of shape (3,) containing the k-th coordinates of the 3 vertices.
        l: Frequency level integer.
        
    Returns:
        sigma: Coefficient for sine integral.
        xi: Coefficient for cosine integral.
    """
    ones = np.ones(3)
    x_sq = vertices_k ** 2
    A = np.column_stack((ones, vertices_k, x_sq))
    cos_vals = np.cos((2 ** l) * vertices_k)
    B_sigma = np.column_stack((ones, vertices_k, cos_vals))
    sin_vals = np.sin((2 ** l) * vertices_k)
    C_xi = np.column_stack((ones, vertices_k, sin_vals))
    det_A = np.linalg.det(A)
    det_B = np.linalg.det(B_sigma)
    det_C = np.linalg.det(C_xi)
    # If det_A is zero, vertices are collinear on axis k, leading to singularity.
    # This case is handled by the Exact Indeterminate Positional Encoding variant.
    sigma = det_B / det_A
    xi = -det_C / det_A
    return sigma, xi

def integrate_eipe(frustum_faces, l, k):
    """
    Computes the exact integral of PE over a frustum.
    
    Args:
        frustum_faces: List of triangles. Each triangle is a dict or object with:
                       'vertices': Array of shape (3, 3) (3 vertices, 3 coords)
                       'normal': Array of shape (3,)
        l: Frequency level.
        k: Coordinate index (0, 1, or 2).
        
    Returns:
        integral_sin: The computed sine integral.
        integral_cos: The computed cosine integral.
    """
    total_sin = 0.0
    total_cos = 0.0
    scale_factor = 1.0 / (2 ** (3 * l))
    
    for face in frustum_faces:
        vertices = face['vertices']
        normal = face['normal']
        vertices_k = vertices[:, k]
        sigma, xi = compute_eipe_coefficients(vertices_k, l)
        normal_k = normal[k]
        total_sin += sigma * normal_k
        total_cos += xi * normal_k
        
    return total_sin * scale_factor, total_cos * scale_factor
```

**Edge Cases and Pitfalls:**
- **Singularity:** If two or more triangle vertices share the same coordinate along axis $k$, the denominator $\det([\mathbf{1} \quad \mathbf{x}_\tau \quad \mathbf{x}_\tau^{\circ 2}])$ becomes zero, causing numerical instability [S1]. The Exact Indeterminate Positional Encoding variant handles these degenerate configurations [S1].
- **Numerical Underflow:** For very small frustum lengths ($\delta_i = 5 \times 10^{-4}$) and small mean positions ($\mu_t$), numerical underflow errors may occur [S1].
- **Elongated Frustums:** EIPE is more robust to frustum elongations than IPE, though extreme elongations can still pose challenges [S1].

## Subtopics

### [Exact Indeterminate Positional Encoding (EIPE) for Indeterminate Cases](24446-exact-indeterminate-positional-encoding-eipe-for-indetermina.md)
This variant provides a robust method to compute valid values for the EIPE variance parameter $\sigma_{x,\tau}$ and mean parameter $\xi_{x,\tau}$ when two or more triangle vertices share the same coordinate. It resolves the mathematical indetermination that occurs in the standard EIPE formula when the denominator approaches zero due to coincident vertices. It sets itself apart from the parent method by handling degenerate geometric configurations where the general closed-form solution fails, ensuring numerical stability without resorting to approximations.

## Operating characteristics
**Time and Memory Complexity:**
The complexity is linear with respect to the number of triangular faces in the frustum boundary, as it requires iterating over each face and computing a constant-time determinant (3x3 matrix) [S1]. Memory usage is minimal, storing only the vertex coordinates and normals [S1].

**Measured Performance:**
EIPE is more robust to frustum elongations than IPE, making it a more reliable parameterization for distant objects, such as in the bicycle scene [S1]. The IPE approximation is precise for frustums near the camera (small $\mu_t$) but degrades as distance increases [S1]. Rapid changes in IPE are observed for small variations in the length of the frustum, particularly for higher frequencies (e.g., $L=3$ vs $L=4$), which may be undesirable [S1]. The error magnitude of IPE is a periodic function bounded by lines growing proportional to $L$, and the error frequency is also proportional to $L$ [S1].

**Strengths and Limitations:**
Exact calculation avoids approximation errors inherent in IPE [S1]. EIPE is robust to elongated frustums and distant objects [S1]. Computationally more expensive than IPE due to determinant calculations [S1]. Still susceptible to numerical underflow for extremely small frustums [S1]. Requires handling of indeterminate cases via variants [S1].

**When to Use:**
Use EIPE when high precision is required, especially for scenes with distant objects or elongated frustums where IPE approximations fail [S1]. Use the indeterminate variant when degenerate triangles (coincident vertices) are present [S1].

**When Not to Use:**
Avoid if computational efficiency is paramount and the scene consists of small, compact frustums near the camera, where IPE is sufficiently accurate and faster [S1].

## Background
EIPE was introduced in the paper "Exact-NeRF: An Exploration of a Precise Volumetric Parameterization for Neural Radiance Fields" [S1]. It builds upon the concept of Integrated Positional Encoding (IPE) [S1] by providing an exact analytical solution to the volume integral of positional encoding functions, addressing the inaccuracies of the Gaussian approximation used in IPE [S1].

## Sources
[S1] Exact-NeRF: An Exploration of a Precise Volumetric Parameterization for Neural Radiance Fields, http://arxiv.org/abs/2211.12285v2, fetched 2026-10-27
