# Occupancy Region Derivation & ϵ-Intersection Criterion

Also called: Adaptive Threshold Intersection, Elliptic Occupancy Region

## Overview
This method defines a robust geometric intersection test between 3D Gaussian splats by deriving an elliptic occupancy region $\Omega_i$ from the Gaussian kernel's covariance and opacity, rather than relying on strict binary overlap of infinite support [S1]. It solves the problem of robustly determining whether two splats $G_i$ and $G_j$ interact for culling or sorting purposes, avoiding false negatives from minor misalignments or numerical precision issues [S1]. It differs from standard bounding-box culling by using a shape-aware elliptic boundary and an $\epsilon$-tolerance for contact detection, providing a balance between geometric accuracy and computational efficiency [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Set of $N$ 3D Gaussians $\{G_i\}_{i=1}^N$ [S1]. Each $G_i$ is defined by mean $p_i$, rotation matrix $R_i = [r_1, r_2, r_3]$, scale parameters $\sigma_1, \sigma_2$, opacity $\alpha_i$, and normal $n_i$ [S1].
*   Intersection tolerance $\epsilon > 0$ [S1].
*   Minimum rendering contribution threshold $c = 1/255$ [S1].
*   Adaptive threshold parameter $\bar{V}_{ip}$ (passed through a sigmoid) [S1].

**Outputs:**
*   For any pair $(i, j)$, a boolean indicating intersection: `True` if $\delta_{ij} \le \epsilon$, `False` otherwise [S1].
*   The elliptic occupancy region $\Omega_i$ definition for each Gaussian [S1].

### Data Structures
The method operates on the standard Gaussian attributes defined in [Rendering Implementation and Acceleration](21069-rendering-implementation-and-acceleration.md) [S1]. No additional complex data structures are required for the core definition, though practical implementation may use spatial hashing or fixed-radius search to accelerate pair queries [S1].

### Steps and Formulas

1.  **Compute Adaptive Threshold $T_i$**
    Calculate the threshold $T_i$ that defines the boundary of the occupancy region based on opacity and an adaptive value:
    $$
    T_i := \max \left( \bar{V}_{ip}, \ln \frac{c}{\alpha_i} \right)
    $$
    where $\bar{V}_{ip}$ is the adaptive threshold, $\alpha_i$ is the opacity, and $c = 1/255$ [S1]. Entries with $\alpha_i < c$ are discarded, ensuring $\lambda_i$ is strictly positive [S1].

2.  **Derive Shape Parameter $\lambda_i$**
    Compute the squared Mahalanobis distance threshold:
    $$
    \lambda_i := -2 \ln(T_i)
    $$
    [S1]

3.  **Define Elliptic Occupancy Region $\Omega_i$**
    **Define Elliptic Occupancy Region $\Omega_i$** [S1]. The region $\Omega_i$ is the set of points $x$ satisfying the Gaussian kernel inequality within the plane orthogonal to the normal [S1]. In the local coordinate system $\xi = R_i^\top (x - p_i) = (\xi_1, \xi_2, 0)^\top$, the condition is:
    $$
    \frac{\xi_1^2}{\sigma_1^2} + \frac{\xi_2^2}{\sigma_2^2} < \lambda_i
    $$
    Equivalently, in global coordinates using the Moore–Penrose pseudoinverse $\Sigma_i^+$ of the rank-2 covariance matrix $\Sigma_i$:
    $$
    (x - p_i)^\top \Sigma_i^+ (x - p_i) < \lambda_i, \quad \xi_3 = 0
    $$
    [S1]
    
    Parametrically, $\Omega_i$ is expressed as:
    $$
    \Omega_i = \left\{ p_i + \sqrt{\lambda_i} \rho (\sigma_1 \cos \theta \, r_1 + \sigma_2 \sin \theta \, r_2) \mid \rho \in [0, 1), \theta \in (0, 2\pi] \right\}
    $$
    where $r_1, r_2$ are the orthonormal in-plane directions from $R_i$ [S1].

4.  **Compute Normal-wise Offset $\delta_{ij}$**
    **Compute Normal-wise Offset $\delta_{ij}$** [S1]. To determine intersection between $\Omega_i$ and $\Omega_j$, define the normal-wise offset $\delta_{ij}$ as the minimum translation distance $t$ along the normal $n_i$ required for $\Omega_j$ to touch $\Omega_i$:
    $$
    \delta_{ij} := \inf_{t \in \mathbb{R}} |t| \quad \text{such that} \quad \Omega_i \cap (\Omega_j - t n_i) \neq \emptyset
    $$
    [S1]
    
    If the splats already intersect, $\delta_{ij} = 0$ [S1]. If no translation along $n_i$ can produce contact, $\delta_{ij} = +\infty$ [S1].

5.  **Evaluate Intersection**
    Declare that $G_i$ and $G_j$ intersect if:
    $$
    \delta_{ij} \le \epsilon
    $$
    [S1]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_occupancy_params(p_i, R_i, sigma_1, sigma_2, alpha_i, V_bar_ip, c=1/255):
    """
    Computes the parameters defining the elliptic occupancy region for a single Gaussian.
    """
    T_i = max(V_bar_ip, np.log(c / alpha_i))
    lambda_i = -2 * np.log(T_i)
    r1 = R_i[:, 0]
    r2 = R_i[:, 1]
    n_i = R_i[:, 2]
    a_i = np.sqrt(lambda_i) * sigma_1
    b_i = np.sqrt(lambda_i) * sigma_2
    return lambda_i, r1, r2, n_i, a_i, b_i

def transform_to_local_frame(x_global, p_i, r1, r2, n_i, a_i, b_i):
    """
    Transforms a global point to the local coordinate frame of Gaussian i.
    Returns (X, Y, Z) where Z is the distance along the normal.
    """
    X = np.dot(x_global - p_i, r1) / a_i
    Y = np.dot(x_global - p_i, r2) / b_i
    Z = np.dot(x_global - p_i, n_i)
    return X, Y, Z

def check_intersection(p_i, R_i, sigma_1, sigma_2, alpha_i, V_bar_ip,
                       p_j, R_j, sigma_1_j, sigma_2_j, alpha_j, V_bar_ip_j,
                       epsilon, num_samples=64):
    """
    Checks if Gaussian i and j intersect using the epsilon-intersection criterion.
    Implements the numerical approximation of delta_ij by sampling Omega_j's boundary.
    """
    lambda_i, r1_i, r2_i, n_i, a_i, b_i = compute_occupancy_params(p_i, R_i, sigma_1, sigma_2, alpha_i, V_bar_ip)
    lambda_j, r1_j, r2_j, n_j, a_j, b_j = compute_occupancy_params(p_j, R_j, sigma_1_j, sigma_2_j, alpha_j, V_bar_ip_j)

    thetas = np.linspace(0, 2 * np.pi, num_samples, endpoint=False)
    min_Z = np.inf

    for theta in thetas:
        # Point on boundary of Omega_j (rho=1)
        xi_j = np.sqrt(lambda_j) * (sigma_1_j * np.cos(theta) * r1_j + sigma_2_j * np.sin(theta) * r2_j)
        x_global = p_j + xi_j

        # Transform to local frame of i to get normalized coordinates
        X, Y, Z = transform_to_local_frame(x_global, p_i, r1_i, r2_i, n_i, a_i, b_i)

        # Check if point lies within the unit disk projection of Omega_i
        if X**2 + Y**2 <= 1.0:
            if abs(Z) < min_Z:
                min_Z = abs(Z)

    delta_ij = min_Z
    return delta_ij <= epsilon
```

### Parameters
*   $\epsilon > 0$: Intersection tolerance [S1].
*   $c = 1/255$: Minimum rendering contribution threshold [S1].
*   $\bar{V}_{ip}$: Adaptive threshold, passed through a sigmoid [S1].

### Edge Cases and Pitfalls
*   **Opacity below threshold:** Gaussians with $\alpha_i < c$ are discarded, so $\lambda_i$ is strictly positive [S1].
*   **Infinite offset:** If no translation along $n_i$ can produce contact, $\delta_{ij} = +\infty$ [S1].
*   **Numerical approximation:** The exact infimum in $\delta_{ij}$ is approximated by sampling points on the boundary of $\Omega_j$ and finding the minimum $|Z|$ in the local frame of $\Omega_i$ [S1]. The exact number of samples is implementation-dependent [G].
*   **Rank-2 covariance:** The covariance matrix is rank-2 (scale $\sigma_3=0$), requiring the Moore–Penrose pseudoinverse $\Sigma_i^+$ [S1].

## Subtopics

### Data Compression and Storage Optimization
*   **What it is:** Techniques to reduce the memory footprint of Gaussian attributes.
*   **Difference:** Focuses on storage size rather than geometric intersection logic.
*   **When to choose:** When VRAM is limited.
*   **Link:** [Data Compression and Storage Optimization](12943-data-compression-and-storage-optimization.md)

### Hardware and Computational Acceleration
*   **What it is:** GPU-specific optimizations for rasterization.
*   **Difference:** Focuses on execution speed rather than geometric culling criteria.
*   **When to choose:** For high-performance rendering.
*   **Link:** [Hardware and Computational Acceleration](16214-hardware-and-computational-acceleration.md)

### Gaussian Piling
*   **What it is:** A method for handling overlapping Gaussians.
*   **Difference:** Focuses on blending order and depth handling rather than intersection detection.
*   **When to choose:** When accurate depth sorting is critical.
*   **Link:** [Gaussian Piling](19322-gaussian-piling.md)

### Parallel Differentiable Rasterization
*   **What it is:** GPU kernel implementation for differentiable rendering.
*   **Difference:** Focuses on gradient computation and parallel execution.
*   **When to choose:** For training differentiable models.
*   **Link:** [Parallel Differentiable Rasterization](19784-parallel-differentiable-rasterization.md)

## Operating characteristics

*   **Time Complexity:** The core intersection test is $O(1)$ per pair if $\delta_{ij}$ is computed exactly, but the numerical approximation involves sampling $K$ points, making it $O(K)$ per pair [S1]. The sources note that an all-pairs comparison has quadratic complexity, so fixed-radius search is used to reduce it to approximately linear in practice [S1].
*   **Memory Complexity:** $O(1)$ additional memory per Gaussian for precomputed parameters ($\lambda_i, r_1, r_2, n_i, a_i, b_i$) [S1].
*   **Strengths:** Robust to minor misalignments via $\epsilon$-tolerance; shape-aware (elliptic) rather than axis-aligned bounding box; avoids strict binary overlap issues [S1].
*   **Limitations:** Numerical approximation of $\delta_{ij}$ may be inaccurate with few samples; requires precomputation of local frame parameters [S1].
*   **When to use:** When robust culling or sorting of Gaussian splats is needed in differentiable rendering pipelines [S1].
*   **When not:** When exact geometric intersection is required without tolerance, or when computational budget is extremely tight and approximate sampling is too costly [G].

## Background

*   **Origin:** The method is described in "Proxy-Free Gaussian Splats Deformation with Splat-Based Surface Estimation" [S1].
*   **History:** It was introduced to provide a surface-preserving adaptation for Gaussian splats, enabling robust intersection detection for deformation and surface estimation tasks [S1].
*   **Usage:** Used in frameworks like SpLap (based on SpikingGS) for efficient intersection queries using fixed-radius search [S1].

## Sources

[S1] Proxy-Free Gaussian Splats Deformation with Splat-Based Surface Estimation, https://doi.org/10.1109/3DV69130.2026.00155, fetched 2026-10-30
