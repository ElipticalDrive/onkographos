# Cone Discrete Sampling

Also called: IES Cone Sampling

## Overview
Cone Discrete Sampling is a volume rendering technique that alleviates aliasing by defining a ray as a cone that considers pixel size, rather than a single ray [S1]. It integrates features within a series of conical frustums by blending data from the frustum's vertices using distance-dependent weights [S1]. It differs from its parent, [Cone Casting with Inscribed Sphere Sampling](11501-cone-casting-with-inscribed-sphere-sampling.md), by explicitly discretizing the cone into frustums and using vertex-based blending with learnable decay, and from [Local Implicit Ray Function (LIRF) Rendering](19676-local-implicit-ray-function-lirf-rendering.md) by relying on explicit tri-plane featurization and discrete vertex aggregation rather than continuous ray function approximation [G].

## How it works
**Inputs:**
*   Camera parameters (projection center, pixel corners) to cast rays and define frustum geometry [S1].
*   A tri-plane based scene representation with $L$ levels of detail [S1].
*   A set of sample points $\mathbf{x}$ along a ray within a conical frustum [S1].

**Outputs:**
*   A Level-of-Detail (LoD) feature vector $\mathbf{Z}(\mathbf{x})$ for each sample point, which is subsequently passed to an MLP to predict color and signed distance [S1].

**Data Structures:**
*   **Conical Frustum:** Defined by eight vertices $\{\mathbf{x}_v\}_{v=1}^8$ [S1].
*   **Tri-plane Features:** For each vertex $\mathbf{x}_v$, features are projected onto three 2D planes (XY, YZ, XZ) to query base feature vectors $\mathbf{F}_l$ [S1].

**Parameters:**
*   $k$: Learnable weight decay parameter. Initial value is 80 [S1].
*   $\{\tau_l\}_{l=1}^L$: Kernel sizes for Gaussian convolution at each tri-plane level $l$ [S1].
*   $V$: Number of vertices in a conical frustum, fixed at 8 [S1].

**Steps:**

1.  **Frustum Construction:** Divide the ray through the camera pixel into a series of conical frustums [S1].
2.  **Multi-Convolved Featurization:** For each vertex $\mathbf{x}_v$, compute the multi-scale multi-convolved feature $\mathbf{G}_v(\mathbf{x}_v)$ [S1]. Project $\mathbf{x}_v$ onto the tri-planes to query base feature vectors $\mathbf{F}_l$ for each level $l \in \{1, \dots, L\}$ [S1]. Apply 2D Gaussian convolution $\mathcal{G}(\cdot, \tau_l)$ to each $\mathbf{F}_l$ using kernel size $\tau_l$ [S1]. Concatenate the convolved features from all levels:
    $$ \mathbf{G}_v(\mathbf{x}_v) = \bigcup_{l=1}^L \mathcal{G}(\mathbf{F}_l, \tau_l) \quad (5) $$
    where $\bigcup$ denotes concatenation [S1].
3.  **Weight Calculation:** For a sample point $\mathbf{x}$ within the frustum, calculate the blending weight $W(\mathbf{x}, \mathbf{x}_v)$ for each vertex $\mathbf{x}_v$ based on the Euclidean distance:
    $$ W(\mathbf{x}, \mathbf{x}_v) = \exp(-k \|\mathbf{x}_v - \mathbf{x}\|) \quad (4) $$
    The parameter $k$ controls the decay rate and must account for the frustum size; smaller frustums require a more rapid decrease [S1].
4.  **LoD Feature Aggregation:** Compute the final LoD feature $\mathbf{Z}(\mathbf{x})$ by summing the weighted vertex features:
    $$ \mathbf{Z}(\mathbf{x}) = \sum_{v=1}^V W(\mathbf{x}, \mathbf{x}_v) \mathbf{G}_v(\mathbf{x}_v) \quad (6) $$
    where $V=8$ [S1].
5.  **Prediction:** Pass $\mathbf{Z}(\mathbf{x})$ through a shallow 8-layer MLP to predict the signed distance $f$ and feature vector $\Theta$, from which color is derived [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def cone_discrete_sampling(sample_x, frustum_vertices, tri_planes, k, kernel_sizes):
    """
    Computes the LoD feature for a sample point within a conical frustum.
    
    Args:
        sample_x: 3D point (x, y, z) within the frustum.
        frustum_vertices: List of 8 vertices (x_v) defining the conical frustum.
        tri_planes: List of L dictionaries, each containing 2D feature arrays for 'xy', 'yz', 'xz'.
        k: Learnable weight decay parameter (initially 80).
        kernel_sizes: List of L kernel sizes {tau_l} for Gaussian convolution.
        
    Returns:
        Z: Aggregated LoD feature vector.
    """
    V = 8
    L = len(kernel_sizes)
    Z = None

    for v in range(V):
        x_v = frustum_vertices[v]
        G_v = None
        
        for l in range(L):
            # Query tri-plane features for level l
            f_xy = bilinear_interpolate(tri_planes[l]['xy'], x_v[0], x_v[1])
            f_yz = bilinear_interpolate(tri_planes[l]['yz'], x_v[1], x_v[2])
            f_xz = bilinear_interpolate(tri_planes[l]['xz'], x_v[0], x_v[2])
            F_l = np.concatenate([f_xy, f_yz, f_xz], axis=-1)

            # Apply local 2D Gaussian convolution around projected coordinates [G]
            G_l = local_gaussian_sample(F_l, x_v[0], x_v[1], x_v[1], x_v[2], x_v[0], x_v[2], kernel_sizes[l])

            # Concatenate features across levels
            if G_v is None:
                G_v = G_l
            else:
                G_v = np.concatenate([G_v, G_l], axis=-1)

        # Weight calculation: W(x, x_v) = exp(-k * ||x_v - x||)
        dist = np.linalg.norm(x_v - sample_x)
        W = np.exp(-k * dist)

        # Aggregation: Z(x) = sum_v W(x, x_v) * G_v(x_v)
        if Z is None:
            Z = W * G_v
        else:
            Z += W * G_v

    return Z

def bilinear_interpolate(plane, x, y):
    """Standard bilinear interpolation on a 2D feature plane."""
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    x0 = np.clip(x0, 0, plane.shape[1] - 1)
    y0 = np.clip(y0, 0, plane.shape[0] - 1)
    x1 = np.clip(x1, 0, plane.shape[1] - 1)
    y1 = np.clip(y1, 0, plane.shape[0] - 1)
    dx, dy = x - x0, y - y0
    q11 = plane[y0, x0]
    q12 = plane[y0, x1]
    q21 = plane[y1, x0]
    q22 = plane[y1, x1]
    return (1 - dx) * (1 - dy) * q11 + dx * (1 - dy) * q12 + (1 - dx) * dy * q21 + dx * dy * q22

def local_gaussian_sample(feature_map, x1, y1, x2, y2, x3, y3, sigma):
    """
    Computes a local Gaussian-weighted average around projected coordinates on tri-planes [G].
    """
    radius = int(np.ceil(3 * sigma))
    total_feat = np.zeros(feature_map.shape[2])
    total_weight = 0.0
    # Sample each of the three projected planes
    for proj_x, proj_y in [(x1, y1), (x2, y2), (x3, y3)]:
        xs = np.arange(max(0, int(proj_x) - radius), min(feature_map.shape[1], int(proj_x) + radius + 1))
        ys = np.arange(max(0, int(proj_y) - radius), min(feature_map.shape[0], int(proj_y) + radius + 1))
        for y in ys:
            for x in xs:
                dx = x - proj_x
                dy = y - proj_y
                w = np.exp(-(dx**2 + dy**2) / (2 * sigma**2))
                total_feat += w * feature_map[y, x, :]
                total_weight += w
    return total_feat / total_weight
```

## Subtopics

### Multi-convolved Featurization
Uses 2D Gaussian convolution on each tri-plane to represent the region of integration for a conical frustum [S1]. For a vertex $\mathbf{x}_v$, the multi-scale multi-convolved feature $\mathbf{G}_v$ is defined by applying Gaussian convolutions with different kernel sizes $\{\tau_l\}$ for each level $l$ [S1]. Features are combined using concatenation [S1]. Different kernel sizes cover various frequency details, allowing the representation to handle sparse samples within the frustum efficiently without increasing discretization density [S1].

### LoD Feature Aggregation
The final step where the Level-of-Detail feature $\mathbf{Z}(\mathbf{x})$ is computed for a sample $\mathbf{x}$ by summing the weighted multi-convolved features of the frustum's vertices [S1]. This aggregates the continuous features from the vertices into a single representation for the sample point, enabling the subsequent MLP to predict color and geometry [S1].

## Operating characteristics
*   **Complexity:** Reduces computational cost compared to increasing the number of sampled rays and points, as it integrates features within conical frustums using a fixed number of vertices (8) and levels [S1].
*   **Performance:** Offers faster inference time than methods that increase ray counts to mitigate aliasing [S1].
*   **Strengths:** Efficiently represents ray sampling within a cone using explicit tri-plane featurization. Avoids the complexity of shape-adaptive 3D Gaussian kernels by using a single learnable parameter $k$ [S1].
*   **Limitations:** The accuracy of the weight decay function $k$ is sensitive to the size of the conical frustum [S1].
*   **When to use:** When rendering with tri-plane representations and needing to balance aliasing reduction with computational efficiency [S1].

## Background
Cone Discrete Sampling was introduced in "Anti-Aliased Neural Implicit Surfaces with Encoding Level of Detail" (2024) [S1]. It draws inspiration from Mip-NeRF but adapts the concept for tri-plane-based representations and explicit level-of-detail encoding rather than multi-resolution rendering [S1]. The method addresses the high computational costs associated with increasing sampled rays and points in volume rendering [S1].

## Sources
[S1] Anti-Aliased Neural Implicit Surfaces with Encoding Level of Detail, https://doi.org/10.1145/3610548.3618197, fetched 2026-10-27
