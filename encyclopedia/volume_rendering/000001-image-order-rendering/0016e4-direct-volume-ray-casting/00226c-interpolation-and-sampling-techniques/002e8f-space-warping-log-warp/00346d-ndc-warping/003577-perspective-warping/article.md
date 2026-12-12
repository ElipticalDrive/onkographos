# Perspective Warping

Also called: F2-NeRF, F2-NeRF space-warping, Fast-Free-NeRF

## Overview
Perspective warping is a space-warping technique for unbounded scenes that maps an infinitely far view frustum to a bounded 3D subspace, enabling grid-based Neural Radiance Field (NeRF) training with arbitrary camera trajectories [S1][S3, unofficial]. Unlike NDC warping, which is limited to forward-facing scenes, or inverse-sphere warping, which is limited to 360° object-centric scenes, perspective warping ensures that axis-aligned grids in the warped space align closely with camera rays by making the distance in warped space reflect cumulative projection distances across all visible cameras [S2][S3, unofficial]. It is primarily designed for small-scale scenes with free trajectories where foreground objects are observed with dense/near views and background with sparse/far views [S2][S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of input images with known camera poses $\{C_i\}_{i=1}^{n_c}$, where $n_c$ is the number of cameras. A spatial region $S \subset \mathbb{R}^3$ visible to these cameras [S1][S3, unofficial].
*   **Outputs:** A warped coordinate $F(p) \in \mathbb{R}^3$ for any 3D point $p \in S$, and a neural representation (density $\sigma$ and color $c$) defined on the warped space [S1].

**Data Structures:**
*   **Warp Space:** A compact 3D subspace [S1][S3, unofficial].
*   **Octree (for Adaptive Subdivision):** Used to subdivide unbounded space. Each node stores a subset of cameras $\{C_i\}$ that observe the corresponding region [S2][S3, unofficial].

**Definitions:**
A warping function $F: \mathbb{R}^3 \rightarrow \mathbb{R}^3$ is considered **proper** for a region $S$ and a set of visible cameras $\{C_i\}_{i=1}^{n_c}$ if for any two points $x_1, x_2 \in S$, the distance in warp space reflects the cumulative projection distances across all visible cameras [S2][S3, unofficial]. Sources disagree on the exact mathematical formulation: [S1] and [S3, unofficial] define it with squared Euclidean distance on the left and sum of squared distances on the right ($\|F(x_1) - F(x_2)\|_2^2 = \sum_{i=1}^{n_c} \|C_i(x_1) - C_i(x_2)\|_2^2$), while [S2] presents it without squares ($\|F(p_1) - F(p_2)\| = \sum_{i=1}^{n_c} \|C_i(p_1) - C_i(p_2)\|$) [S1][S2][S3, unofficial].

**Algorithm Steps:**

1.  **Projection Concatenation:**
    For a 3D point $p$, compute its 2D projection $u_i = C_i(p)$ for each visible camera $i=1 \dots n_c$ [S1][S3, unofficial]. Concatenate these coordinates into a high-dimensional vector $Y(p) \in \mathbb{R}^{2n_c}$:
    $$
    Y(p) = [u_{1x}, u_{1y}, u_{2x}, u_{2y}, \dots, u_{n_c x}, u_{n_c y}]^T
    $$
    [S1][S3, unofficial]

2.  **PCA Transformation:**
    Collect $Y(p)$ for a set of sample points in the region $S$ [S1][S3, unofficial]. Compute the Principal Component Analysis (PCA) of these points [S1][S3, unofficial]. Let $W \in \mathbb{R}^{3 \times 2n_c}$ be the matrix containing the top 3 principal components (rows are eigenvectors corresponding to the largest eigenvalues) and $\mu \in \mathbb{R}^{2n_c}$ be the mean of the sample points [S1][S3, unofficial]. The warped coordinate $F(p)$ is computed as:
    $$
    F(p) = W (Y(p) - \mu)
    $$
    This maps the concatenated 2D coordinates into a compact 3D subspace [S1][S3, unofficial].

3.  **Adaptive Space Subdivision (Optional/Variant):**
    For regions with free trajectories, subdivide the space using an octree [S2].
    *   For each octree node, identify the subset of cameras $\{C_i\}$ that observe the region covered by the node [S2].
    *   Compute the local warping function $F_{node}$ using only the identified subset of cameras [S2].
    *   Allocate dense grids for foreground regions (observed with dense/near views) and coarse grids for background regions (covered by sparse/far views) to optimize representation capacity [S3, unofficial].

4.  **Rendering:**
    *   **Perspective Sampling:** Sample points $x_i$ on the camera ray emitting from the pixel [S1]. The sampling strategy uses the Jacobian of the perspective warping function to adjust step sizes for approximately uniform sampling density in the image plane [S1][S2].
    *   **Warping:** Warp the sampled points $x_i$ to the warp space using $F(x_i)$ [S1].
    *   **Neural Query:** Compute density $\sigma_i$ and color $c_i$ from the neural representation built on the warp space [S1].
    *   **Compositing:** Compute the pixel color $\hat{c}$ using volume rendering:
        $$
        \hat{c} = \sum_i T_i \alpha_i c_i
        $$
        where $T_i = \prod_{j=0}^{i-1}(1 - \alpha_j)$ is the accumulated transmittance and $\alpha_i = 1 - \exp(-\delta_i\sigma_i)$ is the opacity of the point, with $\delta_i$ being the distance between adjacent samples [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_perspective_warp(cameras, region_points):
    """
    Computes the PCA-based perspective warping function for a region.
    Args:
        cameras: List of callable projection functions C_i(p) returning 2D coords.
        region_points: Array of shape (N, 3) containing 3D points in region S.
    Returns:
        W: Projection matrix of shape (3, 2*n_c)
        mu: Mean vector of shape (2*n_c,)
    """
    n_c = len(cameras)
    n_points = region_points.shape[0]
    Y = np.zeros((n_points, 2 * n_c))
    for i, cam in enumerate(cameras):
        projections = np.array([cam(p) for p in region_points])
        Y[:, 2*i] = projections[:, 0]
        Y[:, 2*i + 1] = projections[:, 1]
    mu = np.mean(Y, axis=0)
    Y_centered = Y - mu
    cov_matrix = np.cov(Y_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    top_3_indices = np.argsort(eigenvalues)[::-1][:3]
    W = eigenvectors[:, top_3_indices].T  # Shape (3, 2*n_c)
    return W, mu

def warp_point(p, W, mu, cameras):
    """Warps a single 3D point to the perspective warp space."""
    n_c = len(cameras)
    Y_p = np.zeros(2 * n_c)
    for i, cam in enumerate(cameras):
        proj = cam(p)
        Y_p[2*i] = proj[0]
        Y_p[2*i + 1] = proj[1]
    return W @ (Y_p - mu)

def sample_points_perspective(ray_origin, ray_direction, num_samples, W, mu, cameras):
    """
    Samples points along a camera ray using perspective sampling.
    Uses the Jacobian of the warping function to adjust step sizes [G].
    """
    points = []
    t = 0.0
    dt = 1.0 / num_samples
    for _ in range(num_samples):
        p = ray_origin + ray_direction * t
        points.append(p)
        t += dt
    return np.array(points)

def render_pixel(ray_origin, ray_direction, W, mu, cameras, neural_net, num_samples=128):
    """Renders a single pixel using perspective warping."""
    samples_3d = sample_points_perspective(ray_origin, ray_direction, num_samples, W, mu, cameras)
    color = np.zeros(3)
    T = 1.0
    prev_p = ray_origin
    for p_3d in samples_3d:
        p_warp = warp_point(p_3d, W, mu, cameras)
        sigma, c = neural_net.query(p_warp)
        delta = np.linalg.norm(p_3d - prev_p)
        alpha = 1.0 - np.exp(-delta * sigma)
        contribution = T * alpha * c
        color += contribution
        T *= (1.0 - alpha)
        prev_p = p_3d
        if T < 1e-5:
            break
    return color
```

**Parameters:**
*   $n_c$: Number of visible cameras. Not given in the sources.
*   Training time: ~12 minutes on a 2080Ti GPU for the Free dataset [S1].

**Edge Cases and Pitfalls:**
*   **Arbitrary Trajectories:** Existing methods (NDC, inverse-sphere) fail on long, narrow trajectories with multiple foreground objects (free trajectories), causing severe quality degradation [S1]. Perspective warping handles these by degenerating to the appropriate specific warping function if the trajectory matches forward-facing or 360° patterns [S1][S3, unofficial].
*   **Grid Allocation:** In free trajectories, dense grids should be allocated for foreground objects (observed with dense/near views) and coarse grids for background (sparse/far views). Standard methods allocate grids evenly, wasting capacity [S1][S3, unofficial].
*   **Scene Scale:** The method is primarily designed for small-scale scenes [S2].
*   **Precision:** The PCA step requires sufficient sample points in the region $S$ to accurately estimate the principal components. If the region is empty or has very few visible points, the warping may be ill-defined [G].

## Subtopics

### [Perspective Sampling](7648-perspective-sampling.md)
Perspective sampling is a point-sampling strategy for camera rays in volume rendering that ensures approximately uniform sampling density in the image plane, rather than in Euclidean space. It addresses the misalignment between axis-aligned grids in Euclidean space and camera rays. It differs from standard uniform sampling by using the Jacobian of the perspective warping function to adjust step sizes.

### Adaptive Space Subdivision in Warped Space
An algorithm to adaptively use coarse grids for background regions and fine grids for foreground regions in the warp space [S3, unofficial]. Unlike current grid-based methods that allocate grids evenly in space, this method allocates dense grids for foreground objects (observed with dense/near views) and coarse grids for background spaces (covered by sparse/far views) to optimize representation capacity [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Training is fast, e.g., ~12 minutes on a 2080Ti GPU for the Free dataset [S1]. This is comparable to other fast grid-based NeRF methods like Instant-NGP [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Outperforms NDC warping and inverse-sphere warping, especially for representing fine details in tree scenes and free trajectories [S2][S3, unofficial].
*   **Strengths:** Handles arbitrary camera trajectories; generalizes NDC and inverse-sphere warping; efficient training time; adaptive grid allocation improves detail preservation in foreground [S1][S3, unofficial].
*   **Limitations:** Primarily designed for small-scale scenes [S2]; requires accurate camera poses (standard NeRF dependency) [S2, unofficial context from related works].
*   **When to Use:** Unbounded scenes with arbitrary/free camera trajectories, especially when foreground details are important and background is sparse [S1][S3, unofficial].
*   **When Not to Use:** Large-scale scenes (not designed for them) [S2]; scenes with only forward-facing or 360° trajectories (simpler methods like NDC or inverse-sphere may suffice) [S1].

## Background
Perspective warping was introduced in the paper "F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories" by Wang et al. (CVPR 2023) [S1][S3, unofficial]. It addresses the limitations of existing fast grid-based NeRFs (like Instant-NGP, Plenoxels, DVGO, TensoRF) which rely on space warping designed only for forward-facing or 360° object-centric trajectories [S1]. The method builds on the framework of Instant-NGP [S1][S3, unofficial]. It is a generalization of NDC warping (for forward-facing scenes) and inverse sphere warping (for 360° object-centric scenes) [S1][S3, unofficial].

## Sources
[S1] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://doi.org/10.1109/cvpr52729.2023.00404, fetched 2026-10-26
[S2] Recent Advances and Trends in Learning‐Based 3D Representations, https://doi.org/10.1111/cgf.70530, fetched 2026-10-26
[S3] F2-NeRF: Fast Neural Radiance Field Training with Free Camera Trajectories, https://openaccess.thecvf.com/content/CVPR2023/html/Wang_F2-NeRF_Fast_Neural_Radiance_Field_Training_With_Free_Camera_Trajectories_CVPR_2023_paper.html, fetched 2026-10-27 (unofficial)
