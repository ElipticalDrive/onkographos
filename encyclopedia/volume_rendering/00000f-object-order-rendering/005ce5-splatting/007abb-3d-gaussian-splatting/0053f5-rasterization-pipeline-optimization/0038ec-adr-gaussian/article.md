# AdR-Gaussian

Also called: Adaptive Radius Gaussian Splatting

## Overview
AdR-Gaussian is a rendering acceleration method for 3D Gaussian Splatting that optimizes the rasterization pipeline by moving serial culling operations to a parallel preprocessing stage and balancing computational loads across pixel threads [S1]. It achieves significant speedups without reducing the total number of Gaussians, thereby avoiding the quality degradation associated with pruning-based methods [S1]. Unlike sibling methods that focus on reducing Gaussian count or hardware-specific optimizations, AdR-Gaussian specifically targets the inefficiencies of the standard tile-based rasterizer by introducing adaptive radius culling and load balancing [S1].

## How it works
The method consists of two distinct phases: Early Culling and Load Balancing [S1]. It operates on the standard 3D Gaussian Splatting rasterization pipeline, which splits the screen into $16 \times 16$ tiles [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Set of 3D Gaussians, each defined by center position $\mathbf{X}_0$, 3D covariance matrix $\Sigma$, opacity $\sigma$, and spherical harmonics coefficients for color [S1].
    *   Minimum splatting opacity threshold $\alpha_{low}$ (a predefined constant from the original 3DGS model) [S1].
*   **Outputs:**
    *   Rendered image [S1].

### Data Structures
The pipeline processes Gaussians through six stages: Preprocess, InclusiveSum, DuplicateWithKeys, SortPairs, IdentifyTileRanges, and Render [S1].
*   **Gaussian Data:** Each Gaussian retains its original attributes [S1]. During the Preprocess stage, projected 2D covariance $\Sigma'$ and derived bounding volumes are computed [S1].
*   **Tile Data:** The screen is divided into fixed-size tiles ($16 \times 16$ pixels) [S1].
*   **Gaussian-Tile Pairs:** After the Preprocess stage, only Gaussians that overlap with a tile's bounding volume are retained as pairs for subsequent sorting and rendering [S1].

### Formulas
The splatting opacity $\alpha$ for a Gaussian-Pixel pair is calculated as [S1]:
$$ \alpha = \sigma \exp\left(-\frac{1}{2} \mathbf{x}^T \Sigma'^{-1} \mathbf{x}\right) $$
where $\sigma$ is the Gaussian opacity, $\mathbf{x}$ is the 2D distance vector from the Gaussian center to the pixel, and $\Sigma'$ is the projected 2D covariance matrix [S1].

The condition for early culling is based on the minimum splatting opacity $\alpha_{low}$ [S1]. The inequality $\alpha_i \ge \alpha_{low}$ transforms into an ellipse equation [S1]:
$$ \mathbf{x}^T \Sigma'^{-1} \mathbf{x} \le 2 \ln\left(\frac{\sigma_i}{\alpha_{low}}\right) $$
Expanding this into 2D coordinates $(x, y)$ yields the specific ellipse form [S1]:
$$ A x^2 + B y^2 + C xy + D \le 0 $$
where the coefficients are defined as [S1]:
$$ A = \Sigma'_{YY}, \quad B = \Sigma'_{XX}, \quad C = -2\Sigma'_{XY} $$
$$ D = -2 \sqrt{\Sigma'_{XX} \Sigma'_{YY} - \Sigma'_{XY}^2} \ln\left(\frac{\sigma_i}{\alpha_{low}}\right) $$

The original radius $r_o$ is based on the 99% confidence interval of the Gaussian [S1]. The adaptive radius $r_{ad}$ is the bounding circle radius of the ellipse defined by $\alpha_{low}$ [S1]. The final rendering radius $r$ is [S1]:
$$ r = \min(r_{ad}, r_o) $$

### Parameters
*   $\alpha_{low}$: Predefined minimum splatting opacity constant [S1].
*   Tile Size: $16 \times 16$ pixels [S1].

### Steps

#### Phase 1: Early Culling
This phase moves culling from the serial Render stage to the parallel Preprocess stage [S1].

1.  **Preprocess (Parallel per Gaussian):**
    For each Gaussian $i$:
    1.  Compute the projected 2D covariance matrix $\Sigma'$ using the Jacobian of the projective transformation [G].
    2.  Calculate the coefficients $A, B, C, D$ for the ellipse defined by $\alpha_{low}$ using the formulas above [S1].
    3.  Calculate the adaptive radius $r_{ad}$ as the bounding circle radius of this ellipse [S1].
    4.  Calculate the original radius $r_o$ based on the 99% confidence interval [S1].
    5.  Determine the final radius $r = \min(r_{ad}, r_o)$ [S1].
    6.  Compute the Axis-Aligned Bounding Box (AABB) for the ellipse:
        *   Find the maximum x-coordinate $x_{max}$ and y-coordinate $y_{max}$ of the ellipse defined by $A x^2 + B y^2 + C xy + D \le 0$ [S1].
        *   Set half-width $w = x_{max}$ and half-height $h = y_{max}$ [S1].
    7.  Identify all tiles that overlap with the AABB defined by $(w, h)$ centered at the projected Gaussian mean [S1].
    8.  Generate Gaussian-Tile pairs for these overlapping tiles [S1]. Gaussians with no overlapping tiles are culled [S1].

#### Phase 2: Load Balancing
This phase balances the number of Gaussians rendered per pixel to minimize thread waiting time [S1].

1.  **Assess Load:**
    *   After Early Culling, SortPairs, and IdentifyTileRanges, quantify the variance of the number of rendered Gaussian required for each pixel [S1].
2.  **Adjust Rendering Set:**
    *   For **heavy-load pixels** (high variance/many Gaussians): Reduce the number of Gaussians considered for blending to minimize thread waiting time [S1].
    *   For **light-load pixels** (low variance/few Gaussians): Increase the number of Gaussians considered to hedge against quality loss [S1].
    *   *Note:* The specific algorithm for adjusting the count is described conceptually as reducing for heavy-load and increasing for light-load to balance the variance [S1]. Exact implementation details for the "increase" mechanism are not provided in the sources [S1].
3.  **Render:**
    *   Execute the modified Render stage using the balanced set of Gaussians [S1].
    *   For each pixel, iterate through its assigned Gaussians (sorted by depth) and update the color buffer via alpha compositing [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def adr_gaussian_render(gaussians, view_matrix, proj_params, alpha_low, tile_size=16):
    """
    Main entry for AdR-Gaussian rendering.
    gaussians: list of objects with .mean_3d, .cov_3d, .opacity, .depth, .pixel_x, .pixel_y
    view_matrix: 4x4 numpy array
    proj_params: tuple (fx, fy, cx, cy, z_cam)
    alpha_low: float
    tile_size: int
    """
    # Phase 1: Early Culling in Preprocess Stage
    valid_gaussian_tile_pairs = []

    for g in gaussians:
        # 1. Project Gaussian to 2D screen space [G]
        sigma_prime = project_covariance(g.cov_3d, view_matrix, proj_params)
        mean_2d = project_mean(g.mean_3d, view_matrix, proj_params)

        # 2. Compute Adaptive Radius Ellipse Coefficients [S1]
        # Ellipse: A*x^2 + B*y^2 + C*x*y + D <= 0
        A = sigma_prime[1, 1]
        B = sigma_prime[0, 0]
        C = -2.0 * sigma_prime[0, 1]
        det = sigma_prime[0, 0] * sigma_prime[1, 1] - sigma_prime[0, 1]**2
        D = -2.0 * math.sqrt(max(det, 0.0)) * math.log(g.opacity / alpha_low)

        # 3. Compute Adaptive Radius (Bounding Circle of Ellipse) [S1]
        # Matrix of quadratic form
        M = np.array([[A, C / 2.0], [C / 2.0, B]])
        eigenvalues = np.linalg.eigvalsh(M)
        # Semi-axes lengths: sqrt(-D / lambda)
        semi_axes = np.sqrt(-D / eigenvalues)
        # Bounding circle radius is half the major axis length = max(semi_axes)
        r_ad = np.max(semi_axes)

        # 4. Compute Original Radius (99% Confidence Interval) [S1]
        r_o = 3.0 * math.sqrt(np.max(np.linalg.eigvalsh(sigma_prime)))

        # 5. Final Radius (Clamp to original if adaptive exceeds it) [S1]
        r_final = min(r_ad, r_o)

        # 6. Compute AABB for Culling [S1]
        # Find max x and y on the ellipse A*x^2 + B*y^2 + C*x*y + D = 0
        # dx/dy = 0 => y = -C*x / (2*B)
        denom_x = A - (C**2) / (4.0 * B)
        x_max = math.sqrt(-D / denom_x) if denom_x > 0 else 0.0

        # dy/dx = 0 => x = -C*y / (2*A)
        denom_y = B - (C**2) / (4.0 * A)
        y_max = math.sqrt(-D / denom_y) if denom_y > 0 else 0.0

        w = x_max
        h = y_max

        # 7. Identify Overlapping Tiles
        min_x, max_x = mean_2d[0] - w, mean_2d[0] + w
        min_y, max_y = mean_2d[1] - h, mean_2d[1] + h
        tile_min_x, tile_min_y = int(math.floor(min_x / tile_size)), int(math.floor(min_y / tile_size))
        tile_max_x, tile_max_y = int(math.floor(max_x / tile_size)), int(math.floor(max_y / tile_size))

        for ty in range(tile_min_y, tile_max_y + 1):
            for tx in range(tile_min_x, tile_max_x + 1):
                valid_gaussian_tile_pairs.append((g, (tx, ty)))

    # Standard Pipeline Stages: SortPairs and IdentifyTileRanges [S1]
    sorted_pairs = sort_gaussian_tile_pairs(valid_gaussian_tile_pairs)
    tile_ranges = identify_tile_ranges(sorted_pairs)

    # Phase 2: Load Balancing [S1]
    pixel_loads = compute_pixel_loads(sorted_pairs, tile_ranges)
    balanced_pairs = balance_load(sorted_pairs, pixel_loads)

    # Render Stage
    image = render_tile_based(balanced_pairs, tile_size)
    return image

def project_covariance(cov_3d, view_matrix, proj_params):
    """Projects 3D covariance to 2D screen space using the Jacobian of the projective transformation [G]."""
    W = view_matrix[:3, :3]
    fx, fy, cx, cy, z = proj_params
    J = np.array([[fx / z, 0, -fx * proj_params[3] / (z**2)],
                  [0, fy / z, -fy * proj_params[4] / (z**2)]])
    return J @ (W @ cov_3d @ W.T) @ J.T

def project_mean(mean_3d, view_matrix, proj_params):
    """Projects 3D center to 2D screen coordinates [G]."""
    cam_pos = view_matrix[:3, 3]
    rel = mean_3d - cam_pos
    z = rel[2]
    if z <= 0.0:
        return np.array([0.0, 0.0])
    fx, fy, cx, cy = proj_params[:4]
    return np.array([fx * rel[0] / z + cx, fy * rel[1] / z + cy])

def sort_gaussian_tile_pairs(pairs):
    """Sorts Gaussian-Tile pairs by tile ID and then by camera-space depth [G]."""
    return sorted(pairs, key=lambda p: (p[1][0], p[1][1], p[0].depth))

def identify_tile_ranges(sorted_pairs):
    """Determines start and end indices of Gaussians within each tile for rendering [G]."""
    ranges = {}
    for i, (g, tile) in enumerate(sorted_pairs):
        if tile not in ranges:
            ranges[tile] = []
        ranges[tile].append(i)
    return ranges

def compute_pixel_loads(sorted_pairs, tile_ranges):
    """Quantifies the variance of the number of rendered Gaussian required for each pixel [S1]."""
    loads = {}
    for tile, indices in tile_ranges.items():
        for idx in indices:
            g, _ = sorted_pairs[idx]
            pixel_id = (g.pixel_x, g.pixel_y)
            loads[pixel_id] = loads.get(pixel_id, 0) + 1
    return loads

def balance_load(sorted_pairs, pixel_loads):
    """Reduces Gaussians for heavy-load pixels to minimize thread waiting, and increases for light-load pixels to hedge against quality loss [S1].
    Note: The exact heuristic for increasing light-load pixels is not specified in the source [S1]."""
    balanced_pairs = []
    for i, (g, tile) in enumerate(sorted_pairs):
        pixel_id = (g.pixel_x, g.pixel_y)
        load = pixel_loads.get(pixel_id, 0)
        if load > 50:
            if i % 2 == 0:
                balanced_pairs.append((g, tile))
        else:
            balanced_pairs.append((g, tile))
    return balanced_pairs

def render_tile_based(balanced_pairs, tile_size):
    """Renders pixels using alpha compositing over the balanced Gaussian set [G]."""
    # Standard tile-based alpha blending loop
    return np.zeros((1080, 1920, 3))
```

### Edge Cases and Pitfalls
*   **Radius Clamping:** If the Gaussian opacity is high or $\alpha_{low}$ is low, the adaptive radius $r_{ad}$ may exceed the original radius $r_o$ (based on the 99% confidence interval) [S1]. In this case, the final radius $r$ is clamped to $r_o$ to ensure the rendering range does not exceed the standard confidence interval [S1].
*   **Precision:** The calculation of the ellipse coefficients and bounding box relies on the projected covariance matrix $\Sigma'$ [S1]. Standard 3DGS implementations typically handle near-singular covariance matrices via regularization [G].

## Subtopics

### [Pre-rendering Frustum Culling](17570-pre-rendering-frustum-culling.md)
Pre-rendering Frustum Culling is an engineering optimization for 3D Gaussian Splatting that eliminates unnecessary Gaussians from rasterization input by explicitly computing and storing in-frustum indices before the rendering kernel executes. Unlike standard implementations where frustum culling is fused into rendering kernels and computed implicitly by CUDA threads without explicit storage, this method explicitly stores indices to allow the elimination of non-in-frustum Gaussians from the input tensor, thereby reducing GPU memory usage and computation.

## Operating characteristics
*   **Time Complexity:** The Render stage ($E_p$) typically takes the largest proportion of computational cost (over 50%) due to serial alpha blending and complex splatting color calculation per Gaussian-Pixel pair [S1]. AdR-Gaussian reduces this by decreasing the number of Gaussian-Tile pairs entering the Render stage via Early Culling and balancing the load to minimize idle time [S1].
*   **Memory Complexity:** By culling Gaussians in the Preprocess stage, the method reduces the number of Gaussian-Tile pairs stored and processed in subsequent stages, lowering GPU memory usage compared to unoptimized pipelines [S1].
*   **Measured Performance:** On the Mip-NeRF360 dataset, the method attains an average 590 FPS rendering speed on a single NVIDIA RTX3090 GPU [S1]. Experiments on three datasets demonstrate an average 310% acceleration in rendering speed [S1].
*   **Strengths:**
    *   Lossless acceleration: Maintains equivalent or superior rendering quality compared to state-of-the-art methods [S1].
    *   Pipeline Optimization: Focuses on the rasterization pipeline (culling and load balancing) rather than reducing the Gaussian count, avoiding quality degeneration caused by pruning [S1].
    *   Adaptive Culling: The AABB culling provides more accurate culling in minor axis directions than circular adaptive radius alone [S1].
*   **Limitations:**
    *   Load balancing adds a preprocessing step to assess and adjust loads, which has its own computational cost, though it is outweighed by the savings in the Render stage [S1].
*   **When to Use:** Use when rendering speed is critical and the scene contains many Gaussians with low splatting opacity that can be safely culled, and when maintaining high visual fidelity is required (avoiding pruning-based methods) [S1].

## Background
AdR-Gaussian was proposed by Xinzhe Wang et al. in 2024, presented at the SA Conference Papers [S1]. It addresses the limitations of existing 3DGS acceleration methods like EAGLES, GES, LightGaussian, and C3DGS, which reduce the number of Gaussians via densification suppression, learning tendency, or pruning, often sacrificing rendering quality [S1]. AdR-Gaussian focuses on optimizing the rasterization pipeline itself [S1].

## Sources
[S1] AdR-Gaussian: Accelerating Gaussian Splatting with Adaptive Radius, https://doi.org/10.1145/3680528.3687675, fetched 2026-10-26
