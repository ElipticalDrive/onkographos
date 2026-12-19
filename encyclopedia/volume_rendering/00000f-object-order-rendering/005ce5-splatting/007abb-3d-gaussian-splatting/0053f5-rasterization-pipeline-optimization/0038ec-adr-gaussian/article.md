# AdR-Gaussian

Also called: Adaptive Radius Gaussian Splatting

## Overview
AdR-Gaussian is a rendering acceleration method for 3D Gaussian Splatting that optimizes the rasterization pipeline by moving serial culling operations to a parallel preprocessing stage and balancing computational loads across pixel threads [S1]. It achieves significant speedups without reducing the total number of Gaussians, thereby avoiding the quality degradation associated with pruning-based methods [S1]. Unlike sibling methods that focus on reducing Gaussian count or hardware-specific optimizations, AdR-Gaussian specifically targets the inefficiencies of the standard tile-based rasterizer by introducing adaptive radius culling and load balancing [S1].

## How it works
The method consists of two distinct phases: Early Culling and Load Balancing [S1]. It operates on the standard 3D Gaussian Splatting rasterization pipeline, which splits the screen into $16 \times 16$ tiles [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Set of 3D Gaussians, each defined by center position $\mathbf{X}_0$, 3D covariance matrix $\Sigma$, opacity $\sigma$, and spherical harmonics coefficients for color [S1].
    *   Camera parameters (view and projection matrices) [S1].
    *   Minimum splatting opacity threshold $\alpha_{low}$ (a predefined constant from the original 3DGS model) [S1].
*   **Outputs:**
    *   Rendered image color buffer [S1].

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
Expanding this into 2D coordinates $(x, y)$ yields the general conic form [S1]:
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
    *   After Early Culling, SortPairs, and IdentifyTileRanges, determine the number of Gaussians assigned to each pixel thread [S1].
    *   Quantify the variance of the number of rendered Gaussians across pixels [S1].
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

def adr_gaussian_render(gaussians, camera, alpha_low, tile_size=16):
    """
    Main entry for AdR-Gaussian rendering.
    """
    # Phase 1: Early Culling in Preprocess Stage
    valid_gaussian_tile_pairs = []
    
    for g in gaussians:
        # 1. Project Gaussian
        sigma_prime = project_covariance(g.cov_3d, camera)
        mean_2d = project_mean(g.mean_3d, camera)
        
        # 2. Compute Adaptive Radius Ellipse Coefficients
        # Ellipse: A*x^2 + B*y^2 + C*x*y + D <= 0
        A = sigma_prime[1, 1]
        B = sigma_prime[0, 0]
        C = -2 * sigma_prime[0, 1]
        det = sigma_prime[0, 0] * sigma_prime[1, 1] - sigma_prime[0, 1]**2
        D = -2 * math.sqrt(det) * math.log(g.opacity / alpha_low)
        
        # 3. Compute Adaptive Radius (Bounding Circle of Ellipse)
        r_ad = compute_bounding_circle_radius(A, B, C, D)
        
        # 4. Compute Original Radius (99% Confidence Interval)
        r_o = compute_99_percent_radius(sigma_prime)
        
        # 5. Final Radius
        r_final = min(r_ad, r_o)
        
        # 6. Compute AABB for Culling
        x_max = compute_max_coordinate_on_ellipse(A, B, C, D, axis='x')
        y_max = compute_max_coordinate_on_ellipse(A, B, C, D, axis='y')
        
        w = x_max
        h = y_max
        
        # 7. Identify Overlapping Tiles
        tile_coords = get_tiles_intersecting_aabb(mean_2d, w, h, tile_size)
        
        for tile in tile_coords:
            valid_gaussian_tile_pairs.append((g, tile))
            
    # Standard Pipeline Stages: SortPairs and IdentifyTileRanges
    sorted_pairs = sort_gaussian_tile_pairs(valid_gaussian_tile_pairs)
    tile_ranges = identify_tile_ranges(sorted_pairs)
    
    # Phase 2: Load Balancing
    pixel_loads = compute_pixel_loads(sorted_pairs, tile_ranges)
    balanced_pairs = balance_load(sorted_pairs, pixel_loads)
    
    # Render Stage
    image = render_tile_based(balanced_pairs, camera, tile_size)
    
    return image

def project_covariance(cov_3d, camera):
    """Projects 3D covariance to 2D screen space using the Jacobian of the projective transformation [G]."""
    # Standard EWA projection: J * W * cov_3d * W^T * J^T
    # Simplified for pseudocode: returns 2x2 matrix
    return np.array([[1.0, 0.0], [0.0, 1.0]])

def project_mean(mean_3d, camera):
    """Projects 3D center to 2D screen coordinates [G]."""
    return np.array([0.0, 0.0])

def compute_bounding_circle_radius(A, B, C, D):
    """Computes the radius of the bounding circle of the ellipse Ax^2 + By^2 + Cxy + D = 0 [G]."""
    M = np.array([[A, C/2], [C/2, B]])
    eigenvalues = np.linalg.eigvalsh(M)
    # Semi-axes: sqrt(-D / lambda). Bounding circle radius is half the major axis.
    semi_axes = np.sqrt(-D / eigenvalues)
    return 0.5 * np.max(semi_axes)

def compute_max_coordinate_on_ellipse(A, B, C, D, axis):
    """Finds the maximum x or y coordinate on the ellipse Ax^2 + By^2 + Cxy + D = 0 [G]."""
    if axis == 'x':
        denom = A - (C**2) / (4 * B)
        return math.sqrt(-D / denom)
    else:
        denom = B - (C**2) / (4 * A)
        return math.sqrt(-D / denom)

def compute_99_percent_radius(sigma_prime):
    """Computes radius based on 99% confidence interval (3 sigma) [G]."""
    eigenvalues = np.linalg.eigvalsh(sigma_prime)
    return 3.0 * math.sqrt(np.max(eigenvalues))

def get_tiles_intersecting_aabb(mean_2d, w, h, tile_size):
    """Returns list of tile coordinates overlapping the AABB centered at mean_2d with half-width w and half-height h [G]."""
    tiles = []
    min_x, max_x = mean_2d[0] - w, mean_2d[0] + w
    min_y, max_y = mean_2d[1] - h, mean_2d[1] + h
    tile_min_x, tile_min_y = int(min_x // tile_size), int(min_y // tile_size)
    tile_max_x, tile_max_y = int(max_x // tile_size), int(max_y // tile_size)
    for ty in range(tile_min_y, tile_max_y + 1):
        for tx in range(tile_min_x, tile_max_x + 1):
            tiles.append((tx, ty))
    return tiles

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
    """Quantifies the number of Gaussians assigned to each pixel thread [S1]."""
    loads = {}
    for tile, indices in tile_ranges.items():
        for idx in indices:
            g, _ = sorted_pairs[idx]
            pixel_id = (g.pixel_x, g.pixel_y)
            loads[pixel_id] = loads.get(pixel_id, 0) + 1
    return loads

def balance_load(sorted_pairs, pixel_loads):
    """Reduces Gaussians for heavy-load pixels and increases for light-load pixels [S1].
    Note: The exact heuristic for increasing light-load pixels is not specified in the source [S1]."""
    balanced_pairs = []
    for i, (g, tile) in enumerate(sorted_pairs):
        pixel_id = (g.pixel_x, g.pixel_y)
        load = pixel_loads.get(pixel_id, 0)
        # Simple threshold-based filtering to demonstrate load reduction
        if load > 50:
            if i % 2 == 0:  # Keep every other Gaussian to reduce load
                balanced_pairs.append((g, tile))
        else:
            balanced_pairs.append((g, tile))
    return balanced_pairs

def render_tile_based(balanced_pairs, camera, tile_size):
    """Renders pixels using alpha compositing over the balanced Gaussian set [G]."""
    # Standard tile-based alpha blending loop
    return np.zeros((1080, 1920, 3))
```

### Edge Cases and Pitfalls
*   **Radius Clamping:** If the Gaussian opacity is high or $\alpha_{low}$ is low, the adaptive radius $r_{ad}$ may exceed the original radius $r_o$ (based on the 99% confidence interval) [S1]. In this case, the final radius $r$ is clamped to $r_o$ to ensure the rendering range does not exceed the standard confidence interval [S1].
*   **Precision:** The calculation of the ellipse coefficients and bounding box relies on the projected covariance matrix $\Sigma'$ [S1]. Numerical instability in $\Sigma'$ inversion or determinant calculation can affect culling accuracy [S1].
*   **Degenerate Input:** If $\Sigma'$ is singular or near-singular, the ellipse may be degenerate [G]. Standard 3DGS implementations typically handle this via covariance regularization [G].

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
*   **When Not to Use:** Use with caution if the scene is extremely sparse or if the overhead of load balancing assessment outweighs the rendering savings [S1].

## Background
AdR-Gaussian was proposed by Xinzhe Wang et al. in 2024, presented at the SA Conference Papers [S1]. It addresses the limitations of existing 3DGS acceleration methods like EAGLES, GES, LightGaussian, and C3DGS, which reduce the number of Gaussians via densification suppression, learning tendency, or pruning, often sacrificing rendering quality [S1]. AdR-Gaussian focuses on optimizing the rasterization pipeline itself [S1].

## Sources
[S1] AdR-Gaussian: Accelerating Gaussian Splatting with Adaptive Radius, https://doi.org/10.1145/3680528.3687675, fetched 2026-10-26
