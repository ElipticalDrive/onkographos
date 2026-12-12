# Tile-Based Culling

Also called: StopThePop Tile-Based Culling

## Overview
Tile-Based Culling computes a precise Gaussian-to-tile mapping in 3D Gaussian Splatting to cull irrelevant tiles during rasterization [S1]. It solves the problem of overestimating the number of tiles a Gaussian splat intersects, which leads to unnecessary work in subsequent sorting and blending stages [S2, unofficial]. It sets itself apart from its siblings by iteratively examining every tile within a tight bounding box to verify overlap, rather than using a closed-form intersection test or warp-level geometric culling [S1]. Unlike AccuTile [S1], which avoids iterating over all candidate tiles, Tile-Based Culling accepts higher runtime cost in the preprocessing stage to ensure correct mapping, though it may artificially appear faster in downstream stages if thresholds are misconfigured [S1].

## How it works
The method operates on the output of the parent [Tile-based Rasterization with Radix Sort](7921-tile-based-rasterization-with-radix-sort.md) pipeline [S3, unofficial]. It refines the initial tile assignment by ensuring that only tiles with actual Gaussian density contribution are included in the final key-value pairs [S2, unofficial].

### Inputs and Outputs
- **Input**: A list of 3D Gaussians with their 3D positions, covariances, opacities, and colors [S3, unofficial].
- **Output**: A refined list of (Gaussian, Tile) pairs, where each pair represents a valid overlap between a Gaussian's projected footprint and a specific screen tile [S2, unofficial].

### Data Structures
The method does not define new persistent data structures but operates on the intermediate buffers created by the parent pipeline [S3, unofficial].
- **Gaussian Attributes**: Standard 3DGS attributes ($\mu, \Sigma, c, \alpha$) [S3, unofficial].
- **Tile Grid**: Defined by width $W_{tile} = \lceil W / 16 \rceil$ and height $H_{tile} = \lceil H / 16 \rceil$ in tiles, where each tile is $16 \times 16$ pixels [S3, unofficial].
- **Bounding Box**: A tight, opacity-aware axis-aligned bounding box (AABB) in screen space for each Gaussian [S1].

### Steps
1. **Culling**: Eliminate Gaussians entirely outside the camera’s view frustum or in extreme positions where contribution is negligible [S3, unofficial].
2. **Projection**: Project remaining 3D Gaussians to the 2D image plane using `ScreenspaceGaussians(M, S, V)` to get 2D position and footprint [S3, unofficial].
3. **Tiling**: Divide the screen into $16 \times 16$ pixel tiles using `CreateTiles(w, h)` [S3, unofficial].
4. **Bounding Box Computation**: Compute a tight, opacity-aware bounding box per Gaussian [S1].
    - This box is tighter than the standard inscribed circle/square method [S1].
    - A padded alpha threshold is required to accurately compute these bounding boxes and prevent undercounting mappings [S1].
5. **Tile Examination**: Iteratively examine each tile touching the bounding box to determine if it should be included in the final Gaussian-to-Tile mapping [S1].
    - For each tile inside the bounding rectangle, compute the point where the value of the Gaussian is maximal to check for overlap [S2, unofficial].
    - Use warp-level load balancing to accelerate this tile examination process [S1].
6. **Duplication**: Duplicate Gaussians for every tile they overlap and assign a key combining depth and tile ID using `DuplicateWithKeys(M', T)` [S3, unofficial].
7. **Sorting**: Sort Gaussians globally by depth and tile ID using GPU Radix Sort to ensure front-to-back blending within each tile [S3, unofficial].
8. **Range Identification**: Identify start and end indices for each tile in the sorted list using `IdentifyTileRanges(T, K)` [S3, unofficial].
9. **Rendering**: Process each tile in parallel on the GPU; for each pixel, fetch the range of Gaussians, traverse the sorted list, and compute contribution using color and opacity [S3, unofficial].

### Pseudocode
The following pseudocode implements the core culling logic described in [S1] and [S2, unofficial]. It is self-contained and uses standard mathematical operations.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tile_based_culling(gaussians, screen_width, screen_height, tile_size=16, alpha_threshold=0.001):
    """
    Computes precise Gaussian-to-tile mappings using Tile-Based Culling.
    """
    tile_pairs = []
    num_tiles_x = (screen_width + tile_size - 1) // tile_size
    num_tiles_y = (screen_height + tile_size - 1) // tile_size
    
    for g in gaussians:
        # Step 1 & 2: Frustum culling and projection
        if not is_in_frustum(g.mu_3d):
            continue
        mu_2d, Sigma_2d = project_to_screen(g.mu_3d, g.Sigma_3d, g.camera_matrix)
        
        # Step 4: Compute tight bounding box
        bbox_min, bbox_max = compute_tight_bbox(mu_2d, Sigma_2d, alpha_threshold)
        
        # Step 5: Tile examination
        tile_min_x = max(0, int(bbox_min[0] // tile_size))
        tile_max_x = min(num_tiles_x - 1, int(bbox_max[0] // tile_size))
        tile_min_y = max(0, int(bbox_min[1] // tile_size))
        tile_max_y = min(num_tiles_y - 1, int(bbox_max[1] // tile_size))
        
        for ty in range(tile_min_y, tile_max_y + 1):
            for tx in range(tile_min_x, tile_max_x + 1):
                tile_id = ty * num_tiles_x + tx
                # Compute point of maximal Gaussian value within this tile
                max_point = find_max_density_point_in_tile(mu_2d, Sigma_2d, tx, ty, tile_size)
                # Check overlap
                if gaussian_density_at_point(max_point, mu_2d, Sigma_2d) > alpha_threshold:
                    tile_pairs.append((g.id, tile_id))
    return tile_pairs

def is_in_frustum(point_3d):
    # Standard view frustum test (assuming camera looks down -Z)
    return point_3d.z > 0 and abs(point_3d.x) < point_3d.z and abs(point_3d.y) < point_3d.z

def project_to_screen(mu_3d, Sigma_3d, camera_matrix):
    # Project 3D mean and 3D covariance to 2D screen space
    mu_2d = camera_matrix * mu_3d
    # Jacobian J for covariance transformation
    J = compute_jacobian(camera_matrix, mu_3d)
    Sigma_2d = J * Sigma_3d * J.T
    return mu_2d[:2], Sigma_2d[:2, :2]

def compute_tight_bbox(mu_2d, Sigma_2d, alpha_threshold):
    # Compute AABB of the 2D Gaussian ellipse at the given alpha threshold
    # The ellipse equation is (x-mu)^T Sigma^{-1} (x-mu) = -2 ln(alpha)
    # Extents along principal axes
    det = Sigma_2d[0][0] * Sigma_2d[1][1] - Sigma_2d[0][1] * Sigma_2d[1][0]
    inv_det = 1.0 / det
    # Inverse covariance
    Sigma_inv = [[Sigma_2d[1][1] * inv_det, -Sigma_2d[0][1] * inv_det],
                 [-Sigma_2d[0][1] * inv_det, Sigma_2d[0][0] * inv_det]]
    # Solve for max/min x and y on the ellipse
    # For axis-aligned, extent_x = sqrt(-2 ln(alpha) * Sigma_2d[0][0])
    # For rotated, we find extrema by setting derivative to zero
    # Simplified exact AABB calculation for rotated ellipse:
    dx = sqrt(-2.0 * log(alpha_threshold) * (Sigma_2d[0][0] - Sigma_2d[0][1]**2 / Sigma_2d[1][1]))
    dy = sqrt(-2.0 * log(alpha_threshold) * (Sigma_2d[1][1] - Sigma_2d[0][1]**2 / Sigma_2d[0][0]))
    return [mu_2d[0] - dx, mu_2d[1] - dy], [mu_2d[0] + dx, mu_2d[1] + dy]

def find_max_density_point_in_tile(mu_2d, Sigma_2d, tx, ty, tile_size):
    # The maximum of a Gaussian on a convex polygon (tile) is either at the mean (if inside)
    # or on the boundary closest to the mean.
    tile_min_x = tx * tile_size
    tile_max_x = (tx + 1) * tile_size
    tile_min_y = ty * tile_size
    tile_max_y = (ty + 1) * tile_size
    
    if tile_min_x <= mu_2d[0] <= tile_max_x and tile_min_y <= mu_2d[1] <= tile_max_y:
        return mu_2d
    # Clamp to tile boundaries
    return [max(tile_min_x, min(mu_2d[0], tile_max_x)),
            max(tile_min_y, min(mu_2d[1], tile_max_y))]

def gaussian_density_at_point(point, mu_2d, Sigma_2d):
    diff = [point[0] - mu_2d[0], point[1] - mu_2d[1]]
    det = Sigma_2d[0][0] * Sigma_2d[1][1] - Sigma_2d[0][1] * Sigma_2d[1][0]
    inv_det = 1.0 / det
    inv_Sigma = [[Sigma_2d[1][1] * inv_det, -Sigma_2d[0][1] * inv_det],
                 [-Sigma_2d[0][1] * inv_det, Sigma_2d[0][0] * inv_det]]
    quad = diff[0] * (inv_Sigma[0][0] * diff[0] + inv_Sigma[0][1] * diff[1]) + \
           diff[1] * (inv_Sigma[1][0] * diff[0] + inv_Sigma[1][1] * diff[1])
    return exp(-0.5 * quad)
```

### Parameters
- **Alpha Threshold**: Required to accurately compute bounding boxes and prevent undercounting Gaussian-to-Tile mappings. The specific value is not provided in the ablation study [S1].
- **Tile Size**: Typically $16 \times 16$ pixels [S3, unofficial].

### Pitfalls
- **Threshold Usage**: The use of thresholds in the original code causes not all bounding boxes to be tight [S1].
- **Undercounting**: Without the padded alpha threshold, the method undercounts Gaussian-to-Tile mappings. This artificially improves downstream performance (Radix Sort, Identify Tile Ranges, Render) due to fewer elements to process, but reduces coverage [S1].
- **Runtime Cost**: Tile-Based Culling iterates over all candidate tiles within the bounding box, resulting in higher runtime cost in the preprocessing stage compared to AccuTile, which avoids this iteration [S1].

## Subtopics

### [SnugBox](3378-snugbox.md)
SnugBox is a precise algorithm for computing Gaussian-to-tile bounding box intersections in 3D Gaussian Splatting, replacing the overly conservative tile assignment of standard 3D-GS to reduce the number of pixels processed per Gaussian. It computes a tight axis-aligned bounding box (AABB) around each Gaussian's elliptical extent in image space, assigning the Gaussian only to tiles that strictly intersect this box. Unlike the standard method which inscribes a circle and uses a square bounding box, SnugBox derives the box directly from the conic equation of the projected Gaussian, providing numerical stability under edge-on tilts. It serves as a lossless optimization that reduces the number of Gaussian-tile pairs, contributing to an average inference speed-up of 1.82×. Nearest alternatives include [Warp-Level Culling](12278-warp-level-culling-for-efficient-blending-in-3d-gaussian-spl.md) and [TileSkipper](19190-tileskipper.md).

### [Complete tile culling using scan-line intersection](9402-complete-tile-culling-using-scan-line-intersection.md)
A method to compute exact intersections between screen-space Gaussian ellipses and rendering tiles, eliminating the false-positive and false-negative errors inherent in distance-based, bounding-box, or compact box culling approaches. It sets itself apart by providing a branchless, closed-form solution that precisely determines tile overlap without the memory overhead of separate culling passes.

### [Warp-Level Culling for Efficient Blending in 3D Gaussian Splatting](12278-warp-level-culling-for-efficient-blending-in-3d-gaussian-spl.md)
An optimization for the 3D Gaussian Splatting (3DGS) alpha blending stage that uses warp-level collaboration to subdivide image tiles and cull splats with no geometric overlap, avoiding expensive alpha evaluation. It improves rendering speed without changing the rendered output, implemented in the existing CUDA differentiable pipeline. Unlike sibling methods that optimize bounding volumes, this method focuses on geometric culling within the blending kernel to reduce the number of blending operations.

### [TileSkipper](19190-tileskipper.md)
TileSkipper is a post-training systems adapter for 3D Gaussian Splatting that replaces a single scene-wide contribution cutoff with a static per-Gaussian cutoff policy to reduce tile-pair enumeration work without retraining the checkpoint. It differs from AdaGScale by measuring candidate deletion residuals over calibration views using front transmittance and background color, allocating a discrete error budget across Gaussian groups, and rejecting policies via complete renders on disjoint training views, whereas AdaGScale derives a current-view peripheral score from local Gaussian contribution and depth.

### GSAcc
GSAcc introduces a depth-speculation mechanism that predicts per-tile depth ranges, enabling early culling of occluded Gaussians before sorting [S4, unofficial].

### Dynamic Cutouts for Gaussian Filtering
Allows runtime editing of visible Gaussians using cutout components that target all, parent, or specific renderers [S5, unofficial]. It evaluates cutout refresh rate and trigger bounds/visibility updates based on SortMode [S5, unofficial]. The `CutoutsUpdateBounds` boolean controls whether cutouts recalculate the renderer's world bounds, which is costly for moving cutouts [S5, unofficial].

## Operating characteristics
- **Time Complexity**: The preprocessing step (Bounding Box Computation and Tile Examination) has a complexity proportional to the number of Gaussians multiplied by the average number of tiles in their bounding box. Since it iterates over all candidate tiles, it is more expensive than AccuTile in this stage [S1].
- **Memory Complexity**: The memory usage is proportional to the number of valid Gaussian-tile pairs [S1].
- **Measured Performance**: In ablation studies, Tile-Based Culling showed higher runtime in Preprocess and Duplicate with Keys compared to AccuTile [S1]. However, it slightly outperformed AccuTile in downstream functions (Radix Sort, Identify Tile Ranges, Render) due to undercounting mappings, an effect that disappeared when padded alpha thresholds were introduced [S1].
- **Strengths**: Provides precise Gaussian-to-tile mapping, reducing false positives compared to conservative bounding boxes [S1].
- **Limitations**: Higher computational cost in the preprocessing stage due to iteration over candidate tiles. Sensitive to alpha threshold settings, which can lead to undercounting and incorrect rendering if not properly configured [S1].
- **When to use**: When precise culling is required and the overhead of iterating over candidate tiles is acceptable [S1].
- **When not to use**: When performance in the preprocessing stage is critical, or when the overhead of tile iteration is too high. In such cases, methods like AccuTile or SnugBox may be preferred [S1].

## Background
Tile-Based Culling was introduced by Radl et al. in the StopThePop paper [S1][S2, unofficial]. It is part of the broader effort to optimize 3D Gaussian Splatting rendering by reducing the number of unnecessary computations in the rasterization pipeline [S1]. The method was selected for its simpler control flow and better load balancing compared to other approaches, such as computing the first and last tile a splat may overlap with in each row/column [S2, unofficial]. It is used in high-performance 3DGS renderers to improve efficiency by ensuring that only relevant tiles are processed for each Gaussian [S1].

## Sources
[S1] Speedy-Splat: Fast 3D Gaussian Splatting with Sparse Pixels and Sparse Primitives, https://doi.org/10.1109/cvpr52734.2025.02006, fetched 2026-10-26
[S2] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
[S3] 3D Gaussian Splatting - Paper Explained, Training NeRFStudio, https://learnopencv.com/3d-gaussian-splatting/, fetched 2026-10-28 (unofficial)
[S4] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S5] wuyize25/gsplat-unity, https://github.com/wuyize25/gsplat-unity, fetched 2026-10-27 (unofficial)
[S6] Fast and Robust 3D Gaussian Splatting for Virtual Reality, https://doi.org/10.1145/3681756.3697947, fetched 2026-10-30
