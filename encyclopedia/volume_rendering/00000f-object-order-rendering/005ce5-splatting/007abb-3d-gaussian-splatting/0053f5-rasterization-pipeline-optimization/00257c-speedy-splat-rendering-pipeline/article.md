# Speedy-Splat Rendering Pipeline

Also called: Speedy-Splat

## Overview
The Speedy-Splat rendering pipeline is a CUDA-based optimization for 3D Gaussian Splatting that uses a parallel tile-sorting architecture to reduce redundant pixel computations [S1]. It distinguishes itself from standard rasterization by explicitly addressing the overestimation of Gaussian extents and model overparameterization, ensuring that only Gaussians with significant contribution to specific tiles are processed during the pixel-wise compositing stage [S1]. The pipeline operates on a tile-based rasterization model, dividing the image into fixed-size tiles (typically $16 \times 16$ pixels) [G].

## How it works
The method consists of a preprocessing phase to identify and sort relevant Gaussians, followed by a pixel-parallel rendering kernel [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Set of 3D Gaussians $\mathcal{G}$, each defined by 3D mean $\mu_i$, 3D covariance $\Sigma_i$, opacity $\sigma_i$, and spherical harmonic coefficients for color $c_i$ [G].
    *   Camera parameters (view and projection matrices) [G].
    *   Image resolution and tile dimensions [G].
*   **Outputs:**
    *   Final image color buffer $C(p)$ for each pixel $p$ [S1].

### Data Structures
1.  **Key Array:** Stores pairs of `(tile_index, depth)` for every Gaussian-tile intersection [S1].
2.  **Value Array:** Stores the Gaussian index corresponding to each key [S1].
3.  **Tile Ranges:** An array indicating the start and end indices in the sorted Key/Value arrays for each tile [S1].

### Numbered Steps

1.  **Precise Tile Intersection (duplicateWithKeys):**
    For each Gaussian $G_i$, compute its projected 2D mean $\mu_{i_{2D}}$ and covariance $\Sigma_{i_{2D}}$ [S1]. A Gaussian-parallel kernel recomputes Gaussian-tile intersections to generate a key for each intersecting tile, consisting of the tile index and Gaussian depth [S1].

2.  **Inclusive Sum (InclusiveSum):**
    A CUDA primitive computes the prefix sum over all Gaussian-tile counts to allocate the exact size for the Key and Value arrays for Gaussian-to-tile mapping [S1].

3.  **Sorting (RadixSort):**
    A CUDA primitive sorts the Key array, ordering Gaussian indices by tile and then depth [S1].

4.  **Tile Range Identification (identifyTileRanges):**
    A kernel parallelized across the key array post-processes keys before pixel rendering [S1].

5.  **Pixel Rendering (Render Kernel):**
    The render kernel is parallelized across pixels [S1]. For each pixel $p$, all Gaussians within its corresponding tile are loaded and processed in depth order as determined by RadixSort [S1]. An alpha value:
    $$\alpha_i(p) = \sigma_i g_i(p)$$
    is computed for each Gaussian $G_i$, where $g_i$ is the value of the projected 2D Gaussian at pixel $p$ [S1]. The projected 2D Gaussian value is:
    $$g_i = e^q, \quad q = -\frac{1}{2}(p - \mu_{i_{2D}})\Sigma_{i_{2D}}^{-1}(p - \mu_{i_{2D}})^T$$
    where $p$ is the pixel coordinate, $\mu_{i_{2D}}$ is the 2D mean, and $\Sigma_{i_{2D}}^{-1}$ is the inverse 2D covariance [S1]. If $\alpha_i > 255$, the Gaussian is included in the alpha compositing of the pixel color $C$, given by:
    $$C(p) = \sum_{i \in \mathcal{N}} c_i \alpha_i(p) \prod_{j=1}^{i-1} (1 - \alpha_j(p))$$
    where $\mathcal{N}$ is the set of surviving Gaussians in the tile, sorted by depth [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_2d(mu_3d, Sigma_3d, W, P):
    """Projects 3D Gaussian to 2D using view (W) and projection (P) matrices."""
    # Standard perspective projection and Jacobian derivation [G]
    mu_2d = (P @ (W @ mu_3d))[:2] / (P @ (W @ mu_3d))[2]
    J = P @ W
    cov_2d = J[:2, :2] @ Sigma_3d @ J[:2, :2].T
    return mu_2d, cov_2d

def find_precise_intersecting_tiles(mu_2d, Sigma_2d, tile_size, img_w, img_h):
    """Determines which tiles intersect the 2D Gaussian extent."""
    # Compute bounding box from 2D covariance eigenvalues or Mahalanobis distance [G]
    tiles = []
    for ty in range(math.ceil(img_h / tile_size)):
        for tx in range(math.ceil(img_w / tile_size)):
            # Check intersection between tile AABB and Gaussian ellipse
            if intersects_tile(mu_2d, Sigma_2d, tx, ty, tile_size):
                tiles.append(ty * (img_w // tile_size) + tx)
    return tiles

def intersects_tile(mu, cov, tx, ty, ts):
    """Placeholder for precise ellipse-AABB intersection test [G]."""
    return True  # Simplified for structure; implement standard geometric check

def inclusive_sum(counts):
    """Computes prefix sum for array allocation."""
    prefix = [0] * len(counts)
    acc = 0
    for i, c in enumerate(counts):
        prefix[i] = acc
        acc += c
    return prefix

def radix_sort(keys):
    """Sorts list of (tile_idx, depth) tuples by tile_idx then depth."""
    return sorted(keys, key=lambda x: (x[0], x[1]))

def compute_ranges(sorted_keys):
    """Finds start and end indices in sorted arrays for each tile."""
    ranges = {}
    if not sorted_keys:
        return ranges
    start = 0
    for i in range(1, len(sorted_keys)):
        if sorted_keys[i][0] != sorted_keys[i-1][0]:
            ranges[sorted_keys[i-1][0]] = (start, i)
            start = i
    ranges[sorted_keys[-1][0]] = (start, len(sorted_keys))
    return ranges

def preprocess_gaussians(gaussians, camera, image_dims):
    W, P = camera.W, camera.P
    tile_size, img_w, img_h = image_dims.tile_size, image_dims.w, image_dims.h
    keys, values = [], []
    counts = []
    
    for i, g in enumerate(gaussians):
        mu_2d, Sigma_2d = project_2d(g.mu_3d, g.Sigma_3d, W, P)
        depth = g.mu_3d.z
        intersecting = find_precise_intersecting_tiles(mu_2d, Sigma_2d, tile_size, img_w, img_h)
        counts.append(len(intersecting))
        for t_idx in intersecting:
            keys.append((t_idx, depth))
            values.append(i)
            
    offsets = inclusive_sum(counts)
    sorted_keys = radix_sort(keys)
    sorted_values = [values[i] for i in sorted(range(len(keys)), key=lambda k: keys[k])]
    tile_ranges = compute_ranges(sorted_keys)
    return sorted_keys, sorted_values, tile_ranges

def render_pixel(p, sorted_keys, sorted_values, tile_ranges, gaussians, image_dims):
    tile_size = image_dims.tile_size
    tile_idx = (p.y // tile_size) * (image_dims.w // tile_size) + (p.x // tile_size)
    if tile_idx not in tile_ranges:
        return (0.0, 0.0, 0.0)
        
    start, end = tile_ranges[tile_idx]
    final_color = (0.0, 0.0, 0.0)
    transmittance = 1.0
    
    for k in range(start, end):
        g_idx = sorted_values[k]
        g = gaussians[g_idx]
        mu_2d, Sigma_2d_inv = g.mu_2d, g.Sigma_2d_inv
        
        diff = p - mu_2d
        q = -0.5 * (diff @ Sigma_2d_inv @ diff.T)
        g_val = math.exp(q)
        alpha = g.opacity * g_val
        
        if alpha > 255:
            final_color += (g.color * alpha * transmittance)
            transmittance *= (1.0 - alpha)
            if transmittance < 1e-4:
                break
                
    return final_color
```

### Parameters and Edge Cases
*   **Alpha Threshold:** The source explicitly states the condition $\alpha_i > 255$ [S1]. In standard floating-point implementations where $\alpha \in [0, 1]$, this condition is impossible [G]. This suggests either a fixed-point representation (e.g., 8-bit integer alpha where 255 is max) or a specific implementation detail not fully elaborated in the provided text [S1]. Implementers should verify the data type of $\alpha$ in the source code context [G].
*   **Precision:** The precise intersection test avoids false positives from coarse bounding box culling, reducing the number of Gaussians processed per pixel [S1].
*   **Degenerate Input:** If a Gaussian has a singular 2D covariance matrix, the inverse $\Sigma_{i_{2D}}^{-1}$ is undefined [G]. Standard regularization or clamping of eigenvalues is required [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Speedy-Splat achieves significant speedups by reducing the number of Gaussians processed per pixel through precise culling and efficient parallel sorting [S1].
*   **Strengths:** Reduces overestimation of Gaussian extents; handles overparameterized models efficiently [S1].
*   **Limitations:** The sorting step adds overhead; the alpha threshold condition ($>255$) requires careful implementation regarding data types [S1].

## Background
Speedy-Splat was introduced in the paper "Speedy-Splat: Fast 3D Gaussian Splatting with Sparse Pixels and Sparse Primitives" [S1]. The method addresses inefficiencies in the standard 3D Gaussian Splatting pipeline, specifically the overestimation of Gaussian extents and the computational cost associated with overparameterized models [S1]. It builds on the tile-based rasterization model common in modern GPU architectures [G].

## Sources
[S1] Speedy-Splat: Fast 3D Gaussian Splatting with Sparse Pixels and Sparse Primitives, https://doi.org/10.1109/cvpr52734.2025.02006, fetched 2026-10-26
