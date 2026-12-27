# Speedy-Splat Rendering Pipeline

Also called: Speedy-Splat

## Overview
Speedy-Splat is a rasterization optimization for 3D Gaussian Splatting that reduces computational waste by computing precise Gaussian-tile intersections and leveraging sparse sorting for efficient rendering [S1]. It addresses the overestimation of Gaussian extents and the heavy overparameterization of 3D-GS models, which lead to unnecessary processing of non-intersecting or negligible Gaussians [S1]. Unlike standard pipelines that use axis-aligned bounding boxes derived from eigenvalues, Speedy-Splat computes exact intersections to generate a sparse mapping of Gaussians to tiles [S1].

## How it works
The pipeline operates in four main stages: precise tile intersection, key generation, sorting, and pixel-wise rendering [S1].

### Inputs and Outputs
**Inputs:**
- Set of 3D Gaussians $\mathcal{G} = \{G_i\}$, each defined by mean $\mu_i$, covariance $\Sigma_i$, opacity $\sigma_i$, and color $c_i$ [S1].
- Camera parameters (view and projection matrices) [G].
- Image resolution and tile size (typically $16 \times 16$ pixels) [G].

**Outputs:**
- Rendered image $C(p)$ for each pixel $p$ [S1].

### Data Structures
1.  **Key Array:** A 1D array where each entry corresponds to a Gaussian-tile intersection [S1]. Each key contains a tile index (integer) and a Gaussian depth (float, camera-space $z$) [S1].
2.  **Value Array:** Parallel to the Key Array, storing Gaussian indices [S1].
3.  **Tile Ranges:** An array mapping each tile index to a start and end index in the sorted Key/Value arrays [S1].

### Numbered Steps

1.  **Precise Tile Intersection (`duplicateWithKeys`):**
    For each Gaussian $G_i$, determine which tiles it intersects [S1]. Unlike standard methods that use an AABB based on the maximum eigenvalue $\lambda_{\max}$ of the projected covariance $\Sigma_{i_{2D}}$, Speedy-Splat performs a precise check [S1]. The source notes that standard GS "grossly overestimates the extent" [S1]. The kernel `duplicateWithKeys` recomputes these intersections [S1]. For every tile $T$ intersected by $G_i$, a key is generated containing the tile index and the Gaussian's depth [S1].

2.  **Inclusive Sum (`InclusiveSum`):**
    Compute the prefix sum of the number of intersecting tiles per Gaussian [S1]. This determines the allocation size for the Key and Value arrays and helps in mapping the sparse intersections to contiguous memory [S1].

3.  **Sorting (`RadixSort`):**
    Sort the Key array using a CUDA Radix Sort primitive [S1]. The sorting order is primarily by tile index, and secondarily by Gaussian depth (camera-space $z$) within each tile [S1]. This ensures that when rendering a tile, Gaussians are processed in front-to-back order [S1].

4.  **Identify Tile Ranges (`identifyTileRanges`):**
    A kernel parallelized across the key array post-processes the sorted keys to determine the start and end indices in the sorted array for each tile [S1]. This allows the render kernel to quickly locate the subset of Gaussians belonging to a specific tile [S1].

5.  **Pixel-wise Rendering:**
    The render kernel is parallelized across pixels [S1]. For each pixel $p$:
    a. Identify the tile $T$ containing $p$ [G].
    b. Retrieve the range of Gaussians associated with $T$ from the sorted arrays [S1].
    c. Iterate through the Gaussians in this range (which are already sorted by depth) [S1].
    d. For each Gaussian $G_i$, compute the projected 2D Gaussian value $g_i(p)$:
       $$g_i(p) = e^q, \quad q = -\frac{1}{2}(p - \mu_{i_{2D}})\Sigma_{i_{2D}}^{-1}(p - \mu_{i_{2D}})^T$$
       where $\mu_{i_{2D}}$ is the 2D mean and $\Sigma_{i_{2D}}^{-1}$ is the inverse 2D covariance [S1].
    e. Compute the alpha value:
       $$\alpha_i(p) = \sigma_i g_i(p)$$
       where $\sigma_i$ is the opacity of $G_i$ [S1].
    f. **Threshold Check:** If $\alpha_i > 255$, include $G_i$ in the compositing [S1]. The source explicitly states the condition $\alpha_i > 255$ [S1]. This implies that $\alpha_i$ is scaled (e.g., multiplied by 255) or compared against an integer representation, as standard alpha is in $[0,1]$ [S1].
    g. **Compositing:** Update the pixel color $C(p)$ using alpha compositing:
       $$C(p) = \sum_{i \in \mathcal{N}} c_i \alpha_i(p) \prod_{j=1}^{i-1} (1 - \alpha_j(p))$$
       where $\mathcal{N}$ is the set of Gaussians in the tile processed in depth order, and $c_i$ is the color of Gaussian $i$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def speedy_splat_render(Gaussians, Camera, ImageWidth, ImageHeight, TileSize):
    # Step 1: Precise Tile Intersection (duplicateWithKeys)
    keys = []
    values = []
    num_tiles_x = (ImageWidth + TileSize - 1) // TileSize
    num_tiles_y = (ImageHeight + TileSize - 1) // TileSize
    num_tiles = num_tiles_x * num_tiles_y
    
    for i, G in enumerate(Gaussians):
        mu_2D, Sigma_2D = project_gaussian_2d(G, Camera)
        intersecting_tiles = get_precise_intersecting_tiles(mu_2D, Sigma_2D, TileSize, ImageWidth, ImageHeight)
        
        for tile_idx in intersecting_tiles:
            depth = G.mean.z
            # Pack tile index and depth into a single 64-bit key for sorting
            key = (tile_idx << 32) | int(depth * 1000) & 0xFFFFFFFF
            keys.append(key)
            values.append(i)
            
    # Step 2: Inclusive Sum (InclusiveSum)
    tile_counts = [0] * num_tiles
    for key in keys:
        tile_idx = key >> 32
        tile_counts[tile_idx] += 1
        
    tile_ranges = inclusive_sum(tile_counts)
    
    # Step 3: Sorting (RadixSort)
    # Stable sort by tile index (high bits), then depth (low bits) [S1]
    combined = sorted(zip(keys, values), key=lambda x: x[0])
    sorted_keys = [c[0] for c in combined]
    sorted_values = [c[1] for c in combined]
    
    # Step 4: Identify Tile Ranges (identifyTileRanges)
    # Compute end indices from start indices and counts
    tile_start_end = []
    for t in range(num_tiles):
        start = tile_ranges[t]
        end = start + tile_counts[t]
        tile_start_end.append((start, end))
    
    # Step 5: Render Kernel (Parallelized across pixels)
    Image = [[(0.0, 0.0, 0.0) for _ in range(ImageWidth)] for _ in range(ImageHeight)]
    
    for y in range(ImageHeight):
        for x in range(ImageWidth):
            p = (x, y)
            tile_idx = (y // TileSize) * num_tiles_x + (x // TileSize)
            start, end = tile_start_end[tile_idx]
            
            T = 1.0
            C_pixel = (0.0, 0.0, 0.0)
            
            for k in range(start, end):
                g_idx = sorted_values[k]
                G = Gaussians[g_idx]
                
                mu_2D, Sigma_2D = project_gaussian_2d(G, Camera)
                diff_x = p[0] - mu_2D[0]
                diff_y = p[1] - mu_2D[1]
                inv_Sigma = inv_2x2(Sigma_2D)
                q = -0.5 * (inv_Sigma[0][0] * diff_x**2 + (inv_Sigma[0][1] + inv_Sigma[1][0]) * diff_x * diff_y + inv_Sigma[1][1] * diff_y**2)
                g_val = exp(q)
                
                alpha = G.opacity * g_val
                
                if alpha > 255:
                    C_pixel = (
                        C_pixel[0] + G.color[0] * alpha * T,
                        C_pixel[1] + G.color[1] * alpha * T,
                        C_pixel[2] + G.color[2] * alpha * T
                    )
                    T *= (1.0 - alpha)
                    
            Image[y][x] = C_pixel
            
    return Image

def project_gaussian_2d(G, Camera):
    # Projects 3D Gaussian mean and covariance to 2D screen space using Jacobian of projective transform [G]
    return G.mean_2d, G.cov_2d

def get_precise_intersecting_tiles(mu_2D, Sigma_2D, TileSize, ImageWidth, ImageHeight):
    # Computes exact tile indices intersecting the projected Gaussian [S1]
    # Uses a bounding box derived from the 2D mean and covariance extent
    tiles = []
    extent_x = 3.0 * sqrt(Sigma_2D[0][0])
    extent_y = 3.0 * sqrt(Sigma_2D[1][1])
    min_x = max(0, int((mu_2D[0] - extent_x) // TileSize))
    max_x = min(ImageWidth // TileSize, int((mu_2D[0] + extent_x) // TileSize) + 1)
    min_y = max(0, int((mu_2D[1] - extent_y) // TileSize))
    max_y = min(ImageHeight // TileSize, int((mu_2D[1] + extent_y) // TileSize) + 1)
    for ty in range(min_y, max_y):
        for tx in range(min_x, max_x):
            tiles.append(ty * (ImageWidth // TileSize) + tx)
    return tiles

def inclusive_sum(counts):
    prefix = [0] * len(counts)
    acc = 0
    for i, c in enumerate(counts):
        prefix[i] = acc
        acc += c
    return prefix

def inv_2x2(M):
    # Standard 2x2 matrix inverse [G]
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return [[M[1][1]/det, -M[0][1]/det], [-M[1][0]/det, M[0][0]/det]]

def exp(x):
    # Standard exponential function [G]
    return math.exp(x)

def sqrt(x):
    # Standard square root function [G]
    return math.sqrt(x)
```

### Parameters and Edge Cases
-   **Threshold:** The condition $\alpha_i > 255$ is critical [S1]. If $\alpha_i$ is computed as a float in $[0,1]$, this condition will never be met unless $\alpha_i$ is scaled by 255 [S1].
-   **Precision:** The use of Radix Sort requires converting floating-point depth to integers [S1]. Care must be taken to preserve the ordering of depths [G].
-   **Degenerate Input:** If a Gaussian has zero opacity or is far from the camera, it may not intersect any tiles and will be excluded naturally by the intersection step [S1].

## Operating characteristics
-   **Time Complexity:** Not given in the sources.
-   **Memory Complexity:** Requires storage for the Key and Value arrays, proportional to the number of intersections [S1]. This is sparse, so it is much smaller than the dense AABB approach if many Gaussians do not intersect tiles [S1].
-   **Strengths:** Reduces overestimation of Gaussian extents, leading to fewer Gaussians processed per pixel [S1]. Efficient sorting and sparse data structures improve performance on large scenes [S1].
-   **Limitations:** Requires precise intersection calculation, which may be more complex than AABB checks [S1].

## Background
Speedy-Splat was introduced in the paper "Speedy-Splat: Fast 3D Gaussian Splatting with Sparse Pixels and Sparse Primitives" [S1]. It addresses inefficiencies in the standard 3D Gaussian Splatting pipeline, specifically the overestimation of Gaussian extents and the overparameterization of the models [S1]. The method leverages CUDA primitives for efficient sorting and parallel processing [S1].

## Sources
[S1] Speedy-Splat: Fast 3D Gaussian Splatting with Sparse Pixels and Sparse Primitives, https://doi.org/10.1109/cvpr52734.2025.02006, fetched 2026-10-26
