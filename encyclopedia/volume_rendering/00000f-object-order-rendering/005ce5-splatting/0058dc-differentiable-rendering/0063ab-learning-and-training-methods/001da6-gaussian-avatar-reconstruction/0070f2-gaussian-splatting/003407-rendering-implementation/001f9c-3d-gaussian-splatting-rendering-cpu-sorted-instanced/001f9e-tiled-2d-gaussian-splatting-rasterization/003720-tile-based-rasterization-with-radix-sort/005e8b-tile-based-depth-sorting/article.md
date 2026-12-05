# Tile-based Depth Sorting

Also called: StopThePop, STP

## Overview
Tile-based Depth Sorting replaces the standard per-ray depth sorting mechanism with tile-based sorting to ensure consistent sorting order within a local region [S1][S2, unofficial]. It mitigates "popping" artifacts caused by per-ray depth sorting inconsistencies when viewpoints rotate [S1][S2, unofficial]. It sets itself apart from standard 3D Gaussian Splatting by enforcing consistent depth ordering across local tile regions rather than per-ray, reducing view-dependent cheating artifacts [S2, unofficial].

## How it works
The method builds on the shared principles of tile-based rasterization with radix sort [Tile-based Rasterization with Radix Sort](7921-tile-based-rasterization-with-radix-sort.md). It operates on projected 3D Gaussians and outputs a sorted splat list per tile for front-to-back alpha compositing [G].

**Data Structures:**
*   **Work Item:** A struct containing `tile_id` (uint32), `gaussian_index` (uint32), and `key` (uint64) [G].
*   **Work Item Array:** A contiguous GPU-accessible array of size $N_{items}$, where $N_{items}$ is the total number of Gaussian-tile intersections [G].

**Steps:**
1.  **Tile Assignment:** Each Gaussian is assigned to every tile whose axis-aligned bounding box intersects its projected footprint. If a Gaussian overlaps $k$ tiles, it is duplicated into $k$ work items [G].
2.  **Key Construction:** For each work item, a 64-bit integer key is constructed: $\text{key} = (\text{tile\_id} \ll 32) \mid (\text{uint32\_t})Z_c$. The upper 32 bits store the tile ID, and the lower 32 bits store the camera-space depth cast to an unsigned 32-bit integer, preserving monotonicity for sorting [G].
3.  **Global Radix Sort:** A single GPU radix sort is performed on all work items using the 64-bit keys. This simultaneously bins items by tile ID (ensuring contiguity) and sorts them by depth within each tile [G].
4.  **Tile Range Identification:** After sorting, the start and end indices for each tile's contiguous block are identified by comparing the upper 32 bits of adjacent keys in the sorted array [G].
5.  **Tile-Based Rendering:** For each tile, a GPU thread block processes the contiguous list of sorted splats, iterating through them to perform front-to-back alpha compositing for each pixel in the tile [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tile_based_depth_sorting(gaussians, tile_size, image_dims):
    # 1. Tile Assignment & Key Construction [G]
    work_items = []
    grid_w = (image_dims[0] + tile_size - 1) // tile_size
    for i, g in enumerate(gaussians):
        # Compute tile bounds from 2D covariance and mean [G]
        sigma_x, sigma_y = sqrt(g.cov_2d[0, 0]), sqrt(g.cov_2d[1, 1])
        min_tx = max(0, int((g.mu_2d[0] - 2 * sigma_x) / tile_size))
        max_tx = min(image_dims[0] // tile_size, int((g.mu_2d[0] + 2 * sigma_x) / tile_size))
        min_ty = max(0, int((g.mu_2d[1] - 2 * sigma_y) / tile_size))
        max_ty = min(image_dims[1] // tile_size, int((g.mu_2d[1] + 2 * sigma_y) / tile_size))
        for ty in range(min_ty, max_ty + 1):
            for tx in range(min_tx, max_tx + 1):
                tid = ty * grid_w + tx
                # Pack tile_id and depth into 64-bit key [G]
                key = (tid << 32) | (int(g.Z_c) & 0xFFFFFFFF)
                work_items.append((tid, i, key))

    # 2. Global Radix Sort [G]
    work_items.sort(key=lambda item: item[2])

    # 3. Tile Range Identification [G]
    tile_ranges = {}
    for idx, (tid, _, _) in enumerate(work_items):
        if tid not in tile_ranges:
            tile_ranges[tid] = {'start': idx, 'end': idx}
        else:
            tile_ranges[tid]['end'] = idx

    # 4. Tile-Based Rendering [G]
    for tid, rng in tile_ranges.items():
        tile_splats = work_items[rng['start']:rng['end'] + 1]
        # Iterate splats and perform front-to-back alpha compositing per pixel [G]
        pass
```

**Parameters:**
*   **Tile Size:** Typically $16 \times 16$ or $32 \times 32$ pixels [G].
*   **Depth Precision:** 32-bit unsigned integer for $Z_c$ [G].

**Edge Cases and Pitfalls:**
*   **Viewpoint Rotation:** Standard per-ray sorting leads to less faithful results when the viewpoint is rotated [S2, unofficial]. Tile-based sorting mitigates this by ensuring consistent sorting order in a local region [S1][S2, unofficial].
*   **Depth Quantization:** Casting $Z_c$ to uint32 may cause precision loss at extreme depth ranges; clamping or log-depth mapping is recommended [G].

## Subtopics

### [Per-tile Sorting and Per-pixel Resorting](9984-per-tile-sorting-and-per-pixel-resorting.md)
A rasterization strategy designed to mitigate "popping" artifacts in surface-based volumetric representations where Gaussian distributions are concentrated on surfaces. It addresses the sensitivity of alpha-blending order by replacing inconsistent per-ray depth sorting with a two-stage approach: coarse global ordering via per-tile depth approximation and fine local ordering via per-pixel resorting. This method sets itself apart from standard 3D Gaussian Splatting by enforcing strict consistency between forward rendering and backward gradient computation traversal orders, thereby eliminating streak-like and blocky artifacts introduced by single-ray approximations.

## Operating characteristics
*   **Time Complexity:** Dominated by the global radix sort, which is $O(N \log N)$ or $O(N)$ depending on the radix sort implementation, where $N$ is the number of work items [G].
*   **Memory Complexity:** $O(N)$ for storing the sorted keys and splat indices [G].
*   **Strengths:** Mitigates popping artifacts caused by per-ray depth sorting inconsistencies [S1][S2, unofficial]. Ensures consistent sorting order in a local region [S1][S2, unofficial].
*   **Limitations:** Requires additional sorting overhead compared to simple per-ray sorting [G].
*   **When to Use:** When rendering surface-based volumetric representations where popping artifacts are visible during viewpoint rotation [S1][S2, unofficial].

## Background
The method was introduced in the paper "StopThePop" [S1][S2, unofficial]. It addresses a specific issue in 3D Gaussian Splatting where the per-ray depth sorting mechanism leads to popping artifacts, particularly when the viewpoint is rotated [S1][S2, unofficial]. The method replaces per-ray depth sorting with tile-based sorting to ensure consistent sorting order in a local region [S1][S2, unofficial].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
