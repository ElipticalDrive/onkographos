# Two-Stage Sorting

Also called: Schutz et al. sorting, Separate Sorting, Two-pass sorting

## Overview
Two-Stage Sorting is a sorting optimization for volume rendering pipelines that splits the generation of depth-sorted per-tile splat lists into two separate radix sort routines to reduce VRAM usage and computational complexity [S1]. It sets itself apart from single-stage approaches by decoupling depth ordering from tile assignment, allowing the use of smaller key sizes (32-bit and 16-bit) instead of a single large key [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $n$ visible Gaussians, each with a depth value $\hat{\mu}_z$ and a spatial position determining its tile assignment [S1].
*   **Output:** Depth-sorted lists of splats for each tile, ready for rasterization [S1].

**Data Structures:**
1.  **Compacted Depth Buffer:** Stores indices of visible Gaussians and their 32-bit depth values [S1].
2.  **Intermediate Gaussian Values:** Stores attributes needed for rasterization and blending [S1]. These are kept in their original order and are not compacted to avoid additional indirection during gradient computation [S1].
3.  **Tile Keys Buffer:** Stores the 16-bit (or 32-bit for high resolutions) tile indices for each Gaussian, used as keys for the second sort [S1].

**Parameters:**
*   **Tile Size:** $16 \times 16$ pixels [S1].
*   **Max Resolution for 16-bit Tile Indices:** $2^{16} \times 256$ (roughly 16 megapixels) [S1].
*   **Sorting Algorithm:** Must be stable (e.g., radix sort) to maintain the depth order established in the first stage [S1].

**Steps:**
1.  **Pre-processing:** Identify indices of all visible Gaussians and their depth $\hat{\mu}_z$, writing them to compacted buffers using an atomic counter [S1].
2.  **First Sort (Depth):** Perform a radix sort using 32-bit keys to establish depth ordering of the Gaussians [S1].
3.  **Second Sort (Tile):** Perform a radix sort using 16-bit keys (or 32-bit for very high resolutions) to sort splats into per-tile lists [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_stage_sort(gaussians, tile_size=16, image_width=1920, image_height=1080):
    # Step 1: Pre-processing
    # Identify indices of all visible Gaussians and their depth, writing them to compacted buffers using an atomic counter [S1].
    visible_indices = [i for i, g in enumerate(gaussians) if g.visible]
    depth_buffer = [gaussians[i].depth for i in visible_indices]
    gaussian_indices = visible_indices

    # Intermediate Gaussian values are kept in original order/structure and NOT compacted to avoid indirection during gradient computation [S1].

    # Step 2: First Sort (Depth)
    # Perform a radix sort using 32-bit keys to establish depth ordering of the Gaussians [S1].
    depth_sorted_perm = radix_sort_32bit(depth_buffer, gaussian_indices)
    depth_sorted_indices = [gaussian_indices[i] for i in depth_sorted_perm]

    # Step 3: Second Sort (Tile)
    # Calculate tile indices for each Gaussian [S1].
    num_tiles_x = (image_width + tile_size - 1) // tile_size
    tile_indices = []
    for idx in depth_sorted_indices:
        tile_x = int(gaussians[idx].pos.x) // tile_size
        tile_y = int(gaussians[idx].pos.y) // tile_size
        tile_idx = tile_y * num_tiles_x + tile_x
        tile_indices.append(tile_idx)

    # Perform a radix sort using 16-bit keys (or 32-bit for very high resolutions) to sort splats into per-tile lists [S1].
    # Stability preserves depth order within tiles.
    tile_sorted_perm = radix_sort_16bit(tile_indices, range(len(depth_sorted_indices)))
    tile_sorted_indices = [depth_sorted_indices[i] for i in tile_sorted_perm]

    # Construct per-tile lists
    per_tile_lists = build_per_tile_lists(tile_sorted_indices, tile_indices, num_tiles_x)
    return per_tile_lists

def radix_sort_32bit(keys, values):
    # [G] Standard LSD radix sort for 32-bit integers.
    buckets = [[] for _ in range(256)]
    for k, v in zip(keys, values):
        buckets[(k >> 0) & 0xFF].append((k, v))
    result = []
    for b in buckets:
        for k, v in b:
            result.append(v)
    buckets = [[] for _ in range(256)]
    for k, v in zip(keys, result):
        buckets[(k >> 8) & 0xFF].append((k, v))
    result = []
    for b in buckets:
        for k, v in b:
            result.append(v)
    buckets = [[] for _ in range(256)]
    for k, v in zip(keys, result):
        buckets[(k >> 16) & 0xFF].append((k, v))
    result = []
    for b in buckets:
        for k, v in b:
            result.append(v)
    buckets = [[] for _ in range(256)]
    for k, v in zip(keys, result):
        buckets[(k >> 24) & 0xFF].append((k, v))
    result = []
    for b in buckets:
        for k, v in b:
            result.append(v)
    return result

def radix_sort_16bit(keys, values):
    # [G] Standard LSD radix sort for 16-bit integers.
    buckets = [[] for _ in range(256)]
    for k, v in zip(keys, values):
        buckets[(k >> 0) & 0xFF].append((k, v))
    result = []
    for b in buckets:
        for k, v in b:
            result.append(v)
    buckets = [[] for _ in range(256)]
    for k, v in zip(keys, result):
        buckets[(k >> 8) & 0xFF].append((k, v))
    result = []
    for b in buckets:
        for k, v in b:
            result.append(v)
    return result

def build_per_tile_lists(sorted_indices, tile_indices, num_tiles_x):
    # [G] Constructs a flat buffer or list-of-lists mapping tile IDs to splat indices.
    tile_map = {}
    for idx in sorted_indices:
        t_idx = tile_indices[idx]
        if t_idx not in tile_map:
            tile_map[t_idx] = []
        tile_map[t_idx].append(idx)
    return tile_map
```

**Edge Cases and Pitfalls:**
*   **Resolution Limit:** Tile indices must fit in 16 bits [S1]. For resolutions exceeding roughly 16 megapixels, 32-bit keys must be used for the second sort [S1].
*   **Non-Multiples of 16:** If image dimensions are not a multiple of 16, the effective max resolution for 16-bit tile indices is slightly lower [S1].
*   **Gradient Computation:** Compacting intermediate Gaussian values needed for rasterization and blending should be avoided to prevent additional indirection during the backward pass [S1].

## Operating characteristics
**Time and Memory Complexity:**
*   **Original 3DGS:** Uses a single 64-bit key sort [S1]. Assuming a 48-bit effective key size and an average of 8 tiles per Gaussian, the complexity is $O(8 \cdot (16 + 32)n) = O(384n)$ [S1].
*   **Two-Stage Sorting:**
    *   First Sort (Depth): $O(32n)$ [S1].
    *   Second Sort (Tile): $O(8 \cdot 16n) = O(128n)$ [S1].
    *   Combined Complexity: $O(32n) + O(128n) = O(160n)$ [S1].
*   **VRAM Usage:** Reduced because it eliminates the need for 64-bit data types to store sorting keys [S1].

**Strengths and Limitations:**
*   **Strengths:** Significant reduction in sorting time and VRAM usage compared to single-stage sorting, with benefits increasing as the number of Gaussians increases [S1].
*   **Limitations:** Requires a stable sorting algorithm [S1]. The 16-bit tile index limit restricts maximum resolution unless 32-bit keys are used for the second stage [S1].

**When to Use:**
*   Use when VRAM is constrained or when sorting performance is a bottleneck [S1].
*   Suitable for resolutions up to ~16 megapixels with 16-bit tile keys [S1].

**When Not to Use:**
*   For very high resolutions (>16MP) where 32-bit keys for the second stage negate some VRAM benefits [S1].
*   If the rendering pipeline does not support stable radix sorts [S1].

## Background
Two-Stage Sorting was introduced by Schutz et al. [73] as an optimization for Gaussian Splatting rendering pipelines [S1]. It addresses the computational inefficiency of single-stage radix sorts that use large keys to encode both depth and tile information [S1]. The method is implemented in Faster-GS [S1].

## Sources
[S1] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26
