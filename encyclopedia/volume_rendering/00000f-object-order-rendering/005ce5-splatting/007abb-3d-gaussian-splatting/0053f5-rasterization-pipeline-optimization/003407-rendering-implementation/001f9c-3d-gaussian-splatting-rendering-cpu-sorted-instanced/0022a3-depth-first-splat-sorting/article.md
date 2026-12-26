# Depth-First Splat Sorting

Also called: Pre-fragment depth sort, Sorting visible splats by depth

## Overview
Depth-First Splat Sorting is a preprocessing step for 3D Gaussian Splatting rendering that sorts visible Gaussian splats by camera-space depth before they are expanded into per-tile fragments [S1]. It solves the problem of high sorting overhead inherent in the original 3DGS pipeline, where fragments (one per tile a splat touches) are sorted using a combined 48-bit key [S1]. By sorting the smaller set of visible splats first, this method reduces the number of items to sort by a factor of 1.5 to 4, significantly lowering computational cost while maintaining correct depth ordering for subsequent rasterization [S1].

## How it works
The method operates on a list of staged splats (visible 3D Gaussians projected into screen space) [S1]. The goal is to produce a list of tile fragments that preserves the depth order of the original splats, allowing for efficient grouping by tile ID later [S1].

**Inputs:**
- `splat_list`: An array of $N$ visible splats. Each splat contains a camera-space `depth` value, a list of touched tile IDs, a `tile_count` (number of touched tiles), and a unique `index` [S1].

**Outputs:**
- `fragment_list`: An array of tile fragments. The total size equals the sum of touched tile counts across all splats. Fragments are stored contiguously per splat, preserving the depth-sorted order of the original splats [S1].

**Data Structures:**
Exact field layouts and bit packing are Not given in the sources. Conceptually, splats hold depth, tile IDs, counts, and indices, while fragments hold tile IDs and splat indices [S1].

**Steps:**
1. **Sort Splats by Depth**: Perform a stable 32-bit radix sort on the `splat_list` using `depth` as the key and `index` as the value [S1]. This produces a permutation of splats ordered from nearest to farthest [S1].
2. **Compute Exclusive Prefix Sum**: Calculate the exclusive prefix sum of the `tile_counts` from the sorted splats to determine storage offsets [S1]. Let $k_i$ be the number of tiles touched by the $i$-th splat in the sorted list. The offset $O_i$ for the $i$-th splat is $O_0 = 0$ and $O_i = \sum_{j=0}^{i-1} k_j$ for $i > 0$ [S1].
3. **Create Fragments**: Iterate through the sorted splats. For each splat $i$, create one fragment per touched tile ID. Store each fragment at `fragment_list[offset + j]`, where $j$ is the tile index within the splat's list [S1]. Fragments inherit the splat's depth order [S1].

**Edge Cases and Pitfalls:**
Not given in the sources.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def depth_first_splat_sort(splat_list):
    # Step 1: Stable 32-bit radix sort by depth, using original index as value [S1]
    # Note: Python's sorted is stable; a 32-bit radix sort is specified in the source [S1]
    sorted_splats = sorted(splat_list, key=lambda s: s['depth'])
    
    # Step 2: Compute exclusive prefix sum of tile counts to determine offsets [S1]
    offsets = []
    current_offset = 0
    for splat in sorted_splats:
        offsets.append(current_offset)
        current_offset += splat['tile_count']
        
    total_fragments = current_offset
    fragment_list = [None] * total_fragments
    
    # Step 3: Create fragments at computed offsets [S1]
    for i, splat in enumerate(sorted_splats):
        offset = offsets[i]
        tile_ids = splat['tile_ids']
        splat_index = splat['index']
        
        for j, tile_id in enumerate(tile_ids):
            frag_index = offset + j
            fragment_list[frag_index] = {
                'tile_id': tile_id,
                'splat_index': splat_index
            }
            # Copy attributes (position, covariance, color) from splat to fragment [G]
            
    return fragment_list
```

## Subtopics

### Exclusive Prefix Sum Fragment Creation
This variant emphasizes the use of an exclusive prefix sum to determine fragment storage offsets [S1]. It ensures that fragments from each splat are stored contiguously in the output array, inheriting the depth-sorted order of the splats [S1]. This allows for a subsequent stable sort by tile ID to group fragments per tile without breaking the depth order within each tile [S1]. The key advantage is that the initial depth sort is performed on $N$ splats rather than $M$ fragments ($M > N$), reducing sorting complexity [S1].

## Operating characteristics
- **Time and Memory Complexity**: Not given in the sources.
- **Performance**: Reduces sorting overhead by a factor of 1.5 to 4 compared to the original 3DGS approach [S1].
- **Strengths**: Lower sorting cost and simpler key generation (32-bit depth key instead of a combined 48-bit key) [S1].
- **Limitations**: Requires a subsequent stable sort by tile ID to group fragments per tile for rendering [S1]. The fragment list is not yet grouped by tile immediately after this step [S1].

## Background
This method is described in the Splatshop paper [S1] as an optimization for the rendering pipeline that sorts splats by depth before creating fragments to reduce sorting costs [S1]. It addresses the inefficiency of the original 3DGS rendering pipeline, which sorts fragments after splitting splats into tiles [S1]. By sorting splats first, it reduces the number of items to sort, leveraging the fact that the number of fragments is typically 1.5 to 4 times the number of visible splats [S1].

## Sources
[S1] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
