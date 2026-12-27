# Block Culling

Also called: RT+Cull

## Overview
Block culling is an optimization technique for volume rendering that reduces the time required to reach content values inside RGBA volumes by skipping blocks that do not contribute to the visible result [S1, unofficial]. It is particularly effective when sparsity in the volume data results from runtime parameters, such as a narrower allowed density range, rather than inherent data sparsity [S1, unofficial].

## How it works
Block culling integrates with hardware ray tracing to evaluate whether a block contains relevant content before performing expensive ray marching or traversal steps [S1, unofficial].

**Inputs and Outputs:**
- **Input:** A hierarchical volume data structure (e.g., bricks or blocks), a user-defined content range (density/opacity thresholds), and ray intersection data [S1, unofficial].
- **Output:** A rendered image with reduced computation time by skipping irrelevant blocks [S1, unofficial].

**Data Structures:**
The method operates on blocks within a volume hierarchy [S1, unofficial]. Each block requires metadata indicating its content range (min/max density or opacity) [G].

**Steps:**
1. **Ray-Block Intersection:** Determine if a ray intersects a block in the hierarchy [G].
2. **Content Range Check:** Compare the block's stored content range against the user-requested content range [G].
3. **Culling Decision:** If the block's content range does not overlap with the user-requested range, the block is skipped [G]. If there is an overlap, the block is processed [S1, unofficial].
4. **Traversal/Rendering:** Proceed with standard ray tracing or block walking for non-culled blocks [S1, unofficial].

**Parameters:**
- **User-requested content range:** The density/opacity interval of interest [S1, unofficial].
- **Block content range:** Precomputed min/max values for each block [S1, unofficial].

**Edge Cases and Pitfalls:**
- **No Culling Benefit:** If the user-requested content range is greater than or equal to the actual content range of the volume, block culling provides no significant performance gain [S1, unofficial].
- **Performance Regression:** The method does not cause significant performance regression when it cannot impact performance (i.e., when no blocks are culled) [S1, unofficial].
- **Sparse Content:** If the volume is inherently too sparse, block culling may not be as effective as block walking, and the overhead of checking ranges might outweigh benefits if not optimized [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def block_culling(ray_origin, ray_direction, block, user_range_min, user_range_max):
    # 1. Ray-Block Intersection (AABB slab method) [G]
    t_min = 0.0
    t_max = float('inf')
    for i in range(3):
        if ray_direction[i] == 0:
            if ray_origin[i] < block.bounds_min[i] or ray_origin[i] > block.bounds_max[i]:
                return None  # Ray misses block
        else:
            t1 = (block.bounds_min[i] - ray_origin[i]) / ray_direction[i]
            t2 = (block.bounds_max[i] - ray_origin[i]) / ray_direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min > t_max or t_max < 0:
        return None  # Ray misses block

    # 2. Content Range Check [G]
    if block.content_max < user_range_min or block.content_min > user_range_max:
        return None  # Cull this block

    # 3. Process block [G]
    if block.is_leaf:
        # Standard ray marching for leaf blocks [G]
        pass

    # 4. Recurse into children [G]
    results = []
    for child in block.children:
        result = block_culling(ray_origin, ray_direction, child, user_range_min, user_range_max)
        if result is not None:
            results.append(result)
    # Composite results from children [G]
    pass
```

## Subtopics

### [Edit Culling](16389-edit-culling.md)
Edit culling is a technique used during the construction of Signed Distance Field (SDF) bricks to reduce the number of edits evaluated per brick, thereby reducing construction latency. It determines which edits affect a sub-brick based on the principle that a sub-brick is entirely encapsulated by its parent, ensuring that no edit affecting the child is missed while culling those that do not. It sets itself apart from sibling methods by focusing on the hierarchical relationship between parent and child bricks to minimize redundant distance evaluations during the critical construction phase.

### Block Walking with Culling
Block walking with culling combines block walking and block culling algorithms to reduce the time to reach content values inside RGBA volumes [S1, unofficial]. In block traversal mode, 'RT+Walk+Cull' achieved 5.543ms on Fish (a) and 6.945ms on Fish (c) [S1, unofficial]. In blend mode, 'RT+Walk+Cull' achieved 107.725ms on Fish (a) and 11.892ms on Fish (c) [S1, unofficial]. The combination results in the best performance on average compared to using either technique alone or standard ray tracing [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Time:** Time complexity is reduced by skipping irrelevant blocks, with gains most significant when sparsity results from runtime parameters [S1, unofficial].
- **Memory:** Memory complexity requires storing content range metadata for each block, with no additional significant overhead noted [G].

**Measured Performance:**
- **Block Traversal Mode:**
  - Fish (c): RT+Cull achieved 4.823ms vs 7.375ms for RT [S1, unofficial].
  - Fish (a): RT+Cull achieved 9.740ms vs 9.745ms for RT [S1, unofficial].
  - Fish (b): RT+Cull achieved 8.978ms vs 9.469ms for RT [S1, unofficial].
  - Chip (d): RT+Cull achieved 2.309ms vs 2.310ms for RT [S1, unofficial].
  - Rock (e): RT+Cull achieved 7.949ms vs 7.949ms for RT [S1, unofficial].
  - Rock (f): RT+Cull achieved 8.378ms vs 8.376ms for RT [S1, unofficial].
  - Rock (g): RT+Cull achieved 8.385ms vs 8.449ms for RT [S1, unofficial].
  - Rock (h): RT+Cull achieved 7.897ms vs 9.009ms for RT [S1, unofficial].
- **Blend Mode:**
  - Fish (c): RT+Cull achieved 8.079ms vs 10.798ms for RT [S1, unofficial].
  - Fish (a): RT+Cull achieved 113.780ms vs 113.983ms for RT [S1, unofficial].
  - Fish (b): RT+Cull achieved 70.074ms vs 70.741ms for RT [S1, unofficial].
  - Chip (d): RT+Cull achieved 15.132ms vs 15.098ms for RT [S1, unofficial].
  - Rock (e): RT+Cull achieved 92.304ms vs 92.331ms for RT [S1, unofficial].
  - Rock (f): RT+Cull achieved 92.462ms vs 92.623ms for RT [S1, unofficial].
  - Rock (g): RT+Cull achieved 49.020ms vs 49.117ms for RT [S1, unofficial].
  - Rock (h): RT+Cull achieved 32.677ms vs 34.060ms for RT [S1, unofficial].

**Scaling:**
- Performance gains are consistent across different datasets (Fish, Chip, Rock) when sparsity is present [S1, unofficial].
- No significant performance regression occurs when no blocks are culled [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Strengths include effectiveness for runtime-adjustable density ranges and no significant penalty when ineffective [S1, unofficial].
- **Limitations:** Limitations include reduced effectiveness when content is inherently too sparse and the requirement for precomputed content ranges [S1, unofficial].

**When to Use:**
- Use when sparsity is due to runtime parameters rather than inherent data sparsity [S1, unofficial].
- Use in conjunction with block walking for optimal performance [S1, unofficial].

**When Not to Use:**
- No significant performance regression occurs when the user-requested content range covers the entire actual content range [S1, unofficial].
- Avoid when content is inherently too sparse, as block walking may be more effective [S1, unofficial].

## Background
Block culling is applied in sparse volume rendering using hardware ray tracing [S1, unofficial]. It addresses performance challenges of rendering large, sparse RGBA volumes by leveraging the hierarchical block structure to skip irrelevant data [S1, unofficial]. The technique is part of a broader set of optimizations including block walking [S1, unofficial].

## Sources
[S1] Sparse Volume Rendering using Hardware Ray Tracing and Block ..., https://gpuopen.com/download/SA2021_BlockWalk.pdf, fetched 2026-10-26 (unofficial)
