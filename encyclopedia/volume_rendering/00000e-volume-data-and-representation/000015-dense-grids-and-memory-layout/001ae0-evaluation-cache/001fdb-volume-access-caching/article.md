# Volume Access Caching


## Overview
Volume Access Caching caches the back sample from the current integration step for use in the next iteration, ensuring the number of texture accesses to volume data remains exactly $N$ for $N$ iterations regardless of the integration order [S1]. It sets itself apart from sibling methods like [Edge Point Caching](891-edge-point-caching.md) by reusing intermediate sample values across consecutive iterations of the same ray [S1].

## How it works
The method operates within a single ray marcher iteration loop [S1].

**Inputs and Outputs:**
*   **Input:** Current ray position $P$, step size $h$, previous back sample $V_{back}$, and volume texture [S1].
*   **Output:** Current sample value $V_{curr}$ and updated back sample $V_{back}^{curr}$ for the next iteration [S1].

**Data Structures:**
*   `V_back`: A scalar or vector variable holding the sample value at the end of the previous integration step [S1].

**Steps:**
1. For the first iteration, fetch the sample at the starting ray position [S1].
2. For each iteration $i$ from $0$ to $N-1$:
   a. Determine the current sample position $P_i$ [G].
   b. Check if $P_i$ matches the position where $V_{back}^{i-1}$ was computed [G].
   c. If matched, reuse $V_{back}^{i-1}$ as $V_{curr}$ [G].
   d. If not matched, perform a texture lookup $T(P_i)$ to obtain $V_{curr}$ [G].
   e. Perform the integration or compositing operation using $V_{curr}$ and any required forward samples [S1].
   f. Store the sample value at $P_i + h$ into $V_{back}^{i}$ for the next iteration [S1].

**Formulas:**
Let $T(P)$ be the texture lookup function [G]. Let $V_i$ be the sample value at $P_i$ [G]. Let $V_{back}^{i}$ be the cached value at $P_i + h$ [G]. For $i > 0$:
$$
V_i = \begin{cases} 
V_{back}^{i-1} & \text{if } P_i = P_{i-1} + h \\
T(P_i) & \text{otherwise}
\end{cases}
$$
The total number of texture accesses to volume data is always $N$ for $N$ iterations, independent of the integration order, because the back sample is cached for the next iteration [S1].

**Parameters:**
*   $N$: Number of sampling steps per ray [S1].

**Edge Cases and Pitfalls:**
*   **Adaptive Sampling:** If step size $h$ varies, $P_i$ may not align with $P_{i-1} + h_{prev}$, requiring a texture lookup [G].
*   **Precision:** Floating-point errors may cause position mismatches; implementers should use epsilon tolerance for position comparisons [G].
*   **Boundary Conditions:** At the start of a ray, no back sample exists, so the first sample must always be fetched [S1].

## Subtopics

### [VDB Value Accessor Caching](8756-vdb-value-accessor-caching.md)
VDB Value Accessor Caching is a mechanism for coordinate-based value queries in VDB structures that achieves average constant time complexity by exploiting the fixed four-level tree depth and spatial coherence of access patterns. It sets itself apart from [ReadAccessor (Single-Level Node Caching)](21202-readaccessor-single-level-node-caching.md) by caching the full traversal path rather than just the leaf node, enabling efficient bottom-up search for subsequent queries. When to choose it: Use it for VDB-based volume rendering where spatial coherence and fixed tree depth allow constant-time coordinate queries.

### [ReadAccessor (Single-Level Node Caching)](21202-readaccessor-single-level-node-caching.md)
ReadAccessor is a class template in OpenVDB/NanoVDB that provides optimized access to grid values and leaf nodes by caching nodes at a single tree level, eliminating the need for full tree traversal for every query. It distinguishes itself from other caching strategies by maintaining a cache depth of exactly one level (`CacheLevels = 1`). When to choose it: Use it when single-level node caching suffices and full traversal path caching is unnecessary.

### Volume File Caching
Volume File Caching manages the loading and sharing of volume data from disk to reduce I/O overhead and memory duplication [S2]. Volume datablocks with a filepath are loaded on-demand during modifier evaluation, drawing, user interface interactions, or Python code execution [S2]. `BKE_volume_load()` loads the list of grids, names, metadata, and transforms [S2]. `BKE_volume_grid_load()` loads the grid tree and voxels into memory [S2]. A global volume file cache shares grid memory between original and Copy-on-Write (CoW) datablocks, and between volume datablocks using the same filepath; only file-loaded grids are cached, not procedurally generated ones [S2]. The cache distinguishes between metadata users and tree users [S2]. If tree users drop to zero, the grid tree is freed while metadata remains for metadata users [S2]. If a grid's user count drops to zero, it is immediately freed [S2].

## Operating characteristics
*   **Time Complexity:** The number of texture accesses remains exactly $N$ for $N$ iterations regardless of integration order [S1]. However, second-order pre-integration requires only half the compositing operations of naive implementations, lowering computational cost [S1].
*   **Memory Complexity:** Requires storing one additional sample value per ray in the evaluation cache [S1].
*   **Strengths:** Maintains constant texture fetch count while reducing compositing operations for higher-order integration [S1].
*   **Limitations:** Branching for cache hits can penalize standard consumer graphics hardware [S1].
*   **When to use:** Direct volume rendering with pre-integration or higher-order integration where consecutive samples are spatially adjacent [S1].
*   **When not to use:** Adaptive sampling with large step variations may reduce cache alignment [G].

## Background
The method originates from Second Order Pre-Integrated Volume Rendering, which minimizes the discrepancy between trilinearly interpolated volume rendering and higher-order integration schemes [S1]. The technique demonstrates that higher-order integration reduces error but traditionally increases computational cost; caching the back sample maintains the same number of texture accesses ($N$) while lowering overall computational cost by reusing intermediate results [S1].

## Sources
[S1] Second Order Pre-Integrated Volume Rendering, https://people.freedesktop.org/~marcheu/pacificvis08.pdf, fetched 2026-10-29
[S2] Volume - Blender Developer Documentation, https://developer.blender.org/docs/features/objects/volume/, fetched 2026-10-27
