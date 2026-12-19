# Shader Occupancy Optimization for DDA

Also called: DDA Shader Register Optimization, Optimizing 2-Level DDA Shader, Shader Occupancy Optimization

## Overview
This method increases GPU shader occupancy for Digital Differential Analyzer (DDA) ray traversal by minimizing register pressure and reducing the number of live variables carried across nested traversal loops [S1, unofficial]. It addresses performance degradation caused by low occupancy (35.43%) and high register allocation (92 registers) in unoptimized 2-level DDA shaders, which leads to memory stalls despite high ALU usage [S1, unofficial]. Unlike [Parallel 3D-DDA](6247-parallel-3d-dda.md), which focuses on parallelizing traversal across threads, this method reduces register pressure to allow more thread groups to reside concurrently on execution units [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Unoptimized DDA shader code containing separate `min_cell` and `max_cell` trackers, redundant `tdelta` calculations, and nested loop structures [S1, unofficial].
*   **Output:** Optimized DDA shader code with reduced register allocation and higher occupancy [S1, unofficial].

**Data Structures:**
*   `local_cell`: A single `int3` variable representing the current voxel coordinates [S1, unofficial].
*   `VX_BRICK_EXT`: A constant defining the brick dimensions (typically 32 or 64) [S1, unofficial].
*   `voxel_mask`: An array of `uint` values used for sparse voxel access [S1, unofficial].

**Steps:**
1.  **Consolidate Cell State:** Replace the separate `min_cell` and `max_cell` variables with a single `local_cell` variable [S1, unofficial].
2.  **Bounds Checking:** Implement bounds checking using a unified condition that checks if any component of `local_cell` exceeds the brick extent [S1, unofficial].
    $$ \text{if } (\text{any}((\text{uint3})\text{local\_cell} \ge (\text{uint})\text{VX\_BRICK\_EXT})) $$
    Casting to `uint` adapts the bounds check logic to handle negative coordinates correctly [S1, unofficial].
3.  **Deduplicate Delta Calculations:** Identify and remove redundant calculations of `tdelta` (distance to next boundary) that are computed multiple times or unnecessarily within the loop structure [S1, unofficial].
4.  **Minimize State Carryover:** Ensure that variables not strictly required for the next iteration are not carried over the loop boundaries in registers [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cast_uint(x):
    """Mimics 32-bit unsigned wrap for HLSL compatibility."""
    return x & 0xFFFFFFFF

def check_bounds(local_cell, brick_ext):
    """Returns True if local_cell is within valid bounds [0, brick_ext)."""
    # HLSL casts to uint to handle negative coordinates correctly [S1, unofficial]
    cell_u = [cast_uint(c) for c in local_cell]
    return not any(c >= brick_ext for c in cell_u)

def traverse_voxel(local_cell, voxel_mask, brick_min, brick_ext):
    if not check_bounds(local_cell, brick_ext):
        return 0.0
    # Flattened 3D index calculation matching the evidence
    voxel_idx = local_cell[0] + local_cell[1] * brick_ext + local_cell[2] * brick_ext * brick_ext
    word = voxel_mask[voxel_idx >> 5]
    bit = 1 << (voxel_idx & 31)
    if (word & bit) != 0:
        # Standard 3D array lookup replaces hardware-specific Load() call
        return voxel_data[brick_min[0] + local_cell[0],
                          brick_min[1] + local_cell[1],
                          brick_min[2] + local_cell[2]]
    return 0.0
```

**Parameters:**
*   `VX_BRICK_EXT`: Typically 32 or 64 [S1, unofficial].
*   Register limit: Target reduction from 92 to 72 registers per thread [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Negative Coordinates:** Using signed comparison for bounds checking can fail if `local_cell` contains negative values [S1, unofficial].
*   **Register Spilling:** If register allocation remains high, the compiler may spill registers to local memory, causing significant performance penalties [G].
*   **Precision:** While this method focuses on occupancy, precision management (FP32 vs FP16) should be considered separately to balance speed and stability [G].

## Subtopics

### [CUDA Execution Configuration Optimization](15104-cuda-execution-configuration-optimization.md)
Selects thread block dimensions, grid dimensions, and shared memory allocation to maximize GPU occupancy and rendering performance for ray-casting volume rendering. It addresses performance variation (up to 265%) based on these parameters and specifically accounts for high branch divergence and load imbalance inherent in ray-grid traversal. Choose this when occupancy tuning is bottlenecked by warp-level divergence rather than register pressure.

## Operating characteristics
**Time and Memory Complexity:**
*   **Time Complexity:** The algorithmic complexity of the traversal remains $O(N)$ where $N$ is the number of voxels traversed [G].
*   **Memory Complexity:** Register usage per thread is reduced from 92 to 72 registers [S1, unofficial].

**Measured Performance:**
*   **Hardware:** MacBook Air (M2) with 144 Hz ultrawide monitor (3840 x 1600) [S1, unofficial].
*   **Occupancy:** Increased from 35.43% to 42.37% [S1, unofficial].
*   **Register Allocation:** Decreased from 92 to 72 [S1, unofficial].
*   **Performance Gains:**
    *   **monu2-1 (128³):** FPS 143.20 -> 144.00 (+0.56%), Walltime 6.58 ms -> 5.37 ms (-18.32%) [S1, unofficial].
    *   **sponza-256-1:** FPS 59.78 -> 72.83 (+21.83%), Walltime 28.39 ms -> 22.51 ms (-20.71%) [S1, unofficial].
    *   **sponza-256-2:** FPS 109.53 -> 143.94 (+31.42%), Walltime 13.40 ms -> 7.32 ms (-45.33%) [S1, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Significant reduction in walltime for complex scenes (up to 45% improvement) [S1, unofficial].
*   **Limitations:** The optimization is specific to the 2-level DDA shader structure [S1, unofficial]. It does not address branch divergence or memory access patterns directly, which are handled by other methods in the family [G]. Performance gains may vary depending on the specific GPU architecture and compiler optimizations [G].

## Background
This method originates from the development of a voxel raytracer, specifically focusing on optimizing the 2-level DDA shader [S1, unofficial]. The author observed low occupancy (35.43%) and high register allocation (92) in the unoptimized shader, which negatively impacted performance despite high ALU usage [S1, unofficial]. The optimization was implemented through a series of commits that consolidated cell state and deduplicated calculations, resulting in significant performance improvements on various test scenes [S1, unofficial]. The method builds on the shared principles of register and state minimization within the DDA traversal family.

## Sources
[S1] Voxel Raytracer Devlog // My thought repository, https://nelari.us/post/voxel-ray-tracing/, fetched 2026-10-24 (unofficial)
