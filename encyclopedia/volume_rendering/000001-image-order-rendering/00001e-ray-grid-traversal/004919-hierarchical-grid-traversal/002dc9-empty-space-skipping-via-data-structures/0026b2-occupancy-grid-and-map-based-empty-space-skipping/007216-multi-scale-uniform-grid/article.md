# Multi-Scale Uniform Grid

Also called: Hierarchical Uniform Grids, Multi-Scale Uniform Grid for Empty Space Skipping, Multi-scale Voxel Grids

## Overview
A spatial acceleration structure using two or more uniform grids at different scales to divide the scene into blocks and voxels, enabling fast real-time recalculation and empty space skipping along rays [S1, unofficial]. It sets itself apart from single-scale occupancy grids by allowing efficient skipping of large empty distances without the pointer overhead of octrees or the recalculation cost of run-length encoding when classification changes [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   Input: A volumetric dataset represented as uniform grids at multiple scales, and a set of rays defined by origin, direction, and far plane [S1, unofficial].
*   Output: A rendered image with empty space skipped along each ray [S1, unofficial].

**Data Structures:**
The structure consists of multiple levels of uniform grids [S1, unofficial].
*   **Level 0 (Coarse):** A uniform grid dividing the scene into large blocks [S1, unofficial].
*   **Level 1 (Fine):** A uniform grid dividing each block into smaller voxels [S1, unofficial].
*   **Layout:** Each grid cell stores occupancy or activity status [G]. For the hierarchical variant, each first-level element (block) contains a voxel grid, a discretized vector grid, and the minimum value of the voxel grid to identify empty spaces [S2].

**Steps:**
1.  **Construction:** Divide the scene into blocks using uniform grids at multiple scales [S1, unofficial]. For the hierarchical variant, compute the grid only once for the entire volume [S2].
2.  **Ray Traversal:** Cast rays through the volume and evaluate grid indices at the current ray position [S1, unofficial].
3.  **Skipping:** Use the multi-scale grid structure to skip certain fixed distances along the rays where empty space is detected [S1, unofficial]. In the hierarchical variant, use the stored minimum value to avoid processing empty spaces within a block [S2].
4.  **Rendering:** Perform volume rendering (e.g., front-to-back or back-to-front accumulation) on the active regions identified by the grid [S2].

**Formulas:**
*   Block Index: $b = \lfloor p / S_b \rfloor$, where $p$ is the ray position and $S_b$ is the block size [G].
*   Voxel Index: $v = \lfloor (p - b \cdot S_b) / S_v \rfloor$, where $S_v$ is the voxel size [G].

**Parameters:**
*   Number of scales: Typically 2 or more [S1, unofficial].
*   Block size and voxel size: Not given in the sources. [G] determines the trade-off between skipping granularity and memory overhead.

**Edge Cases and Pitfalls:**
*   **Dynamic Scenes:** The structure allows for very fast real-time recalculation of voxels, making it suitable for dynamic scenes [S1, unofficial].
*   **Classification Changes:** Unlike run-length encoding, this method does not need to be recalculated each time the voxel classification changes [S2].
*   **Precision:** Integer division is used for coordinate mapping, which is efficient but requires careful handling of boundary conditions [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_multi_scale_grid(rays, coarse_data, fine_data, block_size, voxel_size, step_size):
    for ray in rays:
        o, d = ray.origin, ray.direction
        t = 0.0
        color = [0.0, 0.0, 0.0, 0.0]
        while t < ray.far_plane:
            p = o + t * d
            c_idx = tuple(int(x) for x in p / block_size)
            if c_idx not in coarse_data:
                t += block_size / max(abs(d[0]), abs(d[1]), abs(d[2]), 1e-8)
                continue
            f_idx = tuple(int((p[i] - c_idx[i] * block_size) / voxel_size) for i in range(3))
            if f_idx not in fine_data.get(c_idx, {}):
                t += voxel_size / max(abs(d[0]), abs(d[1]), abs(d[2]), 1e-8)
                continue
            sample = fine_data[c_idx][f_idx]
            alpha = sample[3]
            color = [color[i] + sample[i] * alpha * (1.0 - color[3]) for i in range(3)]
            color[3] += alpha * (1.0 - color[3])
            t += step_size
        ray.pixel = color
```

## Subtopics

### Hierarchical Two-Level Grid for Skipping Transparent Voxels
A traversal optimization technique using a hierarchical two-level grid to skip transparent voxels efficiently, avoiding the need to recalculate run-length encoding when classification changes [S2]. It is chosen when interactive classification is required and the volume is static or changes classification infrequently [S2]. Each first-level element consists of a voxel grid, a discretized vector grid, and the minimum value of the voxel grid to avoid empty spaces [S2]. Compared to run-length encoding, this method does not need to be recalculated each time the voxel classification changes [S2].

## Operating characteristics
*   **Time Complexity:** Constant lookup times for grid indices, enabling fast skipping [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of blocks and voxels across all scales [G].
*   **Performance:** Enables fast real-time recalculation, suitable for dynamic scenes [S1, unofficial].
*   **Strengths:** Fast skipping, no recalculation needed for classification changes, simple structure [S1, unofficial][S2].
*   **Limitations:** Fixed scales may not adapt to varying density as well as octrees [G].
*   **When to use:** Real-time rendering, dynamic scenes, interactive classification [S1, unofficial][S2].
*   **When not to use:** Not given in the sources.

## Background
The concept was discussed in the context of real-time voxel raytracing development, with implementations using two uniform grids at different scales for empty space skipping and fast recalculation [S1, unofficial]. The hierarchical two-level grid for skipping transparent voxels was presented in "Accelerating volume rendering with quantized voxels" [S2].

## Sources
[S1] Forum archive / Ken Silverman / Real-time voxel raytracing, in development.., https://www.jonof.id.au/forum/topic-1433.html, fetched 2026-10-26 (unofficial)
[S2] Accelerating volume rendering with quantized voxels, https://doi.org/10.1145/353888.353900, fetched 2026-10-29
