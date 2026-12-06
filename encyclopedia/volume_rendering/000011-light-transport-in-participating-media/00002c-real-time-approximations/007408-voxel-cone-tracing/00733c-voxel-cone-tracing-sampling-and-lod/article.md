# Voxel Cone Tracing Sampling and LOD

Also called: VCT LOD Sampling, Voxel Cone Tracing Sampling

## Overview
This method defines the sampling strategy and Level of Detail (LOD) selection for the cone tracing phase of Voxel Cone Tracing [S1, unofficial]. It solves the problem of efficiently accumulating indirect illumination from a sparse voxel octree by adapting the voxel resolution to the cone's geometry [S1, unofficial]. The approach scales the mipmap level based on the cone's base diameter, using trilinear interpolation to smooth transitions between integer LOD levels [S1, unofficial].

## How it works
**Inputs:**
*   Cone origin (tip) position and direction [G].
*   Cone half-angle [G].
*   Maximum stepping distance [S1, unofficial].
*   Occlusion threshold for early termination [S1, unofficial].
*   Voxel mipmap hierarchy [G].

**Outputs:**
*   Accumulated indirect color $c$ [S1, unofficial].
*   Accumulated occlusion $a$ [S1, unofficial].

**Data Structures:**
*   **Voxel Mipmaps:** A hierarchy of voxel grids where each level $L$ represents a coarser sampling of the scene. Level 0 is the finest resolution. Higher levels contain averaged data from lower levels [G].
*   **Voxel Value:** A vector $(R, G, B, \alpha)$ or similar. Solid occlusive objects contribute non-zero color values ($R,G,B \ge 0$), while empty space contributes zero color ($R,G,B = 0,0,0$) [S1, unofficial].

**Parameters:**
*   **Max Stepping Distance:** The maximum distance the cone trace will proceed [S1, unofficial].
*   **Occlusion Threshold:** The accumulated occlusion value $a$ at which tracing stops [S1, unofficial].

**Algorithm:**
1. Initialize accumulated color $c = (0, 0, 0)$ and accumulated occlusion $a = 0$ [G].
2. Determine the current step position along the cone direction [G].
3. Calculate the cone's base diameter $d$ at the current step distance. The sources state that flexible LOD scales with the cone's base diameter, using lower mipmap levels (fewer, bigger, averaged voxels) as the diameter increases [S1, unofficial].
4. Compute the LOD index $L$ based on $d$. If $L$ is not an integer, use GPU trilinear filtering to interpolate between the two relevant mipmap levels based on the fractional part of $L$ [S1, unofficial]. Sample the voxel at the current step position using the computed LOD $L$. Let the sampled color be $c_2$ and the sampled occlusion be $a_2$ [S1, unofficial].
5. Update the accumulated values using front-to-back volumetric compositing:
   $$c += (1 - a) * a_2 * c_2$$
   $$a += (1 - a) * a_2$$
   Here, $c$ is the accumulated color, $a$ is the accumulated occlusion, $a_2$ is the current step's occlusion, and $c_2$ is the current step's color [S1, unofficial].
6. Check termination criteria: If the maximum stepping distance is reached, stop. If the accumulated occlusion $a$ reaches a significant threshold (indicating the cone is blocked by solid objects), stop [S1, unofficial].
7. If not terminated, advance to the next step and repeat from step 2 [G].

**Pitfalls:**
*   **Voxel Color Averaging:** Solid occlusive objects contribute non-zero colors, while empty space dilutes with zero color. The product $a_2 * c_2$ correctly handles this averaging, ensuring that empty space does not incorrectly contribute to the indirect light [S1, unofficial].
*   **Precision:** Trilinear filtering requires careful handling of fractional LOD values to avoid artifacts at mipmap boundaries [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def voxel_cone_tracing_sampling_and_loD(cone_origin, cone_direction, cone_half_angle, voxel_grid, max_stepping_distance, occlusion_threshold, step_size):
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_occlusion = 0.0
    current_pos = list(cone_origin)
    current_dist = 0.0
    max_level = len(voxel_grid.levels) - 1

    while current_dist < max_stepping_distance and accumulated_occlusion < occlusion_threshold:
        # Cone diameter scales linearly with distance from the tip
        current_diameter = 2.0 * current_dist * math.tan(cone_half_angle)
        
        # Flexible LOD scales with diameter; lower levels = bigger averaged voxels
        lod = max(0.0, min(float(max_level), math.log2(current_diameter)))
        
        c2, a2 = sample_voxel_trilinear(voxel_grid, current_pos, lod, max_level)

        for i in range(3):
            accumulated_color[i] += (1.0 - accumulated_occlusion) * a2 * c2[i]
        accumulated_occlusion += (1.0 - accumulated_occlusion) * a2

        current_dist += step_size
        for i in range(3):
            current_pos[i] += cone_direction[i] * step_size

    return accumulated_color

def sample_voxel_trilinear(voxel_grid, position, lod, max_level):
    lod_floor = int(math.floor(lod))
    lod_ceil = lod_floor + 1
    frac = lod - lod_floor

    c_floor, a_floor = read_voxel(voxel_grid, lod_floor, position)
    c_ceil, a_ceil = read_voxel(voxel_grid, lod_ceil, position)

    c = [c_floor[i] + frac * (c_ceil[i] - c_floor[i]) for i in range(3)]
    a = a_floor + frac * (a_ceil - a_floor)
    return c, a

def read_voxel(grid, level, pos):
    scale = 2 ** level
    x, y, z = [max(0, min(grid.levels[level].dims - 1, int(p * scale))) for p in pos]
    c = grid.levels[level].color[x][y][z]
    a = grid.levels[level].alpha[x][y][z]
    return c, a
```

## Operating characteristics
*   **Time Complexity:** Depends on the number of steps and the cost of voxel sampling. The adaptive LOD reduces the number of samples needed for large cones, improving efficiency [S1, unofficial]. Not given in the sources.
*   **Memory Complexity:** Requires storing multiple mipmap levels of the voxel data. The sources do not specify the exact memory overhead. Not given in the sources.
*   **Strengths:** Efficient approximation of indirect light from large amounts of geometry by combining smaller voxels into larger, averaged ones through mipmapping [S1, unofficial]. Trilinear filtering provides smooth transitions between LOD levels [S1, unofficial].
*   **Limitations:** The sources do not provide measured performance metrics. Not given in the sources.

## Background
This method is part of the Voxel Cone Tracing technique for real-time global illumination. It leverages the flexibility of GPU-based trilinear filtering and mipmap LOD selection to optimize the cone tracing process. The approach is described in the context of evaluating Voxel Cone Tracing for real-time applications [S1, unofficial].

## Sources
[S1] PDF Voxel Cone Tracing Evaluation for Real-Time Applications, https://kth.diva-portal.org/smash/get/diva2:1886204/FULLTEXT01.pdf, fetched 2026-10-27 (unofficial)
