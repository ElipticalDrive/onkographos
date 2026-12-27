# Adaptive Ray Traversal
## Overview
Adaptive ray traversal is a space-skipping technique for volume rendering that accelerates ray marching by distinguishing between empty space and regions near data [S1, unofficial]. It solves the problem of inefficient traversal through large empty volumes by using a low-precision algorithm for rapid empty-space skipping and switching to a high-precision algorithm when the ray approaches occupied voxels [S1, unofficial]. It differs from fixed-step ray marching by dynamically adapting traversal precision based on local data density, and from proximity clouds by not requiring pre-computed distance fields for all empty voxels [S1, unofficial].

## How it works
**Inputs:** Ray origin $\mathbf{o}$, ray direction $\mathbf{d}$, voxel grid, and a vicinity flag for empty voxels [S1, unofficial].
**Outputs:** Sampled color and opacity along the ray [G].

**Data Structures:**
*   **Voxel Grid:** 3D array storing density or opacity values.
*   **Vicinity Flag:** An empty voxel is marked with a vicinity flag if it is a neighbor of at least one data voxel [S1, unofficial].

**Algorithm Steps:**
1.  **Preprocessing:** Assign all empty voxels neighboring a data voxel a vicinity flag [S1, unofficial].
2.  **Ray Initialization:** Set current ray parameter $t = 0$ [G].
3.  **Traversal Loop:**
    a.  **Voxel Lookup:** Determine the current voxel the ray occupies using $\mathbf{p}(t) = \mathbf{o} + t\mathbf{d}$ [G].
    b.  **Low-Precision Skip:** If the voxel is empty and has no vicinity flag, advance the ray using a low-precision algorithm [S1, unofficial].
    c.  **High-Precision Switch:** If the ray enters a voxel with a vicinity flag or is occupied, switch to a high-precision algorithm [S1, unofficial].
    d.  **Integration:** Sample the volume at the current position and accumulate color and opacity [G].
    e.  **Termination:** If accumulated opacity reaches 1.0 or the ray exits the volume bounds, stop [G].

**Formulas:**
*   Ray position: $\mathbf{p}(t) = \mathbf{o} + t\mathbf{d}$
*   Standard ray step size: $\Delta t = \frac{\text{voxel\_size}}{\max(|d_x|, |d_y|, |d_z|)}$ [G]
*   Front-to-back accumulation: $C_{out} = C_{in} + (1 - \alpha_{in}) \cdot c \cdot \alpha$, $\alpha_{out} = \alpha_{in} + \alpha \cdot (1 - \alpha_{in})$ [G]

**Parameters:**
*   Not given in the sources.

**Edge Cases:**
*   Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaptive_ray_traversal(ray_origin, ray_direction, voxel_grid, voxel_size, max_distance):
    # Preprocessing: set vicinity flags for empty voxels adjacent to occupied ones [S1, unofficial]
    grid_dims = voxel_grid.shape
    vicinity_grid = [[[False] * grid_dims[2] for _ in range(grid_dims[1])] for _ in range(grid_dims[0])]
    for x in range(grid_dims[0]):
        for y in range(grid_dims[1]):
            for z in range(grid_dims[2]):
                if voxel_grid[x, y, z] == 0.0:
                    for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                        nx, ny, nz = x+dx, y+dy, z+dz
                        if 0 <= nx < grid_dims[0] and 0 <= ny < grid_dims[1] and 0 <= nz < grid_dims[2]:
                            if voxel_grid[nx, ny, nz] > 0.0:
                                vicinity_grid[x, y, z] = True
                                break

    t = 0.0
    color = (0.0, 0.0, 0.0)
    opacity = 0.0
    # Standard ray step size to cross one voxel along the ray [G]
    step = voxel_size / max(abs(ray_direction[0]), abs(ray_direction[1]), abs(ray_direction[2]))

    while opacity < 1.0 and t < max_distance:
        vx = int((ray_origin[0] + ray_direction[0] * t) / voxel_size)
        vy = int((ray_origin[1] + ray_direction[1] * t) / voxel_size)
        vz = int((ray_origin[2] + ray_direction[2] * t) / voxel_size)

        # Clamp to grid bounds to handle boundaries and negative directions [G]
        vx = max(0, min(vx, grid_dims[0] - 1))
        vy = max(0, min(vy, grid_dims[1] - 1))
        vz = max(0, min(vz, grid_dims[2] - 1))

        is_vicinity = vicinity_grid[vx, vy, vz]
        is_occupied = voxel_grid[vx, vy, vz] > 0.0

        if not is_occupied and not is_vicinity:
            # Low-precision skip: advance by full voxel crossing distance [S1, unofficial]
            current_step = step
        else:
            # High-precision switch: halve step size for accuracy near data [S1, unofficial]
            current_step = step * 0.5

        t += current_step
        # Standard front-to-back volume rendering accumulation [G]
        density = voxel_grid[vx, vy, vz]
        alpha = 1.0 - math.exp(-density * current_step)
        color = (
            color[0] + (1.0 - opacity) * density * alpha,
            color[1] + (1.0 - opacity) * density * alpha,
            color[2] + (1.0 - opacity) * density * alpha
        )
        opacity = opacity + alpha * (1.0 - opacity)

    return color
```

## Subtopics

### [Proximity Clouds](8227-proximity-clouds.md)
Proximity clouds are an acceleration technique for 3D grid traversal that replaces density values in empty space with pre-computed distance-to-nearest-occupied-voxel metrics, enabling long, safe skips along a ray. Unlike standard empty-space culling which often relies on binary occupancy or fixed block sizes, this method allows arbitrary step leaps based on the geometric distance to the object boundary, significantly reducing traversal overhead in large empty regions.

### Adaptive Direct Volume Ray Traversal
A ray traversal technique for TB-AMR (Tree-Based Adaptive Mesh Refinement) data that skips empty space and adapts the integration step size to the width of the leaf cell being sampled, avoiding the over/under-sampling artifacts of fixed-step rendering [S2]. It differs from standard adaptive ray traversal by operating on octrees rather than uniform grids and by adapting the step size to the local resolution [S2].

**Definition:** A method for rendering TB-AMR volumes that combines empty-space skipping with adaptive sampling [S2].

**Steps:**
1. Traverse the octree top-down using a software-maintained stack [S2].
2. For each node, query the maximum opacity over its value range using OSPRay's preintegrated transfer function [S2].
3. If the maximum opacity is 0, skip the node and its children [S2].
4. Compute samples for the ray interval using a user-selected reconstruction kernel (e.g., finest, octant, or GTI method) [S2].
5. Advance the ray to the next sample point, where the step size is equal to the width of the leaf cell currently being sampled [S2].
6. When interpolating within a non-boundary region, find the values of the eight corners of the dual cell by traversing all eight points at once using a bitmask to track which query points require traversal of each child node [S2].

**Comparison:** Unlike OSPRay 1.8 which uses a fixed step size leading to over-sampling or under-sampling, this method adapts the step size to the data resolution [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Not given in the sources.
*   **Limitations:** Not given in the sources.

## Background
Adaptive ray traversal was introduced as a method to accelerate direct volume rendering by distinguishing between empty space and data regions [S1, unofficial]. The concept of assigning a "vicinity flag" to empty voxels was proposed to allow for a hybrid traversal strategy [S1, unofficial]. Proximity clouds were later introduced as an extension, using pre-computed distance fields for more efficient skipping [S1, unofficial]. Adaptive Direct Volume Ray Traversal was developed for TB-AMR data to address the limitations of fixed-step rendering in OSPRay 1.8, leading to improvements in OSPRay 2.0 [S2].

## Sources
[S1] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S2] PDF CPU Ray Tracing of Tree‐Based Adaptive Mesh Refinement Data, https://publications.sci.utah.edu/publications/Wan2020a/cgf.13958.pdf, fetched 2026-10-27
