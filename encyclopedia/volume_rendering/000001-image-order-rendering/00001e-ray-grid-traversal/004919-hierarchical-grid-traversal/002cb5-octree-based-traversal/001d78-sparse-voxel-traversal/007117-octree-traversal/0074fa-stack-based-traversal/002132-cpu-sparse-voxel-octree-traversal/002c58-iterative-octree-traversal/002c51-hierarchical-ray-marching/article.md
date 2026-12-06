# Hierarchical Ray Marching

Also called: HRM Framework, March

## Overview
Hierarchical Ray Marching (HRM) is a ray traversal technique that dynamically switches between voxel-level stepping and octree-level skipping to optimize volume rendering performance [S1, unofficial]. It solves the problem of inefficient traversal in sparse volumes by treating the octree hierarchy as a multi-resolution stepping mechanism, allowing rays to leap over large empty regions [S1, unofficial]. Unlike fixed-step methods, HRM adjusts its granularity based on occupancy, coarsening when empty and refining when occupied [S1, unofficial]. It differs from [ESVO](3089-esvo-efficient-sparse-voxel-octrees.md) by using a dynamic level-switching loop rather than a fixed traversal order, and from [Octree Traversal with Fixed-Size Leaf Volumes](3900-octree-traversal-with-fixed-size-leaf-volumes.md) by explicitly managing the transition between octree nodes and leaf voxels within a single iterative framework [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $P_0$, ray direction $D$, scene data including `octantSize` (size of level-0 octants), `octreeHighestLevel` (maximum octree depth), and an occupancy grid/octree structure [S1, unofficial].
*   **Output:** Intersection result containing position, normal, iteration count, voxel data, and UV coordinates if a hit occurs [S1, unofficial].

**Data Structures:**
*   **SceneData:** Contains `octantSize` (u32), `octreeHighestLevel` (u32), and other rendering parameters [S1, unofficial].
*   **Occupancy Grid:** A bitmap or texture storing voxel occupancy, used for occupancy grid bitmap checks [S2].
*   **RayHit Status:** 0 indicates a miss (empty space), 1 indicates a hit on an octree node, 2 indicates a hit on a voxel, and 3 indicates out of bounds [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Set current level $L = -1$ (representing voxels) [S1, unofficial]. Initialize total iteration counter $I_{\text{total}} = 0$ [S1, unofficial]. Set current ray position $P = P_0$ [S1, unofficial].
2.  **Iteration Loop:** Repeat for a maximum number of iterations [S1, unofficial].
    a.  **Determine Step Size & Traverse:** If $L = -1$ (Voxel Level), perform 4 steps of voxel marching using `MarchThroughVoxels` [S1, unofficial]. If $L \ge 0$ (Octree Level), calculate unit size $U = \text{octantSize} \ll L$ [S1, unofficial]. Calculate max iterations for this level: if $L$ is the highest level, use 1024; otherwise, use 4 [S1, unofficial]. Perform `MarchThroughOctree` with ray position $P/U$, direction $D$, level $L$, and calculated max iterations [S1, unofficial].
    b.  **Update State:** Scale the returned hit position by $U$ [S1, unofficial]. Add returned iterations to $I_{\text{total}}$ [S1, unofficial]. Update $P$ to the new hit position [S1, unofficial].
    c.  **Level Adjustment:** If status is 0 (Miss) and $L < \text{octreeHighestLevel}$, increment $L$ (move to coarser level) to skip empty space [S1, unofficial]. If status is 1 (Hit Octree) and $L > -1$, decrement $L$ (move to finer level) to resolve detail [S1, unofficial].
    d.  **Termination Check:** If status is 2 (Hit Voxel), return result with position, normal, iterations, status, voxel data, and UV coordinates [S1, unofficial]. If status is 3 (Out of Bounds), return result with position, status, and iterations [S1, unofficial].

**AABB Optimization:**
The framework incorporates an Axis-Aligned Bounding Box (AABB) module that constrains occupancy grid checks to voxels within the AABB [S2]. It uses a Gaussian filter to mitigate noise in occupancy grids, compressing traversal paths [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Hit:
    position: tuple
    iterations: int
    status: int
    normal: tuple = None
    voxel_data: int = None
    uv: tuple = None

def MarchThroughVoxels(pos, dir, iterations):
    # Advance ray by 4 voxel steps. Implementation details not given in the sources.
    return Hit(position=pos, iterations=iterations, status=0)

def MarchThroughOctree(pos, dir, level, max_iters):
    # Traverse octree at given level. Implementation details not given in the sources.
    return Hit(position=pos, iterations=max_iters, status=0)

def HierarchicalRayMarching(ray_origin, ray_dir, scene_data, max_iterations):
    level = -1  # -1 represents voxel level
    total_iterations = 0
    current_pos = ray_origin
    octant_size = scene_data.octantSize
    highest_level = scene_data.octreeHighestLevel

    for _ in range(max_iterations):
        if level == -1:
            unit_size = 1.0  # [G] Voxel step size in local coordinates
            hit = MarchThroughVoxels(current_pos, ray_dir, iterations=4)
        else:
            unit_size = octant_size << level
            max_iters = 1024 if level == highest_level else 4
            normalized_pos = tuple(p / unit_size for p in current_pos)
            hit = MarchThroughOctree(normalized_pos, ray_dir, level, max_iters)

        hit.position = tuple(p * unit_size for p in hit.position)
        total_iterations += hit.iterations
        current_pos = hit.position

        if hit.status == 2:  # Hit Voxel
            return {"position": current_pos, "normal": hit.normal, "iterations": total_iterations, "status": 2, "voxel_data": hit.voxel_data, "uv": hit.uv}
        elif hit.status == 3:  # Out of Bounds
            return {"position": current_pos, "status": 3, "iterations": total_iterations}
        elif hit.status == 0:  # Miss
            if level < highest_level:
                level += 1  # Coarsen
                continue
            else:
                return {"position": current_pos, "status": 0, "iterations": total_iterations}
        elif hit.status == 1:  # Hit Octree Node
            if level > -1:
                level -= 1  # Refine
                continue
            else:
                return {"position": current_pos, "status": 1, "iterations": total_iterations}
```

## Subtopics

### Hierarchical Ray Marching with VDB
Uses the VDB tree structure as a multilevel bounding volume acceleration structure for ray marching [S3, unofficial]. It allows rays to leap over large empty or constant regions by recursively intersecting with nodes at any tree level [S3, unofficial]. Unlike narrow-band structures limited to the narrow band width or tiled grids limited to single tile sizes, VDB allows leaps across multiple levels of hierarchy [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The AABB optimization reduces computational load by 70.4% during coarse traversal [S2]. Z-order traversal introduces a 26.0% reduction in computational load [S2].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Efficiently handles sparse volumes by skipping empty space through dynamic level adjustment [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **When to Use:** Not given in the sources.
*   **When Not to Use:** Not given in the sources.

## Background
The HRM framework implementation is documented in a WebGPU voxel ray marching repository [S1, unofficial]. It incorporates optimizations such as AABB-based occupancy checks and Z-order traversal to improve cache efficiency [S2]. The concept of hierarchical ray marching using VDB structures was previously established in the VDB paper, which highlighted the ability to leap over large regions using the tree hierarchy [S3, unofficial].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] An Energy-Efficient Edge Coprocessor for Neural Rendering With Explicit Data Reuse Strategies, https://doi.org/10.1109/tvlsi.2025.3641653, fetched 2026-10-26
[S3] VDB: High-Resolution Sparse Volumes with Dynamic Topology (Academy Award Winner) [pdf], http://www.museth.org/Ken/Publications_files/Museth_TOG13.pdf, fetched 2026-10-26 (unofficial)
