# Hierarchical Ray Marching

Also called: HRM Framework, March

## Overview
Hierarchical Ray Marching (HRM) is a ray traversal technique that dynamically switches between octree levels and voxel levels to optimize rendering of sparse voxel octrees [S1, unofficial]. It starts at the finest level (voxels) or a coarse octree level, adjusting the traversal granularity based on hit/miss status to skip empty regions [S1, unofficial]. Unlike static traversal methods, HRM adapts its step size and data structure access pattern on the fly, balancing the overhead of octree node visits against the cost of individual voxel lookups [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin ($rayPos$), ray direction ($rayDir$), scene data including $octantSize$ (size of octants at level 0), $octreeHighestLevel$ (maximum octree level index), and the voxel texture [S1, unofficial].
*   **Output:** Intersection result containing position, normal, iterations, status, voxel data, and UV coordinates [S1, unofficial].

**Data Structures:**
*   **Voxel Texture:** A 3D texture where each 32-bit unsigned integer stores occupancy data for 4 voxels [S1, unofficial]. The packing layout for a 32-bit word is:
    *   Bits 0-7: Voxel at $(x \& 1 == 0, y, z \& 1 == 0)$
    *   Bits 8-15: Voxel at $(x \& 1 == 1, y, z \& 1 == 0)$
    *   Bits 16-23: Voxel at $(x \& 1 == 0, y, z \& 1 == 1)$
    *   Bits 24-31: Voxel at $(x \& 1 == 1, y, z \& 1 == 1)$
    *   Coordinates are packed such that $x$ and $z$ are shifted right by 1 to index the texture, while $y$ remains unchanged [S1, unofficial].
*   **Scene Data:** Contains $octantSize$ (u32), $octreeHighestLevel$ (u32), and other rendering parameters [S1, unofficial].

**Algorithm Steps:**
1.  Initialize $level = -1$ (representing the voxel level) [S1, unofficial].
2.  Loop for a maximum number of iterations (e.g., 1024 or a defined limit) [S1, unofficial].
3.  If $level == -1$:
    *   Call `MarchThroughVoxels` with 4 iterations [S1, unofficial].
    *   This function advances the ray through the voxel grid, checking occupancy using the packed texture format [S1, unofficial].
4.  If $level \ge 0$:
    *   Calculate $unitSize = sceneData.octantSize \ll level$ [S1, unofficial].
    *   Determine $maxIterations$ for this level: if $level$ is the highest octree level, use 1024; otherwise, use 4 [S1, unofficial].
    *   Normalize ray position: $rayPos_{norm} = rayPos / unitSize$ [S1, unofficial].
    *   Call `MarchThroughOctree` with $rayPos_{norm}$, $rayDir$, $level$, and $maxIterations$ [S1, unofficial].
5.  Update state:
    *   Scale $rayHit.position$ by $unitSize$ [S1, unofficial].
    *   Add $rayHit.iterations$ to total iterations [S1, unofficial].
    *   Update $rayPos$ to $rayHit.position$ [S1, unofficial].
6.  Adjust level based on $rayHit.status$:
    *   If $status == 0$ (miss) and $level < octreeHighestLevel$: increment $level$ (move to coarser octree) [S1, unofficial].
    *   If $status == 1$ (hit octree) and $level > -1$: decrement $level$ (move to finer octree) [S1, unofficial].
    *   If $status == 2$ (hit voxel): copy position, normal, iterations, status, voxelData, and UV to result and return [S1, unofficial].
    *   If $status == 3$ (out of bounds): copy position, status, and iterations to result and return [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def HierarchicalRayMarching(rayPos, rayDir, sceneData, voxels):
    level = -1
    total_iterations = 0
    MAX_ITERATIONS = 1024
    
    for _ in range(MAX_ITERATIONS):
        if level == -1:
            # March through voxels
            hit = MarchThroughVoxels(rayPos, rayDir, voxels, iterations=4)
        else:
            unit_size = sceneData.octantSize << level
            # Determine max iterations for this octree level
            if level == sceneData.octreeHighestLevel:
                max_iter = 1024
            else:
                max_iter = 4
            
            # Normalize ray position for octree traversal
            ray_pos_norm = rayPos / unit_size
            hit = MarchThroughOctree(ray_pos_norm, rayDir, level, max_iter)
            
            # Scale hit position back to world space
            hit.position = hit.position * unit_size
        
        total_iterations += hit.iterations
        rayPos = hit.position
        
        if hit.status == 2: # Hit voxel
            return {
                "position": hit.position,
                "normal": hit.normal,
                "iterations": total_iterations,
                "status": 2,
                "voxelData": hit.voxelData,
                "uv": hit.uv
            }
        elif hit.status == 3: # Out of bounds
            return {
                "position": hit.position,
                "status": 3,
                "iterations": total_iterations
            }
        elif hit.status == 0: # Miss
            if level < sceneData.octreeHighestLevel:
                level += 1 # Go coarser
            else:
                # If at highest level and miss, ray is done
                return {
                    "position": hit.position,
                    "status": 0,
                    "iterations": total_iterations
                }
        elif hit.status == 1: # Hit octree
            if level > -1:
                level -= 1 # Go finer
            else:
                # If at voxel level and hit octree (should not happen if logic is correct),
                # or if we need to refine, but level is already -1.
                # Based on logic, if level is -1, we march voxels.
                # If we hit an octree node at level > -1, we go finer.
                pass
                
    return {
        "position": rayPos,
        "status": 0,
        "iterations": total_iterations
    }

def MarchThroughVoxels(rayPos, rayDir, voxels, iterations):
    # Not given in the sources.
    pass

def MarchThroughOctree(rayPosNorm, rayDir, level, max_iter):
    # Not given in the sources.
    pass

def GetVoxel(voxelPos, voxels):
    # Extract 8-bit voxel value from packed 32-bit texture
    shift_count = (voxelPos.x & 0x1) | ((voxelPos.z & 0x1) << 1)
    mask = 255 << (shift_count << 3)
    packed_voxel = voxels[voxelPos.x >> 1, voxelPos.y, voxelPos.z >> 1]
    packed_voxel &= mask
    return packed_voxel >> (shift_count << 3)
```

**Parameters:**
*   $octantSize$: Size of octants at level 0 [S1, unofficial].
*   $octreeHighestLevel$: Maximum octree level index [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Ray position normalization and scaling must be handled carefully to avoid precision loss, especially when switching between levels [S1, unofficial].
*   **Boundaries:** Out-of-bounds checks are critical at each level to prevent invalid memory access [S1, unofficial].
*   **Degenerate Input:** Empty scenes or rays that miss the entire volume should terminate quickly [S1, unofficial].

## Subtopics

### [Hierarchical Ray Marching with VDB](22353-hierarchical-ray-marching-with-vdb.md)
Uses the VDB tree structure as a multilevel bounding volume acceleration structure for ray marching. It allows rays to leap over large empty or constant regions by recursively intersecting with nodes at any tree level, overcoming the limitations of narrow-band structures (limited to narrow band width) and tiled grids (limited to single tile sizes). It builds on [Hierarchical Ray Marching](5238-hierarchical-ray-marching.md) by leveraging the specific hierarchical topology of VDB.

## Operating characteristics
*   **Measured Performance:** The HRM framework with an AABB module and Gaussian filter for occupancy grids achieved a 70.4% reduction in computational load during coarse traversal and a 26.0% reduction by introducing Z-order [S2].
*   **Strengths:** Adaptive traversal allows efficient handling of sparse data; dynamic level switching optimizes between node overhead and voxel lookup cost [S1, unofficial].
*   **Limitations:** Complexity of implementation; potential for increased branching if level switching is frequent [S1, unofficial].
*   **When to Use:** Sparse voxel octrees with significant empty space; hardware with efficient texture sampling and atomic operations [S1, unofficial].

## Background
Hierarchical Ray Marching was introduced in the context of WebGPU voxel ray marching, as seen in the `webgpu-voxel-raymarching` repository [S1, unofficial]. It is also discussed in research on energy-efficient edge coprocessors for neural rendering, where it is optimized with hardware-oriented techniques like Z-order traversal and AABB modules [S2].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] An Energy-Efficient Edge Coprocessor for Neural Rendering With Explicit Data Reuse Strategies, https://doi.org/10.1109/tvlsi.2025.3641653, fetched 2026-10-26
