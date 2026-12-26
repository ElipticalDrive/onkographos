# iso_corners_list_f1v4

Also called: 64}

## Overview
`iso_corners_list_f1v4` is a GPU kernel that computes the values of one function at the eight corners of the grid cells enclosing a list of input points, providing data for trilinear interpolation or surface extraction [S1, unofficial]. It differs from sibling methods by processing 256 consecutive lattice points per thread group across 2–4 neighboring bricks, sharing the shell setup overhead among all points in the group rather than per-brick, which improves thread occupancy and reduces redundant memory accesses [S1, unofficial].

## How it works
**Inputs:**
- A list of input points [S1, unofficial].
- Grid data structures: brick hierarchy, shell definitions, and function coefficients (e.g., the $C$ matrix for Gaussian-type orbitals) [S1, unofficial].
**Outputs:**
- For each input point, the values of the function at the 8 corners of the enclosing voxel [S1, unofficial].
- For the `iso_dcorners` variant, the values in the $\phi^T D \phi$ form [S1, unofficial].
**Data Structures:**
- **Brick Hash:** Built on-device, mapping brick IDs to memory slots [S1, unofficial]. The octree's brick level keeps slots of rejected siblings (mask 0, no corner slots) so that consecutive bricks are neighbors in memory [S1, unofficial].
- **Shells:** Precomputed lists of lattice points or coefficients, stored in group-shared memory for the thread group [S1, unofficial].
- **Function Coefficients ($C$):** Stored in global memory, accessed via tiled GEMM if enabled [S1, unofficial].
**Steps:**
1. **Thread Group Initialization:** Each thread group processes 256 consecutive points from the input list [S1, unofficial].
2. **Brick Identification:** Determine the bricks enclosing the 256 points, which may span 2–4 neighboring bricks [S1, unofficial].
3. **Shell Setup:** Compute the shells required for the bounding box of the group's points. This setup is shared among all 256 threads, reducing overhead compared to per-brick setup (which handles 70–125 points) [S1, unofficial].
4. **Point Processing:** For each point in the group, identify which shells are within reach and skip shells outside the point's bounding box [S1, unofficial]. Load the necessary shell data from group-shared memory. Compute the function values at the 8 corners. For `iso_corners_list_f1v4`, this involves one function; variants handle 8, 16, 32, or 64 functions [S1, unofficial]. If using tiled GEMM (`iso_gcorners`), perform matrix multiplication of atomic orbital values and coefficients [S1, unofficial].
5. **Output:** Store the computed corner values. Points that skip shells due to being out of reach simply do not access those shell data blocks [S1, unofficial].
**Parameters:**
- `GTO_ISO_GEMM`: Boolean flag enabling tiled GEMM for corner computation. Default value is 1 [S1, unofficial].
- `GTO_ISO_CORNERS_LIST`: Switch to enable/disable the list-based processing mode. Default is 1 (enabled) [S1, unofficial].
**Edge Cases and Pitfalls:**
- **Boundaries:** Points near the edge of the grid or brick boundaries must correctly identify neighboring bricks. The octree structure ensures that rejected siblings are kept to maintain neighbor connectivity [S1, unofficial].
- **Out-of-Reach Points:** If a point is far from any brick, it may skip all shells. The kernel handles this by skipping shells that fall outside the point's bounding box [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def iso_corners_list_f1v4_kernel(points, shells, coeffs):
    group_size = 256
    shared_shells = [None] * 1024  # Group-shared memory allocation [G]
    
    # 1. Identify bricks for the 256 points (spans 2-4 neighbors)
    # Brick hash is built on-device; rejected siblings (mask 0) are kept for neighbor continuity [S1, unofficial]
    
    # 2. Shared shell setup for the group bounding box
    group_bbox = compute_bbox(points[:group_size])
    group_shells = [s for s in shells if intersects_bbox(s, group_bbox)]
    
    # 3. Load shells into shared memory
    for i, shell_idx in enumerate(group_shells):
        shared_shells[i] = shells[shell_idx]
        
    # 4. Process each point in the group
    for i in range(group_size):
        point = points[i]
        corner_values = [0.0] * 8
        
        # Determine which shells are within reach; skip shells out of reach
        reachable_shells = [s for s in group_shells if point_in_shell_box(point, s)]
        
        for shell in reachable_shells:
            shell_entry = shared_shells[group_shells.index(shell)]
            # Compute contribution to corner values
            # For f1v4, this is one function; variants handle 8/16/32/64
            contribution = evaluate_shell_corners(shell_entry, point)
            for c in range(8):
                corner_values[c] += contribution[c]
                
        # Store result
        results[i] = corner_values

def compute_bbox(pts):
    return (min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts),
            max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))

def intersects_bbox(shell, bbox):
    return not (shell.max_x < bbox[0] or shell.min_x > bbox[3] or
                shell.max_y < bbox[1] or shell.min_y > bbox[4] or
                shell.max_z < bbox[2] or shell.min_z > bbox[5])

def point_in_shell_box(point, shell):
    return shell.min_x <= point.x <= shell.max_x and \
           shell.min_y <= point.y <= shell.max_y and \
           shell.min_z <= point.z <= shell.max_z

def evaluate_shell_corners(shell, point):
    # Computes function values at the 8 corners of the voxel enclosing the point [G]
    return [0.0] * 8
```

## Subtopics

### [Cube Index Calculation](3717-cube-index-calculation.md)
Computes an 8-bit integer index representing the configuration of a voxel's eight corners relative to an isolevel, determining which edges are intersected by the surface. It calculates the marching cubes case index for each voxel based on corner values relative to an iso-level. Unlike sibling methods that handle sparse point clouds or pre-gathered data, this method operates directly on the scalar values at the voxel corners to produce the topology case.

### iso_gcorners and iso_geval kernels (Tiled GEMM implementation)
Implementation of `iso_gcorners` and `iso_geval` kernels as tiled GEMM operations [S1, unofficial]. Tiled GEMM kernel for computing corners for sets of 16, 32, or 64 functions [S1, unofficial]. Process 128 rows per group for corner points of the list [S1, unofficial]. Alternatively, process 32 vertices x value and gradient channels per group [S1, unofficial]. `GTO_ISO_GEMM`: Boolean flag enabling tiled GEMM; default value is 1 [S1, unofficial]. Used for canonical sets of more than 64 functions (wide GEMM w128/w192/y256) or specific sizes 16/32/64 [S1, unofficial].

### Vertex evaluation kernel
Kernel for computing value and gradient at 64 vertices per group of 256 threads, used for sets with densities [S1, unofficial]. Kernel step: One warp per channel (value, d/dx, d/dy, d/dz) accumulating F function columns in registers [S1, unofficial]. Kernel step: Shells are listed and rows of C are staged as for corners [S1, unofficial]. Kernel step: One thread per vertex applies its field's terms from the channels staged 16 vertices at a time [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** On lavapipe, mol at h=0.2, corner kernel times reduced from 38ms to 34ms (HOMO), 168ms to 144ms (diff density), 197ms to 121ms (trans density), 315ms to 246ms (16 MOs) [S1, unofficial].
- **Scaling:** Not given in the sources.
- **Strengths:** High occupancy due to shared shell setup across 256 points; reduces redundant memory accesses compared to per-brick processing [S1, unofficial].
- **Limitations:** Requires the octree's brick level to keep slots of rejected siblings (mask 0) to ensure consecutive bricks are neighbors; increases memory usage slightly [S1, unofficial].
- **When to use:** When processing large lists of points for isosurface extraction or interpolation [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
Originated in the `md_gto_iso_gpu` optimization for GPU isosurface extraction, specifically for molecular orbitals and densities [S1, unofficial]. Co-authored with Claude Opus 5.5 [S1, unofficial]. Used in computational chemistry for visualizing electron densities and molecular orbitals [S1, unofficial].

## Sources
[S1] md_gto_iso_gpu: optimized GPU isosurface extraction (non-blocking jobs, flood, one measured path), https://github.com/scanberg/mdlib/pull/15, fetched 2026-10-28 (unofficial)
