# Bounding Volume Optimization

Also called: Adaptive Voxel-Array-Größe, BV Optimisation, Bounding-Volume-Optimisation, Bounding-Volume-Optimierung, SDF Bounding Volume Culling, Volumen-Größenanpassung

## Overview
Bounding Volume Optimization minimizes raymarching computation by skipping Signed Distance Field (SDF) evaluations for primitives that do not contribute to the minimal distance field, using bounding volumes to cull expensive geometry [S2]. It also adapts the dimensions of the 3D voxel array to the actual extent of the voxel data, eliminating unused regions that cause false positives during traversal [S1, unofficial].

## How it works
**Inputs:**
1. A set of scene primitives, each with an associated SDF evaluation function $f_i(\mathbf{p})$ and a bounding volume $B_i$ [S2].
2. A voxel grid representing the scene, defined by its resolution and spatial bounds [S1, unofficial].

**Outputs:**
1. A traversal path that skips SDF evaluations for primitives outside the current ray's bounding volume [S2].
2. A resized voxel array texture with dimensions matching the tightest bounds of the occupied voxel data [S1, unofficial].

**Data Structures:**
*   **Bounding Volume:** For each primitive $i$, an Axis-Aligned Bounding Box (AABB) defined by minimum corner $\mathbf{min}_i$ and maximum corner $\mathbf{max}_i$ [S2].
*   **Voxel Grid:** A 3D texture or array whose dimensions $(W, H, D)$ are adapted to the tightest bounds of the occupied voxel data [S1, unofficial].

**Steps:**
1.  **Compute Bounding Volumes:** For each primitive in the scene, compute its AABB $B_i$ that encloses the primitive [S2].
2.  **Cull Primitives (Raymarching):** For each ray origin $\mathbf{o}$ and direction $\mathbf{d}$, check intersection with each primitive's bounding volume. Skip the evaluation of $f_i(\mathbf{p})$ if no intersection occurs [S2].
3.  **Resize Voxel Array (Voxelization):** Determine the global minimum $(x_{min}, y_{min}, z_{min})$ and maximum $(x_{max}, y_{max}, z_{max})$ coordinates of all occupied voxels in the scene [S1, unofficial]. Allocate a new 3D texture/array of size $(W, H, D)$ and copy the voxel data from the original grid, adjusting indices by subtracting $(x_{min}, y_{min}, z_{min})$ [S1, unofficial].

**Parameters:**
*   **Voxel Resolution:** Determined by the data extent. Example: A landscape with max height 321 voxels in a 512×512 base results in a 512×321×512 array instead of 512³ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Lighting Artifacts:** Using AABBs for voxel models can result in hard, physically implausible lighting because the normals of the cube faces do not approximate the smooth surface of the underlying geometry [S1, unofficial].
*   **GPU Architecture:** Modern GPUs are MIMD (Multiple Instruction, Multiple Data) rather than pure SIMD. Different Streaming Multiprocessors (SMs) can process different instruction streams simultaneously, allowing cheaper computations to finish early and distributing expensive threads across available SMs [S2].
*   **False Positives:** A fixed-size array (e.g., 512³) loads unnecessary data into graphics memory and causes false positives during traversal if the data does not fill the volume [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ray_intersects_aabb(origin, direction, min_corner, max_corner):
    """Standard slab method for ray-AABB intersection."""
    tmin = (min_corner[0] - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
    tmax = (max_corner[0] - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    if tmin > tmax: tmin, tmax = tmax, tmin
    tymin = (min_corner[1] - origin[1]) / direction[1] if direction[1] != 0 else float('-inf')
    tymax = (max_corner[1] - origin[1]) / direction[1] if direction[1] != 0 else float('inf')
    if tymin > tymax: tymin, tymax = tymax, tymin
    if tmin > tymax or tymin > tmax: return False
    tzmin = (min_corner[2] - origin[2]) / direction[2] if direction[2] != 0 else float('-inf')
    tzmax = (max_corner[2] - origin[2]) / direction[2] if direction[2] != 0 else float('inf')
    if tzmin > tzmax: tzmin, tzmax = tzmax, tzmin
    return tmin <= tzmax and tzmin <= tmax

def create_3d_texture(width, height, depth):
    """Allocates a 3D array initialized to zero."""
    return [[[0.0 for _ in range(depth)] for _ in range(height)] for _ in range(width)]

def empty_grid():
    """Returns an empty 3D array."""
    return create_3d_texture(1, 1, 1)

def evaluate_ray_culling(ray_origin, ray_direction, primitives):
    """Culls primitives using bounding volumes before SDF evaluation."""
    min_dist = float('inf')
    for prim in primitives:
        if not ray_intersects_aabb(ray_origin, ray_direction, prim.bbox_min, prim.bbox_max):
            continue
        dist = prim.sdf(ray_origin)
        if dist < min_dist:
            min_dist = dist
    return min_dist

def optimize_voxel_grid(voxel_data):
    """Resizes a voxel grid to fit the actual data extent."""
    occupied = [v for v in voxel_data if v.is_occupied]
    if not occupied:
        return empty_grid()
    min_x = min(v.x for v in occupied)
    min_y = min(v.y for v in occupied)
    min_z = min(v.z for v in occupied)
    max_x = max(v.x for v in occupied)
    max_y = max(v.y for v in occupied)
    max_z = max(v.z for v in occupied)
    width = math.ceil(max_x - min_x) + 1
    height = math.ceil(max_y - min_y) + 1
    depth = math.ceil(max_z - min_z) + 1
    new_grid = create_3d_texture(width, height, depth)
    for v in occupied:
        new_grid[v.x - min_x][v.y - min_y][v.z - min_z] = v.value
    return new_grid
```

## Subtopics

### 3D Voxel Grid Smoothing
Smooths voxel surfaces to reduce aliasing, setting it apart by prioritizing geometric regularization over spatial culling. Choose when visual quality outweighs traversal speed. [Link](833-3d-voxel-grid-smoothing.md) [G]

### Binary Voxel RLE Encoding
Compresses binary voxel data using Run-Length Encoding, setting it apart by focusing on memory bandwidth reduction rather than spatial optimization. Choose when data is binary and bandwidth is the bottleneck. [Link](1071-binary-voxel-rle-encoding.md) [G]

### Coordinate Grid Generation
Establishes the coordinate system for the voxel grid, setting it apart as a foundational step before spatial optimizations. Choose as a prerequisite step. [Link](1273-coordinate-grid-generation.md) [G]

### Occupancy Voxel Creation
Identifies which voxels contain data, setting it apart by determining spatial presence before applying culling. Choose before applying spatial optimizations. [Link](2628-occupancy-voxel-creation.md) [G]

### Grid Resolution Calculation
Determines the optimal grid resolution, setting it apart by balancing detail and performance metrics. Choose when balancing detail and performance. [Link](2908-grid-resolution-calculation.md) [G]

### Voxelization Optimization
Optimizes mesh-to-voxel conversion, setting it apart by targeting the generation bottleneck rather than traversal. Choose when voxelization is the bottleneck. [Link](3191-voxelization-optimization.md) [G]

### Bucket-based LBVH construction
Builds a Linear Bounding Volume Hierarchy using bucketing, setting it apart by providing hierarchical culling for complex scenes. Choose for complex scenes requiring hierarchical culling. [Link](5163-bucket-based-lbvh-construction.md) [G]

### Density Voxel Grid Reconstruction
Reconstructs density fields from sparse samples, setting it apart by targeting volumetric data over surface SDFs. Choose for volumetric data over surface SDFs. [Link](8216-density-voxel-grid-reconstruction.md) [G]

### Incremental Voxel Training
Updates voxel data dynamically, setting it apart by supporting frequently changing scenes. Choose for frequently changing scenes. [Link](17763-incremental-voxel-training.md) [G]

### HieRarchical Sparse Radiance Grid (HrSRG)
Hierarchical structure for radiance fields, setting it apart by enabling neural radiance field rendering. Choose for neural radiance field rendering. [Link](20637-hierarchical-sparse-radiance-grid-hrsrg.md) [G]

## Operating characteristics
*   **Time Complexity:** Reduces SDF evaluations per ray. In a scene with 20 expensive primitives at 720p, enabling BV optimization reduced average frame duration from 41 ms (24 fps) to 21 ms (48 fps) [S2].
*   **Memory Complexity:** Reduces memory footprint by resizing the voxel array to tight bounds. A 512³ array can be reduced to 512×321×512, saving graphics memory [S1, unofficial].
*   **Strengths:** Localizes expensive computations to complex geometry areas; reduces false positives; separates game world and entities for physics simulation where voxels act as contact points and mass parts [S1, unofficial][S2].
*   **Limitations:** AABBs produce hard, physically implausible lighting due to cube face normals [S1, unofficial].
*   **When to use:** When scenes contain many primitives with expensive SDF evaluations, or when voxel data is sparse within a large bounding box [S1, unofficial][S2].
*   **When not to use:** Not given in the sources.

## Background
Bounding Volume Optimization was explored in the context of raymarching distance fields with CUDA [S2]. It addresses the problem of uniform computation cost across the frame by skipping evaluations for non-contributing objects [S2]. The concept of adapting voxel array sizes to reduce redundancy and false positives was discussed in the context of raycasting-based voxel rendering [S1, unofficial].

## Sources
[S1] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S2] Raymarching Distance Fields with CUDA, https://www.mdpi.com/2079-9292/10/22/2730, fetched 2026-10-27
