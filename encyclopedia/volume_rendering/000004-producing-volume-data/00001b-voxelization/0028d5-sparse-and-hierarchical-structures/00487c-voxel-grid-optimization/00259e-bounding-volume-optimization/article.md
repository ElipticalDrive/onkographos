# Bounding Volume Optimization

Also called: Adaptive Voxel-Array-Größe, BV Optimisation, Bounding Volume Optimisation, Bounding-Volume-Optimierung, SDF Bounding Volume Culling, Volumen-Größenanpassung

## Overview
Bounding Volume Optimization reduces the storage and computational cost of volume rendering by adapting the dimensions of the 3D voxel array to the actual spatial extent of the data, thereby eliminating empty regions that cause false positives during traversal [S1, unofficial]. Additionally, it minimizes the cost of the map function (e.g., Signed Distance Field evaluations) by skipping computations for objects that do not contribute to the minimal distance field, using bounding volumes to cull expensive evaluations [S2]. It sets itself apart from sibling methods like [Binary Voxel RLE Encoding](1071-binary-voxel-rle-encoding.md) by focusing on spatial culling and array dimensionality rather than bit-level compression, and from [3D Voxel Grid Smoothing](833-3d-voxel-grid-smoothing.md) by preserving geometric boundaries rather than interpolating values.

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel dataset defined on a grid, where the active data occupies a sub-volume smaller than the allocated grid dimensions. Optionally, a set of geometric primitives with associated SDF evaluation costs.
*   **Output:** A resized voxel array aligned with the data bounds, and/or a bounding volume structure (e.g., AABBs) used to cull SDF evaluations.

**Data Structures:**
1.  **Adaptive Voxel Array:** A 3D array with dimensions $D_x \times D_y \times D_z$ corresponding to the tightest bounding box of the active voxels.
    *   *Fields:* `data[D_x][D_y][D_z]` (scalar or vector values).
    *   *Layout:* Contiguous memory or texture format.
    *   *Size:* Reduced from the original fixed size (e.g., $512^3$) to the active extent (e.g., $512 \times 321 \times 512$) [S1, unofficial].
2.  **Bounding Volumes:** Axis-Aligned Bounding Boxes (AABBs) or similar primitives enclosing individual objects or clusters of primitives.
    *   *Fields:* `min[3]`, `max[3]` (float coordinates).
    *   *Usage:* Used to test if a ray or sample point intersects the object's spatial extent before evaluating its SDF [S2].

**Steps:**
1.  **Determine Active Bounds:** Scan the voxel grid to find the minimum and maximum coordinates $(x_{min}, y_{min}, z_{min})$ and $(x_{max}, y_{max}, z_{max})$ that contain non-empty or relevant data [S1, unofficial].
2.  **Resize Array:** Allocate a new voxel array with dimensions $D_x = x_{max} - x_{min} + 1$, $D_y = y_{max} - y_{min} + 1$, $D_z = z_{max} - z_{min} + 1$. Copy the active data into this new array, discarding the empty padding [S1, unofficial].
3.  **Construct Bounding Volumes:** For each geometric primitive or object in the scene, compute its bounding volume (e.g., AABB) [S2].
4.  **Cull SDF Evaluations:** During ray marching or volume traversal:
    *   For each sample point or ray segment, test against the bounding volumes of all objects [S2].
    *   If the sample point/ray is outside the bounding volume of an object, skip the evaluation of that object's SDF map function [S2].
    *   Only evaluate the SDF for objects whose bounding volumes intersect the current sample/ray [S2].
5.  **Compute Minimal Distance:** Aggregate the results from the evaluated SDFs to determine the minimal distance field value [S2].

**Formulas:**
*   **Array Dimension Reduction:**
    $$ D_x = x_{max} - x_{min} + 1 $$
    $$ D_y = y_{max} - y_{min} + 1 $$
    $$ D_z = z_{max} - z_{min} + 1 $$
    Where $x_{min}, x_{max}$, etc., are the bounds of the active voxel data [S1, unofficial].
*   **Bounding Volume Test:**
    For an AABB defined by $[min_x, max_x] \times [min_y, max_y] \times [min_z, max_z]$ and a point $P=(p_x, p_y, p_z)$:
    $$ \text{Inside} = (min_x \le p_x \le max_x) \land (min_y \le p_y \le max_y) \land (min_z \le p_z \le max_z) $$
    If `Inside` is false, skip SDF evaluation for this object [S2].

**Parameters:**
*   **Grid Resolution:** Determined by the active data extent. Example: $512 \times 321 \times 512$ instead of $512^3$ [S1, unofficial].
*   **Bounding Volume Type:** AABBs are mentioned as a means to provide insight, though noted to have limitations for lighting due to hard normals [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **False Positives:** Using a fixed, oversized array (e.g., $512^3$ for data fitting in $512 \times 321 \times 512$) increases false positives during traversal [S1, unofficial].
*   **Lighting Artifacts:** AABBs have flat normals on their faces, which can cause hard, physically implausible lighting effects if used for shading rather than just culling [S1, unofficial].
*   **GPU Architecture:** Modern GPUs are MIMD (Multiple Instruction, Multiple Data), allowing different Streaming Multiprocessors (SMs) to handle different instruction streams. This helps distribute expensive threads after cheaper parts finish early, which is beneficial when bounding volume optimization localizes expensive computations [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bounding_volume_optimization(voxel_data, primitives):
    # Step 1: Determine active bounds for voxel array
    x_min, y_min, z_min = find_min_bounds(voxel_data)
    x_max, y_max, z_max = find_max_bounds(voxel_data)
    
    # Step 2: Resize array
    new_width = x_max - x_min + 1
    new_height = y_max - y_min + 1
    new_depth = z_max - z_min + 1
    
    resized_voxel_array = allocate_3d_array(new_width, new_height, new_depth)
    copy_active_data(voxel_data, resized_voxel_array, x_min, y_min, z_min)
    
    # Step 3: Construct bounding volumes for primitives
    bounding_volumes = []
    for primitive in primitives:
        bv = compute_aabb(primitive)
        bounding_volumes.append(bv)
        
    return resized_voxel_array, bounding_volumes

def evaluate_sdf_with_culling(ray, primitives, bounding_volumes):
    min_dist = infinity
    
    for i, primitive in enumerate(primitives):
        bv = bounding_volumes[i]
        
        # Step 4: Cull if ray does not intersect bounding volume
        if not ray_intersects_aabb(ray, bv):
            continue
            
        # Evaluate SDF only if bounding volume test passes
        dist = evaluate_primitive_sdf(primitive, ray)
        if dist < min_dist:
            min_dist = dist
            
    return min_dist
```

## Subtopics

### Adaptive Voxel-Array-Größe
Focuses on resizing the voxel grid dimensions to match the active data extent, reducing memory usage and traversal false positives. Choose when the active volume is significantly smaller than the allocated grid. [S1, unofficial]

### SDF Bounding Volume Culling
Focuses on using bounding volumes to skip expensive SDF evaluations for objects outside the current view or ray path. Choose when the scene contains many expensive primitives. [S2]

## Operating characteristics
*   **Time Complexity:** Reduces the number of SDF evaluations from $O(N \cdot M)$ to $O(N \cdot K)$, where $N$ is the number of samples/rays, $M$ is the total number of primitives, and $K$ is the number of primitives intersecting the bounding volumes.
*   **Memory Complexity:** Reduces voxel array memory from $O(D_{fixed}^3)$ to $O(D_{active}^3)$, where $D_{active}$ is the dimension of the active data extent [S1, unofficial].
*   **Measured Performance:** In a scene with 20 expensive primitives at 720p, enabling BV optimization reduced average frame duration from 41 ms (24 fps) to 21 ms (48 fps) [S2].
*   **Strengths:** Eliminates false positives from empty space [S1, unofficial]; localizes expensive computations to areas with complex geometry [S2]; leverages GPU MIMD capabilities to distribute workload [S2].
*   **Limitations:** AABBs may cause hard lighting artifacts if used for shading [S1, unofficial]; requires additional computation to maintain bounding volumes.
*   **When to Use:** When the active voxel data is sparse or significantly smaller than the allocated grid [S1, unofficial]; when the scene contains many expensive SDF primitives [S2].
*   **When Not to Use:** When the active data fills the entire grid; when lighting quality is prioritized over performance and AABBs are used for shading.

## Background
Bounding Volume Optimization originated in the context of raycasting-based voxel rendering and CUDA-based raymarching of distance fields. It was discussed in a thesis on voxel rendering by Enes Hergül (2026) [S1, unofficial] and in a research article on raymarching distance fields with CUDA (2021) [S2]. The technique is used to improve performance in real-time rendering engines by reducing the computational load of SDF evaluations and optimizing memory usage for voxel data.

## Sources
[S1] Raycasting-basiertes Voxelrendering, https://serwiss.bib.hs-hannover.de/frontdoor/index/index/docId/2250, fetched 2026-10-25 (unofficial)
[S2] Raymarching Distance Fields with CUDA, https://www.mdpi.com/2079-9292/10/22/2730, fetched 2026-10-27
