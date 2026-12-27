# Vessel Voxelizer

Also called: GPU accelerated (fuzzy) voxelization of vascular structures, Vessel Voxelization

## Overview
Vessel Voxelizer is a CUDA-accelerated method that converts vascular structures, defined as line segments with associated radii, into a 3D fuzzy voxel volume [S1, unofficial]. Unlike binary voxelization, each voxel's value represents the fraction of its volume occupied by the vessel, calculated by supersampling points within the voxel and testing their distance to the vessel segments, setting it apart from general-purpose voxelizers by specializing in tubular geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   `vessel_positions`: Array of shape $(N, 2, 3)$ containing $N$ vessel segments [S1, unofficial]. Each segment is defined by a start point $p_0^i$ and an end point $p_1^i$ in 3D space [S1, unofficial].
    *   `vessel_radii`: Array of shape $(N,)$ containing the radius $r^i$ for each vessel segment [S1, unofficial].
    *   `volume_shape`: Array of 3 integers defining the dimensions $(n_x, n_y, n_z)$ of the output voxel grid [S1, unofficial].
    *   `volume_origin`: Array of 3 floats $(x_0, y_0, z_0)$ defining the coordinates of the voxel at index $(0,0,0)$ [S1, unofficial].
    *   `volume_spacing`: Array of 3 floats (or a single float) defining the side length of each voxel along each axis [S1, unofficial].
*   **Output:**
    *   `volume`: A 3D array of shape $(n_x, n_y, n_z)$ with `float32` values [S1, unofficial]. Each value is in the range $[0.0, 1.0]$, representing the fill fraction of the vessel within that voxel [S1, unofficial].

**Data Structures:**
*   **Vessel Bounding Boxes (`vessel_bbox`):** Precomputed on the CPU [S1, unofficial]. For each vessel $i$, the bounding box is calculated by sorting the start and end points along each axis and expanding by the radius [S1, unofficial]. The layout is a flattened array of shape $(N, 2, 3)$, where `vessel_bbox[i, 0, :]` is the minimum corner and `vessel_bbox[i, 1, :]` is the maximum corner [S1, unofficial]. In the CUDA kernel, this is accessed as a flat array with stride $2 \times 3$ per vessel [S1, unofficial].
*   **Internal Sample Points:** A temporary array of size $K^3$ allocated per thread to track which supersampled points are covered by any vessel [S1, unofficial].

**Parameters:**
*   $K$: The supersampling resolution per voxel dimension [S1, unofficial]. The total number of sample points per voxel is $K^3$ [S1, unofficial]. The source code hardcodes $K=10$, resulting in 1000 points per voxel [S1, unofficial].
*   Thread Block Dimensions: Fixed at $8 \times 8 \times 8$ threads per block [S1, unofficial].

**Algorithm Steps:**
1.  **Preprocessing (CPU):** For each vessel $i$ with start point $p_0^i$, end point $p_1^i$, and radius $r^i$:
    a. Sort the points to determine min/max coordinates: $p_{min} = \min(p_0^i, p_1^i)$, $p_{max} = \max(p_0^i, p_1^i)$ [S1, unofficial].
    b. Compute bounding box: $bbox_{min}^i = p_{min} - r^i$, $bbox_{max}^i = p_{max} + r^i$ [S1, unofficial].
    c. Store $bbox_{min}^i$ and $bbox_{max}^i$ in `vessel_bbox` [S1, unofficial].
2.  **Kernel Launch:** Launch a CUDA kernel with a 3D grid of threads corresponding to the voxel dimensions $(n_x, n_y, n_z)$ [S1, unofficial]. Each thread $(x, y, z)$ is responsible for computing the value of one voxel [S1, unofficial].
3.  **Voxel Coordinate Calculation:** For a thread at index $(x, y, z)$:
    $$ voxel\_min[d] = volume\_origin[d] + x[d] \cdot volume\_spacing[d] $$
    $$ voxel\_max[d] = voxel\_min[d] + volume\_spacing[d] $$
    where $d \in \{0, 1, 2\}$ corresponds to axes $x, y, z$ [S1, unofficial].
4.  **Bounding Box Culling:** Initialize a counter `intersections = 0` [S1, unofficial]. For each vessel $i$ from $0$ to $N-1$:
    a. Check if the voxel intersects the vessel's bounding box:
       $$ intersects = (voxel\_max[0] \ge bbox_{min}^i[0] \land voxel\_min[0] \le bbox_{max}^i[0]) \land $$
       $$ (voxel\_max[1] \ge bbox_{min}^i[1] \land voxel\_min[1] \le bbox_{max}^i[1]) \land $$
       $$ (voxel\_max[2] \ge bbox_{min}^i[2] \land voxel\_min[2] \le bbox_{max}^i[2]) $$
    b. If `!intersects`, skip to the next vessel [S1, unofficial].
5.  **Internal Sampling:** If the bounding box intersects, iterate through a $K \times K \times K$ grid of sample points within the voxel [S1, unofficial]. For $ix, iy, iz$ from $0$ to $K-1$:
    a. Calculate the check point coordinates:
       $$ check\_point[d] = voxel\_min[d] + \left( \frac{1}{2K} + \frac{ix}{K} \right) \cdot volume\_spacing[d] $$
       for $d \in \{0, 1, 2\}$ [S1, unofficial]. This places points in the center of $K$ sub-cells along each axis [S1, unofficial].
    b. Compute the squared distance from `check_point` to the vessel segment $i$ (defined by $p_0^i, p_1^i$):
       i. Calculate vector $ls\_dir = p_1^i - p_0^i$ [S1, unofficial].
       ii. Calculate vector $p\_to\_ls\_start = check\_point - p_0^i$ [S1, unofficial].
       iii. Calculate projection parameter $t$:
            $$ t = \text{clamp}\left( \frac{p\_to\_ls\_start \cdot ls\_dir}{ls\_dir \cdot ls\_dir}, 0.0, 1.0 \right) $$
       iv. Calculate projected point $p_{proj} = p_0^i + t \cdot ls\_dir$ [S1, unofficial].
       v. Calculate squared distance:
            $$ dist\_squared = |check\_point - p_{proj}|^2 $$
    c. If $dist\_squared \le (r^i)^2$, set the corresponding entry in the `internal_point` array to 1 [S1, unofficial].
6.  **Volume Update:** After checking all vessels, sum the `internal_point` array to get `intersections` [S1, unofficial]. Compute the voxel value:
    $$ volume[x, y, z] = \frac{intersections}{K^3} $$
    This maps 0 points to 0.0 and all points to 1.0 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def vessel_voxelizer(volume_shape, volume_origin, volume_spacing, vessel_positions, vessel_radii, K=10):
    """
    Simulates the GPU kernel logic for a single voxel to demonstrate the algorithm.
    In practice, this runs in parallel on CUDA.
    """
    def process_voxel(x, y, z, vol_origin, vol_spacing, vessels, bboxes, radii, K):
        spacing = vol_spacing
        voxel_min = vol_origin + np.array([x, y, z], dtype=np.float32) * spacing
        voxel_max = voxel_min + spacing
        
        # Array to track which sample points are covered by any vessel
        internal_point = np.zeros(K * K * K, dtype=np.float32)
        
        for i in range(len(vessels)):
            # Bounding Box Check
            bbox_min = bboxes[i, 0, :]
            bbox_max = bboxes[i, 1, :]
            
            if not (voxel_max[0] >= bbox_min[0] and voxel_min[0] <= bbox_max[0] and
                    voxel_max[1] >= bbox_min[1] and voxel_min[1] <= bbox_max[1] and
                    voxel_max[2] >= bbox_min[2] and voxel_min[2] <= bbox_max[2]):
                continue
            
            # Sampling
            p0 = vessels[i, 0, :]
            p1 = vessels[i, 1, :]
            r = radii[i]
            
            for ix in range(K):
                for iy in range(K):
                    for iz in range(K):
                        # Calculate check point
                        check_point = voxel_min + np.array([
                            (1.0 / (2 * K) + ix / K) * spacing[0],
                            (1.0 / (2 * K) + iy / K) * spacing[1],
                            (1.0 / (2 * K) + iz / K) * spacing[2]
                        ], dtype=np.float32)
                        
                        # Distance to line segment
                        ls_dir = p1 - p0
                        p_to_ls_start = check_point - p0
                        ls_dir_dot = np.dot(ls_dir, ls_dir)
                        
                        if ls_dir_dot == 0:
                            dist_sq = np.dot(p_to_ls_start, p_to_ls_start)
                        else:
                            t = np.dot(p_to_ls_start, ls_dir) / ls_dir_dot
                            t = max(0.0, min(1.0, t))
                            p_proj = p0 + t * ls_dir
                            dist_sq = np.sum((check_point - p_proj) ** 2)
                        
                        if dist_sq <= r * r:
                            internal_point[(iz * K * K) + (iy * K) + ix] = 1.0
                                
        intersections = np.sum(internal_point)
        return intersections / (K * K * K)

    volume = np.zeros(volume_shape, dtype=np.float32)
    for x in range(volume_shape[0]):
        for y in range(volume_shape[1]):
            for z in range(volume_shape[2]):
                volume[x, y, z] = process_voxel(x, y, z, volume_origin, volume_spacing, vessel_positions, vessel_bbox, vessel_radii, K)
                    
    return volume
```

**Edge Cases and Pitfalls:**
*   The number of sample points $K$ is hardcoded in the source code, limiting adaptability to different resolution requirements [S1, unofficial].
*   Zero-length vessel segments (where $p_0^i = p_1^i$) are handled by checking the distance to the single point when $ls\_dir \cdot ls\_dir = 0$ [G].
*   The method computes the union of vessel coverage per voxel; overlapping vessels do not cause values to exceed 1.0 [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(V \cdot N_{voxels} \cdot K^3)$ in the worst case, where $V$ is the number of vessels, $N_{voxels}$ is the total number of voxels, and $K$ is the sampling resolution (10) [S1, unofficial]. The bounding box check provides early exit optimization [S1, unofficial].
*   **Memory Complexity:** $O(N_{voxels} + V)$ [G]. The output volume dominates memory usage [G]. The GPU kernel requires minimal shared memory, only storing temporary variables for the current voxel and vessel calculations [G].
*   **Performance:** The method is highly parallelizable, with one thread per voxel [S1, unofficial]. GPU acceleration makes it feasible for large volumes and many vessels [S1, unofficial].
*   **Strengths:** Accurate representation of vessel volume within voxels (fuzzy/soft boundary) [S1, unofficial]. GPU acceleration makes it feasible for large volumes and many vessels [S1, unofficial]. Simple logic: distance-to-segment test [S1, unofficial].
*   **Limitations:** $K$ is hardcoded in the source, limiting adaptability to different resolution requirements [S1, unofficial]. Values are clamped to $[0.0, 1.0]$ per voxel, representing the union of vessel coverage across all segments [S1, unofficial]. Bounding box culling is axis-aligned and may not be tight for angled vessels, leading to unnecessary distance calculations [G].
*   **When to use:** Use when converting vascular tree data into voxel grids for volume rendering or medical imaging pipelines where soft boundaries and GPU acceleration are required [S1, unofficial].
*   **When not to use:** Avoid when strict binary occupancy is needed, when vessel radii vary dynamically per sample point, or when adaptive supersampling is required [G].

## Background
Vessel Voxelizer is an open-source project hosted on GitHub by faberno [S1, unofficial]. It is not a peer-reviewed academic paper but a practical implementation for converting vascular tree data (often from medical imaging or simulations) into voxel grids suitable for volume rendering or further processing [S1, unofficial]. It uses CUDA for parallelization and nanobind for Python bindings [S1, unofficial].

## Sources
[S1] faberno/vessel_voxelizer, https://github.com/faberno/vessel_voxelizer, fetched 2026-10-26 (unofficial)
