# Voxel Center Generation from Bounding Box

Also called: BboxToVoxels, Bounding Box to Voxels

## Overview
This method generates a list of 3D coordinates representing the centers of voxels that fill a specified axis-aligned bounding box at a given resolution [S2]. It differs from [Voxel Center Computation from Indices](11239-voxel-center-computation-from-indices.md) by accepting a bounding box and voxel size directly rather than pre-computed indices [S1].

## How it works
**Inputs:**
*   `ZBbox`: A bounding box object containing `Min` (3D vector) and `Diagonal` (3D vector, where `Diagonal = Max - Min`) [S1].
*   `vSize`: A 3D vector representing the side length of a single voxel along each axis $(v_x, v_y, v_z)$ [S1].

**Outputs:**
*   `VoxelPoints`: A list of 3D points, where each point is the center of a voxel within the bounding box [S1].

**Data Structures:**
*   `Point3d`/`Vector3d`: Structures with fields `x`, `y`, `z` supporting addition and scalar multiplication [G].
*   `List`: A dynamic array storing `Point3d` objects [S1].

**Parameters:**
*   `vSize`: Typical values depend on the scene scale and desired resolution [G].
*   `ZBbox`: Defined by the extent of the volume data or camera frustum [G].

**Steps:**
1.  **Initialize:**
    *   Set integer counters $i=0, j=0, k=0$ [S1].
    *   Calculate the maximum index for each dimension using floor division of the bounding box diagonal by the voxel size:
        $$ I_{max} = \left\lfloor \frac{ZBbox.Diagonal.x}{vSize.x} \right\rfloor $$
        $$ J_{max} = \left\lfloor \frac{ZBbox.Diagonal.y}{vSize.y} \right\rfloor $$
        $$ K_{max} = \left\lfloor \frac{ZBbox.Diagonal.z}{vSize.z} \right\rfloor $$
        [S1]
    *   Create an empty list `VoxelPoints` [S1].

2.  **Iterate and Compute Centers:**
    *   Loop $k$ from $0$ to $K_{max} - 1$ [S1].
    *   Loop $j$ from $0$ to $J_{max} - 1$ [S1].
    *   Loop $i$ from $0$ to $I_{max} - 1$ [S1].
    *   For each triplet $(i, j, k)$:
        *   Compute the relative offset from the bounding box minimum:
            $$ P_{rel} = (i \cdot vSize.x, \ j \cdot vSize.y, \ k \cdot vSize.z) $$
            [S1]
        *   Compute the absolute center by adding the bounding box minimum and half the voxel size:
            $$ P_{center} = P_{rel} + ZBbox.Min + (0.5 \cdot vSize.x, \ 0.5 \cdot vSize.y, \ 0.5 \cdot vSize.z) $$
            [S1]
        *   Append $P_{center}$ to `VoxelPoints` [S1].

3.  **Return:**
    *   Return `VoxelPoints` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def BboxToVoxels(ZBbox, vSize):
    # ZBbox is an object with attributes Min (Vector3) and Diagonal (Vector3)
    # vSize is a Vector3 with attributes x, y, z
    
    # 1. Initialize
    Imax = math.floor(ZBbox.Diagonal.x / vSize.x)
    Jmax = math.floor(ZBbox.Diagonal.y / vSize.y)
    Kmax = math.floor(ZBbox.Diagonal.z / vSize.z)
    
    VoxelPoints = []
    
    # 2. Create voxels
    for k in range(Kmax):
        for j in range(Jmax):
            for i in range(Imax):
                # Relative point based on index and voxel size
                rel_x = i * vSize.x
                rel_y = j * vSize.y
                rel_z = k * vSize.z
                
                # Absolute center: Min + relative_offset + half_voxel_size
                center_x = ZBbox.Min.x + rel_x + 0.5 * vSize.x
                center_y = ZBbox.Min.y + rel_y + 0.5 * vSize.y
                center_z = ZBbox.Min.z + rel_z + 0.5 * vSize.z
                
                VoxelPoints.append((center_x, center_y, center_z))
                
    # 3. Return
    return VoxelPoints
```

**Edge Cases and Pitfalls:**
*   **Zero or Negative Voxel Size:** If any component of `vSize` is zero or negative, division by zero or incorrect floor calculations occur [G].
*   **Empty Bounding Box:** If `ZBbox.Diagonal` has any zero component, the corresponding `Imax`, `Jmax`, or `Kmax` will be 0, resulting in an empty list [G].
*   **Precision:** Using floating-point arithmetic for `Diagonal / vSize` before flooring may introduce small errors if the bounding box dimensions are not exact multiples of the voxel size [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Guarantees 6-connectivity for the resulting raster [S1].
*   **Limitations:** Ignores partial voxels at the boundaries due to floor operation [G].
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
The method is defined as Algorithm 6 in the paper "Voxelization algorithms for geospatial applications" [S1, S2]. It was applied to datasets such as street centerlines from Istanbul (Tarlabasi) to generate voxelized representations for geospatial analysis [S1]. The approach ensures 6-connectivity, which is noted as equally effective as other targets for connectivity [S1].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://doi.org/10.1016/j.mex.2016.01.001, fetched 2026-10-26
[S2] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
[S3] Voxelization Algorithms for Geospatial Applications, https://www.researchgate.net/publication/290507635_Voxelization_Algorithms_for_Geospatial_Applications, fetched 2026-11-07
