# DCX Mesh Extraction via UDF and Marching Cubes

Also called: BVH UDF to Mesh, UDF-based Marching Cubes

## Overview
This method extracts a triangular mesh from a BVH (Bounding Volume Hierarchy) structure by computing an Unsigned Distance Field (UDF) on a regular grid, converting it to a Signed Distance Field (SDF) via flood fill, and applying Marching Cubes [S1, unofficial].

## How it works
**Inputs:**
- A BVH structure supporting unsigned distance queries [S1, unofficial].
- An integer `resolution` defining the grid dimensions ($N \times N \times N$) [S1, unofficial].

**Outputs:**
- A mesh object containing vertices, faces, and normals [S1, unofficial].

**Data Structures:**
- `udf`: A 3D array of shape $(N, N, N)$ of type `float32`, initialized to zero [S1, unofficial].
- `occ_mask`: A boolean mask of shape $(N, N, N)$ indicating occupied voxels [S1, unofficial].
- `sdf`: A 3D array of shape $(N, N, N)$ of type `float32`, representing the signed distance field [S1, unofficial].

**Steps:**

1.  **Grid Initialization:**
    Define the spatial range $[-0.5, 0.5]$ for X, Y, and Z axes [S1, unofficial]. Split this range into chunks of size $32$ for processing efficiency, though the final grid resolution is determined by the input `resolution` parameter [S1, unofficial]. Create a meshgrid from the coordinate ranges and flatten it to form a points tensor of shape $(num\_points, 3)$, where $num\_points = N^3$ [S1, unofficial].

2.  **UDF Query:**
    Query the BVH for the unsigned distance to the surface for all grid points [S1, unofficial]. The query returns a sub-UDF array. Reshape this result to $(N, N, N)$ and store it in the `udf` array [S1, unofficial].

3.  **Occupancy Determination:**
    Define occupancy using a threshold. A voxel is considered occupied if its UDF value is less than $2 / resolution$ [S1, unofficial].
    $$ occ = udf < \frac{2}{resolution} $$
    Convert `occ` to a tensor and perform a flood fill operation starting from the corner voxel $(0, 0, 0)$ to identify connected components [S1, unofficial].
    - Identify the `empty_label` corresponding to the background (the label at `floodfill_mask[0, 0, 0]`) [S1, unofficial].
    - Create an `empty_mask` where `floodfill_mask == empty_label` [S1, unofficial].
    - Create the final `occ_mask` as the inverse of the empty mask:
      $$ occ\_mask = \neg empty\_mask $$

4.  **UDF to SDF Conversion:**
    Initialize `sdf` as a copy of `udf`. Invert the sign of the distance values for all occupied regions:
    $$ sdf[occ\_mask] = -sdf[occ\_mask] $$
    Unoccupied regions retain their positive unsigned distance values [S1, unofficial].

5.  **Marching Cubes:**
    Apply the Marching Cubes algorithm to the `sdf` array with an isovalue of $0$ [S1, unofficial]. The spacing for the grid is uniform:
    $$ spacing = \left(\frac{1}{resolution}, \frac{1}{resolution}, \frac{1}{resolution}\right) $$
    This yields vertices `verts`, faces `faces`, normals `normals`, and values `values` [S1, unofficial].

6.  **Coordinate Adjustment:**
    The raw Marching Cubes output assumes a grid from $0$ to $N-1$ [S1, unofficial]. Adjust vertices to match the original $[-0.5, 0.5]$ bounding box:
    $$ verts = verts - 0.5 + \frac{0.5}{resolution - 1} $$
    $$ verts = verts \times \frac{resolution}{resolution - 1} $$
    Construct the final mesh using these adjusted vertices and the extracted faces [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch

def extract_mesh_from_bvh(bvh, resolution):
    # 1. Initialize UDF array
    udf = np.zeros((resolution, resolution, resolution), dtype=np.float32)
    
    # Define coordinate ranges [-0.5, 0.5]
    xs = np.linspace(-0.5, 0.5, resolution)
    ys = np.linspace(-0.5, 0.5, resolution)
    zs = np.linspace(-0.5, 0.5, resolution)
    xs, ys, zs = np.meshgrid(xs, ys, zs, indexing='ij')
    points = np.stack([xs, ys, zs], axis=-1).reshape(-1, 3)
    
    # [G] Chunked processing: split ranges into chunks of size 32 for BVH query
    chunk_size = 32
    for xi in range(0, resolution, chunk_size):
        for yi in range(0, resolution, chunk_size):
            for zi in range(0, resolution, chunk_size):
                x_end = min(xi + chunk_size, resolution)
                y_end = min(yi + chunk_size, resolution)
                z_end = min(zi + chunk_size, resolution)
                chunk_pts = points[xi:x_end, yi:y_end, zi:z_end].reshape(-1, 3)
                # [G] Standard BVH unsigned distance query
                sub_udf, _, _ = bvh.unsigned_distance(chunk_pts, return_uvw=False)
                udf[xi:x_end, yi:y_end, zi:z_end] = sub_udf.reshape(x_end-xi, y_end-yi, z_end-zi)
    
    # 2. Determine occupancy
    occ = udf < (2.0 / resolution)
    occ_tensor = torch.from_numpy(occ).cuda()
    
    # [G] Standard flood fill algorithm to label connected components
    floodfill_mask = flood_fill(occ_tensor)
    
    # Identify empty label from corner [0,0,0]
    empty_label = floodfill_mask[0, 0, 0].item()
    
    # Create masks
    empty_mask = (floodfill_mask == empty_label)
    occ_mask = ~empty_mask
    
    # 3. Convert UDF to SDF
    sdf = udf.copy()
    occ_mask_np = ~empty_mask.cpu().numpy()
    sdf[occ_mask_np] *= -1
    
    # 4. Apply Marching Cubes
    spacing = (1.0/resolution, 1.0/resolution, 1.0/resolution)
    # [G] Standard Marching Cubes algorithm on the 3D grid with isovalue 0 and given spacing
    verts, faces, normals, values = marching_cubes_standard(sdf, 0, spacing=spacing)
    
    # 5. Adjust vertex coordinates
    verts = verts - 0.5 + (0.5 / (resolution - 1))
    verts = verts * (resolution / (resolution - 1))
    
    # [G] Standard mesh object construction
    mesh = create_mesh(verts, faces)
    
    return mesh
```

**Parameters:**
- `resolution`: Integer defining the grid resolution for UDF sampling. Typical values are not specified in the sources, but the implementation uses chunks of size 32 for intermediate processing [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Flood Fill Background:** The background (empty) label is determined by the voxel at $(0, 0, 0)$ [S1, unofficial].
- **Occupancy Threshold:** The threshold $2/resolution$ is critical. Voxels with UDF less than this value are considered inside [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Not given in the sources [S1, unofficial].
- **Limitations:** Not given in the sources [S1, unofficial].
- **When to use:** Not given in the sources [S1, unofficial].
- **When not to use:** Not given in the sources [S1, unofficial].

## Background
This method originates from the DCx repository, utilizing a UDF-based approach combined with Marching Cubes for mesh extraction [S1, unofficial].

## Sources
[S1] jjjkkyz/DCx, https://github.com/jjjkkyz/DCx, fetched 2026-10-26 (unofficial)
