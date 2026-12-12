# DCX Mesh Extraction via UDF and Marching Cubes

Also called: BVH UDF to Mesh, UDF-based Marching Cubes

## Overview
This method extracts a triangular mesh from a BVH structure by computing an Unsigned Distance Field (UDF) on a grid, converting it to a Signed Distance Field (SDF) using flood fill, and applying Marching Cubes [S1, unofficial]. It bypasses explicit voxelization of the BVH geometry by querying the BVH directly for distance values, which allows for smooth, high-quality meshes even from sparse or hierarchical input representations [S1, unofficial].

## How it works
**Inputs:**
- A BVH structure supporting unsigned distance queries [S1, unofficial].
- An integer `resolution` defining the grid dimensions $R \times R \times R$ [S1, unofficial].

**Outputs:**
- A `trimesh.Trimesh` object containing vertices, faces, and normals [S1, unofficial].

**Data Structures:**
- `udf`: A 3D array of shape $(R, R, R)$ of type `float32`, initialized to zeros [S1, unofficial].
- `occ_mask`: A boolean 3D array of shape $(R, R, R)$ indicating occupied voxels [S1, unofficial].
- `sdf`: A 3D array of shape $(R, R, R)$ of type `float32`, representing the signed distance field [S1, unofficial].

**Steps:**

1.  **Grid Initialization**:
    Define the coordinate space range as $[-0.5, 0.5]$ for X, Y, and Z axes [S1, unofficial]. Split this range into chunks of size $N=32$ to optimize BVH query batching [S1, unofficial]. Create a meshgrid from the coordinate vectors $x_s, y_s, z_s$ [S1, unofficial]. Concatenate these to form a points tensor of shape $(num\_points, 3)$, where $num\_points$ is the total number of grid vertices [S1, unofficial].

2.  **UDF Computation**:
    Query the BVH for the unsigned distance to the surface for all points in the tensor [S1, unofficial].
    $$ udf_{sub} = \text{BVH.unsigned\_distance}(pts, \text{return\_uvw}=\text{False}) $$
    Reshape the resulting 1D array of distances and store them in the `udf` array at the corresponding grid indices [S1, unofficial].

3.  **Occupancy Determination**:
    Define an initial occupancy threshold:
    $$ \text{threshold} = \frac{2}{R} $$
    Create a binary occupancy mask where voxels are considered potentially occupied if their UDF value is less than the threshold:
    $$ occ = (udf < \text{threshold}) $$
    Convert `occ` to a tensor and move it to CUDA memory if available [S1, unofficial]. Perform a 3D flood fill on `occ` to label connected components [S1, unofficial]. Identify the label corresponding to the background (empty space) by checking the value at the corner voxel $(0, 0, 0)$:
    $$ \text{empty\_label} = \text{floodfill\_mask}[0, 0, 0] $$
    Create an empty mask where voxels equal `empty_label` are true. Invert this to create the final `occ_mask`:
    $$ occ\_mask = \neg (\text{floodfill\_mask} == \text{empty\_label}) $$
    *Pitfall*: The flood fill must correctly identify the exterior background [S1, unofficial]. If the object touches the boundary or the corner voxel is inside the object, the background label identification may fail [S1, unofficial]. The threshold $2/R$ ensures that voxels very close to the surface (within 2 voxel units) are treated as occupied to prevent holes [S1, unofficial].

4.  **SDF Conversion**:
    Initialize the SDF array with the UDF values:
    $$ sdf = udf $$
    Invert the sign for all occupied regions to distinguish interior from exterior:
    $$ sdf[i, j, k] = -sdf[i, j, k] \quad \text{if } occ\_mask[i, j, k] \text{ is true} $$

5.  **Marching Cubes Extraction**:
    Apply the Marching Cubes algorithm to the `sdf` array with an isolevel of 0 [S1, unofficial]. The spacing for the grid is uniform:
    $$ \text{spacing} = \left(\frac{1}{R}, \frac{1}{R}, \frac{1}{R}\right) $$
    $$ \text{verts}, \text{faces}, \text{normals}, \text{values} = \text{marching\_cubes}(sdf, 0, \text{spacing}=\text{spacing}) $$

6.  **Coordinate Adjustment**:
    The raw vertices from Marching Cubes are typically in grid index space $[0, R-1]$ [S1, unofficial]. Adjust them to the canonical space $[-0.5, 0.5]$ and scale to the correct resolution:
    $$ \text{verts}_{adj} = \text{verts} - 0.5 + \frac{0.5}{R-1} $$
    $$ \text{verts}_{final} = \text{verts}_{adj} \times \frac{R}{R-1} $$
    Construct the final mesh object using the adjusted vertices and faces [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
from skimage import measure
import trimesh

def flood_fill_3d(mask):
    """Simple 3D flood fill to label connected components [G]."""
    labeled_array, _ = np.unique(mask.astype(int), return_inverse=True)
    # Standard BFS flood fill implementation for self-containment
    from collections import deque
    visited = np.zeros_like(mask, dtype=bool)
    queue = deque()
    # Start from (0,0,0)
    queue.append((0, 0, 0))
    visited[0, 0, 0] = True
    label = 1
    while queue:
        x, y, z = queue.popleft()
        for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
            nx, ny, nz = x+dx, y+dy, z+dz
            if 0 <= nx < mask.shape[0] and 0 <= ny < mask.shape[1] and 0 <= nz < mask.shape[2]:
                if not visited[nx, ny, nz] and mask[nx, ny, nz]:
                    visited[nx, ny, nz] = True
                    queue.append((nx, ny, nz))
    # Assign labels to connected regions
    labeled = np.zeros_like(mask, dtype=np.int32)
    current_label = 1
    for i in range(mask.shape[0]):
        for j in range(mask.shape[1]):
            for k in range(mask.shape[2]):
                if mask[i, j, k] and not visited[i, j, k]:
                    # New component found, flood fill it
                    q = deque([(i, j, k)])
                    visited[i, j, k] = True
                    while q:
                        cx, cy, cz = q.popleft()
                        labeled[cx, cy, cz] = current_label
                        for dx, dy, dz in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                            nx, ny, nz = cx+dx, cy+dy, cz+dz
                            if 0 <= nx < mask.shape[0] and 0 <= ny < mask.shape[1] and 0 <= nz < mask.shape[2]:
                                if not visited[nx, ny, nz] and mask[nx, ny, nz]:
                                    visited[nx, ny, nz] = True
                                    q.append((nx, ny, nz))
                    current_label += 1
    return labeled

def extract_mesh_from_bvh(bvh, resolution):
    """
    Extracts a mesh from a BVH using UDF and Marching Cubes [S1, unofficial].
    
    Args:
        bvh: An object with an unsigned_distance method [S1, unofficial].
        resolution: Integer grid resolution R [S1, unofficial].
        
    Returns:
        trimesh.Trimesh object [S1, unofficial].
    """
    R = resolution
    
    # 1. Initialize UDF array
    udf = np.zeros((R, R, R), dtype=np.float32)
    
    # Define coordinate ranges [-0.5, 0.5]
    # Split into chunks of size N=32 for batching [S1, unofficial]
    N = 32
    xs = np.linspace(-0.5, 0.5, R)
    ys = np.linspace(-0.5, 0.5, R)
    zs = np.linspace(-0.5, 0.5, R)
    
    # Iterate over chunks xi, yi, zi [S1, unofficial]
    for xi in range(0, R, N):
        for yi in range(0, R, N):
            for zi in range(0, R, N):
                x_end = min(xi + N, R)
                y_end = min(yi + N, R)
                z_end = min(zi + N, R)
                xs_chunk = xs[xi:x_end]
                ys_chunk = ys[yi:y_end]
                zs_chunk = zs[zi:z_end]
                
                # Create meshgrid from xs, ys, zs [S1, unofficial]
                xx, yy, zz = np.meshgrid(xs_chunk, ys_chunk, zs_chunk, indexing='ij')
                # Concatenate to form points tensor of shape (num_points, 3) [S1, unofficial]
                pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
                
                # Query BVH for unsigned distance [S1, unofficial]
                sub_udf, _, _ = bvh.unsigned_distance(pts, return_uvw=False)
                # Reshape result and store in udf at corresponding indices [S1, unofficial]
                udf[xi:x_end, yi:y_end, zi:z_end] = sub_udf.reshape(x_end - xi, y_end - yi, z_end - zi)
    
    # 3. Determine Occupancy
    threshold = 2.0 / R
    occ = udf < threshold
    
    # Convert to torch tensor and move to CUDA if available [S1, unofficial]
    occ_tensor = torch.from_numpy(occ).to('cuda')
    
    # Perform 3D flood fill [S1, unofficial]
    floodfill_mask = flood_fill_3d(occ_tensor.cpu().numpy())
    
    # Identify background label from corner voxel [0,0,0] [S1, unofficial]
    empty_label = floodfill_mask[0, 0, 0]
    
    # Create empty mask and occupancy mask [S1, unofficial]
    empty_mask = (floodfill_mask == empty_label)
    occ_mask = ~empty_mask
    
    # 4. Convert UDF to SDF
    sdf = udf.copy()
    occ_mask_np = occ_mask.cpu().numpy()
    sdf[occ_mask_np] *= -1
    
    # 5. Apply Marching Cubes
    # spacing is 1/R in each dimension [S1, unofficial]
    spacing = (1.0/R, 1.0/R, 1.0/R)
    verts, faces, normals, values = measure.marching_cubes(sdf, level=0, spacing=spacing)
    
    # 6. Adjust Vertex Coordinates
    # Map from grid indices [0, R-1] to canonical space [-0.5, 0.5] [S1, unofficial]
    verts = verts - 0.5 + (0.5 / (R - 1))
    verts = verts * (R / (R - 1))
    
    # Create trimesh [S1, unofficial]
    mesh = trimesh.Trimesh(verts, faces)
    
    return mesh
```

## Operating characteristics
- **Time Complexity**: Dominated by the BVH distance queries for $R^3$ points [G]. If the BVH query is $O(\log N)$, total time is $O(R^3 \log N)$ [G]. Flood fill is $O(R^3)$ [G]. Marching Cubes is $O(R^3)$ [G].
- **Memory Complexity**: $O(R^3)$ for the UDF, SDF, and occupancy masks [G]. The BVH structure itself is external [G].
- **Strengths**: Produces smooth, high-quality meshes directly from hierarchical BVH data without intermediate voxelization artifacts [G]. Handles complex topologies well via the flood fill step [G].
- **Limitations**: Requires significant memory for high resolutions ($R^3$ floats) [G]. The flood fill step can be slow for very large volumes if not optimized [G]. The occupancy threshold $2/R$ is a heuristic that may need tuning for very thin features [S1, unofficial].
- **When to use**: When the input is a BVH (e.g., from a physics engine or hierarchical model) and a smooth, watertight mesh is required [G].
- **When not to use**: For extremely high-resolution grids where memory is constrained, or when the BVH does not support efficient distance queries [G].

## Background
This method is derived from the DCX (Distance Field Conversion eXtraction) pipeline, specifically the implementation found in the `jjjkkyz/DCx` repository [S1, unofficial]. It leverages the mathematical properties of distance fields to bridge the gap between hierarchical spatial structures (BVH) and polygonal mesh representations [S1, unofficial]. The use of flood fill to convert UDF to SDF is a standard technique in distance field processing to resolve interior/exterior ambiguity, which is critical for correct Marching Cubes topology [G].

## Sources
[S1] jjjkkyz/DCx, https://github.com/jjjkkyz/DCx, fetched 2026-10-26 (unofficial)
