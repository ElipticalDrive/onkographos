# Marching Cubes Mesh Extraction with Boundary Artifact Filtering

Also called: MC meshing, cumcubes marching cubes

## Overview
This method extracts a triangular mesh from a Signed Distance Field (SDF) using the Marching Cubes algorithm on batched volume data [S1, unofficial]. It sets itself apart from standard implementations by applying a strict validity mask and a 27-neighbor consistency filter to remove boundary artifacts and invalid geometry at batch edges [S1, unofficial].

## How it works
**Inputs:**
- `mesh_xyz`: Tensor of candidate vertex coordinates (shape $[N, 3]$) [S1, unofficial].
- `get_sdf(pos)`: Function returning SDF values at given positions [S1, unofficial].
- `get_valid_mask(pos)`: Function returning a boolean mask indicating if positions are within the valid spatial bounds [S1, unofficial].
- `lower`, `upper`: 3D vectors defining the spatial bounds of the current batch in world coordinates [S1, unofficial].
- `_res`: Scalar float representing the voxel resolution (grid spacing) [S1, unofficial].
- `x_num`, `y_num`, `z_num`: Integers defining the grid dimensions [S1, unofficial].
- `k_vis_attribute`: Integer flag (0 or 1) controlling vertex coloring [S1, unofficial].
- `count`: Integer offset for global vertex indexing [S1, unofficial].
- `save_enabled`: Boolean flag indicating whether to store results [S1, unofficial].

**Outputs:**
- Updated global vertex, face, and color buffers (if `save_enabled`) [S1, unofficial].
- Updated `count` offset [S1, unofficial].

**Data Structures:**
- `mesh_sdf`: 3D tensor of shape $[x\_num, y\_num, z\_num]$ storing SDF values [S1, unofficial].
- `vertices_cu`: Tensor of shape $[V, 3]$ containing extracted vertex coordinates [S1, unofficial].
- `faces_cu`: Tensor of shape $[F, 3]$ containing face indices referencing `vertices_cu` [S1, unofficial].
- `qpts`: Tensor of shape $[V, 3]$ with integer grid coordinates [S1, unofficial].

**Parameters:**
- Threshold: $0.0$ [S1, unofficial].
- Small positive value for outside space: $10^{-6}$ [S1, unofficial].

**Steps:**

1. **Validity Masking:** Compute a boolean mask `mesh_mask` for `mesh_xyz` using `get_valid_mask(mesh_xyz)` [S1, unofficial]. If `mesh_mask.sum() == 0`, skip the block [S1, unofficial].
2. **Indexing:** Extract valid coordinates: `valid_mesh_xyz = mesh_xyz[mesh_mask]` [S1, unofficial].
3. **SDF Query:** Query the SDF for valid points: `mask_xyz_sdf = get_sdf(valid_mesh_xyz)[0]` [S1, unofficial].
4. **Grid Initialization:** Initialize a full SDF tensor `mesh_sdf` of shape $[x\_num, y\_num, z\_num]$ with value $10^{-6}$ to represent outside space [S1, unofficial]. Populate valid indices with `mask_xyz_sdf` using index assignment `mesh_sdf[mesh_mask] = mask_xyz_sdf` [S1, unofficial].
5. **Bounds Calculation:** Calculate grid upper bounds: $upper[i] = lower[i] + dim\_num \times \_res$ for $i \in \{x, y, z\}$ [S1, unofficial].
6. **Marching Cubes:** Execute Marching Cubes on the SDF grid with threshold $0.0$ and bounds `lower`/`upper` to obtain `vertices_cu` and `faces_cu` [S1, unofficial]. If no faces or vertices are generated, skip the block [S1, unofficial].
7. **Quantization:** Quantize vertex coordinates to grid cells by dividing by resolution `_res` and flooring: $qpts = \lfloor vertices\_cu / \_res \rfloor$, cast to `int16` [S1, unofficial].
8. **Neighbor Retrieval:** Retrieve 27 neighbors (including self) for each quantized point using a standard neighbor generator, reshaped to $[-1, 3]$ [S1, unofficial].
9. **World Coordinate Conversion:** Convert neighbor grid indices back to world coordinates by multiplying by resolution `_res` [S1, unofficial].
10. **Neighbor Validity Check:** Determine valid vertices by checking if all 27 neighbors are valid: `valid_mask = get_valid_mask(world_neighbors).reshape(-1, 27).all(axis=1)` [S1, unofficial].
11. **Face Filtering:** A face is valid only if all 3 of its vertex indices correspond to valid vertices [S1, unofficial]. Apply mask: `face_valid = valid_mask[faces_cu.flatten()].reshape(-1, 3).all(axis=1)` [S1, unofficial]. Select valid face indices and update `faces_cu` [S1, unofficial]. If filtering removes all faces or vertices, skip the block [S1, unofficial].
12. **Vertex Coloring:** Compute vertex colors based on `k_vis_attribute` [S1, unofficial]. If $0$, set to gray $0.5$ [S1, unofficial]. If $1$, compute normalized gradient (normal) and map to RGB $[0, 1]$ via $color = \frac{normal}{2.0} + 0.5$ [S1, unofficial].
13. **Storage:** If saving is enabled, offset face indices by `count`, increment `count` by vertex count, reset world coordinates, and store vertices, faces, and colors (clamped to $[0, 255]$ uint8) in the mesher's vectors [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def extract_mesh_with_boundary_filter(
    mesh_xyz, get_sdf, get_valid_mask, lower, upper, _res,
    x_num, y_num, z_num, k_vis_attribute, count, save_enabled
):
    # 1. Validity mask
    mesh_mask = get_valid_mask(mesh_xyz)
    if mesh_mask.sum() == 0:
        return count, None, None, None

    # 2. Index valid points
    valid_mesh_xyz = mesh_xyz[mesh_mask]

    # 3. SDF query
    mask_xyz_sdf = get_sdf(valid_mesh_xyz)[0]

    # 4. Grid initialization
    mesh_sdf = np.full((x_num, y_num, z_num), 1e-6, dtype=np.float32)
    mesh_sdf[mesh_mask] = mask_xyz_sdf

    # 5. Bounds calculation
    upper = lower + np.array([x_num, y_num, z_num], dtype=np.float32) * _res

    # 6. Marching Cubes (standard routine)
    vertices_cu, faces_cu = mc_marching_cubes(mesh_sdf, 0.0, lower, upper)
    if vertices_cu is None or faces_cu is None or len(faces_cu) == 0:
        return count, None, None, None

    # 7. Quantization
    qpts = np.floor(vertices_cu / _res).astype(np.int16)

    # 8. Neighbor retrieval (27 neighbors including self)
    neighbors = get_27_neighbors(qpts)
    neighbors = neighbors.reshape(-1, 3)

    # 9. World coordinate conversion
    world_neighbors = neighbors * _res

    # 10. Neighbor validity check
    valid_mask = get_valid_mask(world_neighbors).reshape(-1, 27).all(axis=1)

    # 11. Face filtering
    face_valid = valid_mask[faces_cu.flatten()].reshape(-1, 3).all(axis=1)
    valid_face_indices = np.where(face_valid)[0]
    if len(valid_face_indices) == 0:
        return count, None, None, None
    faces_cu = faces_cu[valid_face_indices]

    # 12. Vertex coloring
    if k_vis_attribute == 0:
        colors = np.full((len(vertices_cu), 3), 0.5, dtype=np.float32)
    elif k_vis_attribute == 1:
        normals = compute_normals(vertices_cu, mesh_sdf, _res)
        normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)
        colors = normals / 2.0 + 0.5
        colors = np.clip(colors, 0.0, 1.0)
    else:
        colors = np.full((len(vertices_cu), 3), 0.5, dtype=np.float32)

    # 13. Storage
    if save_enabled:
        faces_cu = faces_cu + count
        count = count + len(vertices_cu)
        colors_uint8 = (colors * 255).astype(np.uint8)
        # Store in global buffers
        return count, vertices_cu, faces_cu, colors_uint8
    return count, None, None, None

def mc_marching_cubes(grid, threshold, lower, upper):
    # [G] Standard Marching Cubes implementation returning vertices and faces.
    return np.array([]), np.array([])

def get_27_neighbors(qpts):
    # [G] Returns 27 neighbor grid coordinates for each point in qpts.
    offsets = np.array([[dx, dy, dz] for dx in (-1, 0, 1)
                        for dy in (-1, 0, 1) for dz in (-1, 0, 1)])
    return (qpts[:, None, :] + offsets[None, :, :]).reshape(-1, 3)

def compute_normals(vertices, sdf_grid, res):
    # [G] Computes vertex normals via finite differences on the SDF grid.
    # Placeholder for gradient computation not detailed in sources.
    return np.zeros((len(vertices), 3))
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Effectively removes boundary artifacts and invalid geometry at batch edges by enforcing 27-neighbor consistency [S1, unofficial].
- **Limitations:** Not given in the sources.
- **When to use:** When extracting meshes from large volumes processed in batches where boundary consistency is critical [S1, unofficial].
- **When not to use:** Not given in the sources.

## Background
This method is part of the GS-SDF pipeline, which integrates Gaussian Splatting with Signed Distance Fields for novel view synthesis and mesh extraction [S1, unofficial]. It builds on [Batched Marching Cubes](19943-batched-marching-cubes.md) to handle memory constraints and improve mesh quality by filtering out invalid boundary regions [S1, unofficial].

## Sources
[S1] hku-mars/GS-SDF, https://github.com/hku-mars/GS-SDF, fetched 2026-10-27 (unofficial)
