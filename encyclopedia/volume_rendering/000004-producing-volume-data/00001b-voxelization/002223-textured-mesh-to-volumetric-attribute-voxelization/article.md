# Textured Mesh to Volumetric Attribute Voxelization
## Overview
This method samples texture maps into voxel space to produce volumetric attributes, converting a textured mesh asset into a structured 3D grid containing material properties such as base color, metallic, and roughness [S1, unofficial]. It solves the problem of generating a volumetric representation with surface attributes from unstructured polygonal geometry, distinguishing itself from binary occupancy voxelization by explicitly mapping texture data to 3D voxel coordinates [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: An asset consisting of a mesh (vertices, faces) with associated texture maps; a grid resolution `grid_size` (typically a scalar or tuple $(N_x, N_y, N_z)$); and an axis-aligned bounding box `aabb` defined by minimum and maximum corners (e.g., $[-0.5, -0.5, -0.5]$ to $[0.5, 0.5, 0.5]$) [S1, unofficial].
*   **Output**: A tensor `voxel_indices_mat` containing the 3D indices of occupied voxels, and a dictionary `attributes` mapping property names (e.g., `'base_color'`, `'metallic'`, `'roughness'`) to tensors of values aligned with the voxel indices [S1, unofficial].

**Data Structures**
*   `voxel_indices_mat`: A 2D tensor of integer indices representing the spatial location of each sampled attribute [S1, unofficial].
*   `attributes`: A dictionary where keys are string identifiers for material properties and values are tensors of floating-point numbers corresponding to the sampled texture values at those indices [S1, unofficial].

**Steps**
1.  **Normalize Geometry**: Translate the mesh vertices so that the bounding box origin is at $(0,0,0)$ by subtracting the minimum corner `aabb[0]` from all vertex coordinates [S1, unofficial].
2.  **Compute Grid Parameters**: Calculate the voxel grid dimensions from the bounding box dimensions and the desired resolution `grid_size` [S1, unofficial]. If `grid_size` is not provided, it is derived by rounding $(max - min) / voxel\_size$ to the nearest integer [S1, unofficial].
3.  **Intersect and Sample**: Perform a geometric intersection test between the mesh triangles and the voxel grid to populate occupied voxel indices and their associated attribute values [S1, unofficial].
4.  **Sort and Align**: To ensure consistent ordering of attributes relative to voxel indices, serialize the voxel indices into a sequence ID [S1, unofficial]. Compute a mapping index by sorting these sequence IDs [S1, unofficial]. Apply this sorting permutation to all attribute tensors to align them with the sorted `voxel_indices_mat` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def textured_mesh_to_volumetric_attr(vertices, faces, grid_size, aabb):
    # 1. Normalize vertices to AABB origin
    vertices = vertices - aabb[0].reshape(1, 3)

    # 2. Prepare grid parameters
    grid_size = np.array(grid_size, dtype=np.int32)
    grid_range_arg = [0, 0, 0] + grid_size.tolist()

    # 3. Form triangle buffer and call intersection kernel
    triangles = vertices[faces.astype(np.int64)]
    # Not given in the sources: detailed rasterization and texture sampling logic.
    voxel_indices_mat, attributes = intersect_occ_kernel(triangles, grid_range_arg)

    # 4. Sort and align attributes
    # Serialize voxel indices into a unique sequence ID
    Nx, Ny, Nz = voxel_indices_mat.shape[1:]
    vid_mat = voxel_indices_mat[:, 0] + voxel_indices_mat[:, 1] * Nx + voxel_indices_mat[:, 2] * Nx * Ny
    
    # Compute sorting permutation
    mapping_mat = np.argsort(vid_mat)
    
    # Apply mapping to all attribute tensors
    attributes = {k: v[mapping_mat] for k, v in attributes.items()}

    return voxel_indices_mat[mapping_mat], attributes
```

**Edge Cases and Pitfalls**
*   **Precision**: Ensure `voxel_size` metadata is kept on the CPU to avoid implicit CUDA synchronization delays if using GPU-accelerated intersection kernels [S1, unofficial].
*   **Alignment**: Failure to sort the attributes according to the voxel indices will result in mismatched material properties (e.g., color mapped to the wrong spatial location) [S1, unofficial].

## Subtopics

### [Transparent Illustration via Voxelization](4782-transparent-illustration-via-voxelization.md)
Extends this method to store multivalued data (normals, texture coordinates) for semi-transparent rendering of deformable models.

### [Trimesh Mesh Voxelization & Texture Color Mapping](6284-trimesh-mesh-voxelization-texture-color-mapping.md)
Uses per-triangle memory ranges and parallel stream compaction to build sparse voxel structures with texture mapping, avoiding atomic contention.

### [Surface-aligned Texture Field (TexF)](10067-surface-aligned-texture-field-texf.md)
Associates texture attributes with voxels in a surface-aligned 3D field, preserving spatial locality without UV parameterization.

### [Fire Profile Texture Mapping](15057-fire-profile-texture-mapping.md)
Applies this concept to generate cylindrical volumetric fire from 2D profiles, using radial symmetry rather than general surface mapping.

## Operating characteristics
*   **Time Complexity**: Not given in the sources [S1, unofficial].
*   **Memory Complexity**: Not given in the sources [S1, unofficial].
*   **Strengths**: Not given in the sources [S1, unofficial].
*   **Limitations**: Not given in the sources [S1, unofficial].
*   **When to Use**: Not given in the sources [S1, unofficial].
*   **When Not to Use**: Not given in the sources [S1, unofficial].

## Background
Not given in the sources [S1, unofficial].

## Sources
[S1] quantaji/o-voxel-gpu, https://github.com/quantaji/o-voxel-gpu, fetched 2026-10-29 (unofficial)
