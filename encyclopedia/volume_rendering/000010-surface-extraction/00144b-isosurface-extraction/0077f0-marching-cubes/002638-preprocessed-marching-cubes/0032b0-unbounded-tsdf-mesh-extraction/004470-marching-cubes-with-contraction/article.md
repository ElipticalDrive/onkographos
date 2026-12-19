# Marching Cubes with Contraction

Also called: Implicit to Mesh Conversion, Unbounded TSDF Mesh Extraction with Contraction

## Overview
Marching Cubes with Contraction extracts a triangular mesh from an unbounded Signed Distance Field (SDF) by mapping the infinite physical space into a bounded computational domain, evaluating the SDF on a grid within this domain, and applying the inverse contraction to the resulting vertices [S2, unofficial]. It converts an implicit function defined over a 3D grid into a triangular mesh using the marching cubes algorithm [S1, unofficial]. It differs from standard Marching Cubes by handling unbounded domains via coordinate transformation, and from Unbounded TSDF Mesh Extraction by explicitly separating the contraction logic from the TSDF fusion step, focusing on the mesh extraction phase [S2, unofficial].

## How it works
The method converts an implicit function defined over a 3D grid into a triangular mesh. It processes the volume in chunks to manage memory, evaluates the SDF, runs marching cubes on each chunk, and applies an inverse contraction transformation to the final vertices [S2, unofficial].

### Inputs and Outputs
**Inputs:**
*   `implicit_fn`: An object or function providing `get_distance(point)` which returns the SDF value for a 3D point [S1, S2, unofficial].
*   `resolution`: Integer, total grid resolution. Must be divisible by 512 [S2, unofficial]. Default: 512 [S2, unofficial].
*   `bounding_box_min`: Tuple of 3 floats, minimum coordinates of the bounding box. Default: `(-1.0, -1.0, -1.0)` [S2, unofficial].
*   `bounding_box_max`: Tuple of 3 floats, maximum coordinates of the bounding box. Default: `(1.0, 1.0, 1.0)` [S2, unofficial].
*   `inv_contraction`: Function to apply inverse contraction to vertices. If `None`, no transformation is applied. Default: `None` [S2, unofficial].
*   `max_range`: Float, maximum range for clipping vertices after contraction. Default: `32.0` [S2, unofficial].

**Outputs:**
*   A combined triangular mesh (vertices and faces) representing the isosurface at level 0 (or specified level) [S2, unofficial].

### Data Structures
1.  **Grid Coordinates**: 1D arrays `xs`, `ys`, `zs` generated via linear spacing [S1, unofficial].
2.  **Chunk Coordinates**: For each chunk, `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max` define the spatial bounds [S2, unofficial].
3.  **SDF Tensor**: A pre-allocated tensor of shape `(cropN^3, 1)` or similar, storing distance values for the current chunk [S2, unofficial].
4.  **Mesh List**: A list of `trimesh.Trimesh` objects, one per chunk [S2, unofficial].

### Steps
1.  **Grid Setup**:
    *   Assert `resolution % 512 == 0` [S2, unofficial].
    *   Set `resN = resolution`, `cropN = 512`, `N = resN // cropN` [S2, unofficial].
    *   Calculate `grid_min` and `grid_max` from `bounding_box_min` and `bounding_box_max` [S2, unofficial].
    *   Create coordinate arrays `xs`, `ys`, `zs` using `np.linspace(grid_min, grid_max, N + 1)` [S2, unofficial].

2.  **Chunked SDF Evaluation and Extraction**:
    *   Initialize an empty list `meshes` [S2, unofficial].
    *   Loop over `i` from 0 to `N-1`, `j` from 0 to `N-1`, and `k` from 0 to `N-1`:
        *   Define chunk bounds:
            *   `x_min = xs[i]`, `x_max = xs[i+1]`
            *   `y_min = ys[j]`, `y_max = ys[j+1]`
            *   `z_min = zs[k]`, `z_max = zs[k+1]` [S2, unofficial]
        *   Create 1D coordinate tensors `x`, `y`, `z` using `torch.linspace(x_min, x_max, cropN)`, etc., moved to CUDA [S2, unofficial].
        *   Create a 3D meshgrid from `x`, `y`, `z` with `indexing='ij'` and stack flattened coordinates into `points` tensor of shape `(cropN^3, 3)` on CUDA [S2, unofficial].
        *   **Evaluate SDF**:
            *   Define an inner function that splits `points` into batches of size `256^3` [S2, unofficial].
            *   For each batch, call `implicit_fn.get_distance(batch_points)` to get `pts_sdf` [S2, unofficial].
            *   Concatenate results to form the SDF values for the chunk [S2, unofficial].
        *   **Marching Cubes Check**:
            *   Reshape `pts_sdf` to `(cropN, cropN, cropN)` [S2, unofficial].
            *   Check if the level (typically 0) is crossed: if `min(z) <= level` AND `max(z) >= level` (where `z` is the SDF grid) [S2, unofficial].
            *   If crossed, call `measure.marching_cubes` on the SDF grid with `level` and `spacing` calculated from chunk dimensions `(x_max-x_min)/(cropN-1)`, etc. [S2, unofficial].
            *   Translate vertices by adding `[x_min, y_min, z_min]` [S2, unofficial].
            *   Create a `trimesh.Trimesh` object and append to `meshes` [S2, unofficial].
            *   *Pitfall*: If SDF values are entirely above or below the level, no mesh is generated for that chunk, potentially leaving holes [S2, unofficial].

3.  **Post-Processing**:
    *   Concatenate all meshes in `meshes` and merge vertices with 6 decimal digits precision [S2, unofficial].
    *   If `inv_contraction` is not `None`:
        *   Convert combined vertices to a CUDA tensor, apply `inv_contraction`, and convert back to numpy [S2, unofficial].
        *   Clip vertices to `[-max_range, max_range]` [S2, unofficial].
    *   Return the combined mesh [S2, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
import trimesh
from skimage import measure

def marching_cubes_with_contraction(
    implicit_fn,
    resolution=512,
    bounding_box_min=(-1.0, -1.0, -1.0),
    bounding_box_max=(1.0, 1.0, 1.0),
    inv_contraction=None,
    max_range=32.0,
    level=0.0
):
    # 1. Grid Setup
    assert resolution % 512 == 0, "Resolution must be divisible by 512"
    resN = resolution
    cropN = 512
    N = resN // cropN
    
    grid_min = np.array(bounding_box_min)
    grid_max = np.array(bounding_box_max)
    
    # Create coordinate arrays for chunk boundaries
    xs = np.linspace(grid_min[0], grid_max[0], N + 1)
    ys = np.linspace(grid_min[1], grid_max[1], N + 1)
    zs = np.linspace(grid_min[2], grid_max[2], N + 1)
    
    meshes = []
    
    # 2. Chunked Processing
    for i in range(N):
        for j in range(N):
            for k in range(N):
                x_min, x_max = xs[i], xs[i+1]
                y_min, y_max = ys[j], ys[j+1]
                z_min, z_max = zs[k], zs[k+1]
                
                # Create coordinate tensors for this chunk
                x = torch.linspace(x_min, x_max, cropN, device='cuda')
                y = torch.linspace(y_min, y_max, cropN, device='cuda')
                z = torch.linspace(z_min, z_max, cropN, device='cuda')
                
                # Create 3D meshgrid and flatten
                xx, yy, zz = torch.meshgrid(x, y, z, indexing='ij')
                points = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
                
                # Evaluate SDF in batches
                batch_size = 256**3
                pts_sdf = []
                for b_start in range(0, points.shape[0], batch_size):
                    b_end = min(b_start + batch_size, points.shape[0])
                    batch_points = points[b_start:b_end]
                    # implicit_fn.get_distance should handle batched input
                    sdf_vals = implicit_fn.get_distance(batch_points)
                    pts_sdf.append(sdf_vals)
                
                pts_sdf = torch.cat(pts_sdf, dim=0).reshape(cropN, cropN, cropN)
                
                # Check if isosurface exists in this chunk
                min_val = pts_sdf.min()
                max_val = pts_sdf.max()
                
                if min_val <= level and max_val >= level:
                    # Calculate spacing for marching cubes
                    dx = (x_max - x_min) / (cropN - 1)
                    dy = (y_max - y_min) / (cropN - 1)
                    dz = (z_max - z_min) / (cropN - 1)
                    
                    # Run marching cubes
                    # Note: skimage.measure.marching_cubes expects numpy array
                    verts, faces, normals, values = measure.marching_cubes(
                        pts_sdf.cpu().numpy(),
                        level=level,
                        spacing=(dx, dy, dz)
                    )
                    
                    # Translate vertices to world coordinates
                    verts += np.array([x_min, y_min, z_min])
                    
                    # Create mesh
                    mesh = trimesh.Trimesh(vertices=verts, faces=faces)
                    meshes.append(mesh)
    
    # 3. Post-Processing
    if not meshes:
        return None
        
    combined_mesh = trimesh.util.concatenate(meshes)
    
    # Apply inverse contraction if provided
    if inv_contraction is not None:
        verts_tensor = torch.tensor(combined_mesh.vertices, device='cuda', dtype=torch.float32)
        # Apply inverse contraction (assumed to be a function mapping CUDA tensor to CUDA tensor)
        contracted_verts = inv_contraction(verts_tensor)
        combined_mesh.vertices = contracted_verts.cpu().numpy()
        
        # Clip vertices
        combined_mesh.vertices = np.clip(combined_mesh.vertices, -max_range, max_range)
        
    return combined_mesh
```

### Parameters and Typical Values
*   `resolution`: 512 (must be divisible by 512) [S2, unofficial].
*   `bounding_box_min`: `(-1.0, -1.0, -1.0)` [S2, unofficial].
*   `bounding_box_max`: `(1.0, 1.0, 1.0)` [S2, unofficial].
*   `max_range`: `32.0` [S2, unofficial].
*   `level`: `0.0` (implicit in SDF extraction) [S2, unofficial].

### Edge Cases and Pitfalls
*   **Resolution Constraint**: The resolution must be divisible by 512; otherwise, an assertion error occurs [S2, unofficial].
*   **Holes**: If the SDF values in a chunk are entirely above or entirely below the level, no mesh is generated for that chunk, potentially leaving holes in the final mesh [S2, unofficial].
*   **Precision**: Vertices are merged with 6 decimal digits precision to reduce redundancy [S2, unofficial].
*   **Contraction**: If `inv_contraction` is not provided, vertices remain in the contracted space coordinates [S2, unofficial].

## Subtopics

### SDFGeometryGenerator
A Three.js addon that generates 3D geometry (mesh) from a Signed Distance Field function, as opposed to rendering the SDF shape directly via raymarching [S3, unofficial]. It generates geometry by calling `generator.generate(resolution, shaderCode, bounds)`, where resolution is calculated as `Math.pow(2, settings.res + 2)` and bounds define the spatial extent [S3, unofficial]. It computes vertex normals on the generated geometry and creates a `THREE.Mesh` with a specified material [S3, unofficial]. It was removed from the main three.js repo because it was a too specific module with a dependency to WebGLRenderer, but can still be used in app-specific code [S3, unofficial].

## Operating characteristics
*   **Time Complexity**: Proportional to the number of chunks ($N^3$) times the cost of SDF evaluation and marching cubes per chunk. SDF evaluation is the dominant cost, scaling with the number of points in the grid ($resolution^3$).
*   **Memory Complexity**: $O(resolution^3)$ for the SDF grid if evaluated globally, but reduced to $O(cropN^3)$ per chunk when using chunked evaluation [S2, unofficial].
*   **Measured Performance**: Not given in the sources.
*   **Scaling**: Scales with resolution, but limited by GPU memory due to the chunk size constraint (512^3 points per chunk) [S2, unofficial].
*   **Strengths**: Handles unbounded scenes by contracting space; manages memory usage via chunking [S2, unofficial].
*   **Limitations**: Resolution must be divisible by 512; potential for holes if SDF is not sampled densely enough in contracted space; requires inverse contraction function for correct world-space coordinates [S2, unofficial].
*   **When to use**: When extracting meshes from unbounded SDFs where standard marching cubes would fail due to boundary issues or memory constraints [S2, unofficial].
*   **When not to use**: When the scene is bounded and small enough for standard marching cubes; when high precision is required without chunking artifacts [S2, unofficial].

## Background
The method is part of the Unbounded TSDF Mesh Extraction pipeline, which extracts meshes from unbounded scenes by contracting space, performing adaptive TSDF fusion in the contracted space, and using marching cubes [S2, unofficial]. It is used in neural rendering and implicit surface reconstruction contexts, particularly when dealing with large-scale or unbounded environments [S2, unofficial]. The specific implementation details are derived from unofficial repositories [S1, S2, unofficial] and community discussions [S3, unofficial].

## Sources
[S1] Shreyas120/l3d_assignment3, https://github.com/Shreyas120/l3d_assignment3, fetched 2026-10-26 (unofficial)
[S2] Zhaoyibinn/VGVGGT, https://github.com/Zhaoyibinn/VGVGGT, fetched 2026-10-27 (unofficial)
[S3] How do you integrate Signed Distance Fields (SDF) into a basic three.js scene? - Questions - three.js forum, https://discourse.threejs.org/t/how-do-you-integrate-signed-distance-fields-sdf-into-a-basic-three-js-scene/77504, fetched 2026-10-30 (unofficial)
