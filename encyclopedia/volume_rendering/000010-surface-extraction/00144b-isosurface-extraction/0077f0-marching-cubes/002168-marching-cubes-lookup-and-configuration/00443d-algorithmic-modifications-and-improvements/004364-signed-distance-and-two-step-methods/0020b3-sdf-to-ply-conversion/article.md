# SDF to PLY Conversion

Also called: Implicit to Mesh Conversion, Marching Cubes from SDF

## Overview
SDF to PLY Conversion converts a continuous Signed Distance Field (SDF) defined on a 3D grid into a discrete triangle mesh in PLY format using the Marching Cubes algorithm [S2, unofficial]. It differs from its siblings by explicitly handling the transition from implicit function evaluation to explicit polygonal connectivity, whereas [Local Hull-Based Surface Construction](11865-local-hull-based-surface-construction.md) and [Interpolant Induced by Marching Cases](14184-interpolant-induced-by-marching-cases.md) focus on alternative connectivity or interpolation strategies, and [Marching Cubes with Narrow-Band Filtering](3826-marching-cubes-with-narrow-band-filtering.md) focuses on preprocessing the SDF data [S2, unofficial].

## How it works
**Inputs:**
- `grid_size`: Integer resolution of the grid per dimension (default 128) [S2, unofficial].
- `scale`: Spatial extent of the grid, defining the range $[-scale, scale]$ (default 0.5) [S2, unofficial].
- `thresh`: Threshold for the implicit function, typically 0.0 [S2, unofficial].
- `chunk_size`: Number of points to evaluate per chunk to limit memory usage (default 262144) [S2, unofficial].
- `voxel_grid_origin`: 3D vector representing the origin of the voxel grid in world/camera space [S1, unofficial].
- `implicit_fn`: An object or function capable of evaluating the SDF at given 3D coordinates [S2, unofficial].

**Outputs:**
- A PLY file containing vertex positions, normals, and face indices [S1, unofficial].

**Data Structures:**
- **Grid Points:** A tensor of shape $(N, 3)$ where $N = (grid\_size + 1)^3$, containing 3D coordinates [S2, unofficial].
- **SDF Values:** A 3D array of shape $(grid\_size + 1, grid\_size + 1, grid\_size + 1)$ of type float32 [S1, unofficial][S2, unofficial].
- **Vertices:** Structured array with fields 'x', 'y', 'z' of type float32 ('f4') [S1, unofficial].
- **Faces:** Structured array with field 'vertex_indices' of type int32 ('i4') and shape (3,) [S1, unofficial].

**Steps:**
1.  **Grid Generation:** Create a 3D grid of points by sampling `grid_size + 1` points linearly spaced between `-scale` and `scale` for X, Y, and Z axes. Stack them into a grid tensor [S2, unofficial].
2.  **SDF Evaluation:** Evaluate the implicit function on the grid points. To manage memory, process the points in chunks of `chunk_size`. For each chunk, compute the distance and store it in a flat array [S2, unofficial].
3.  **Reshaping:** Reshape the flat SDF array back to 3D grid dimensions: `sdfs = sdfs.view(grid_size + 1, grid_size + 1, grid_size + 1)` [S2, unofficial].
4.  **Marching Cubes:** Run the Marching Cubes algorithm (e.g., `skimage.measure.marching_cubes_lewiner`) on the SDF grid with `level=thresh` (default 0.0) and `spacing=[voxel_size]*3` to extract vertices, faces, normals, and values [S1, unofficial]. The voxel size is calculated as `2 * scale / grid_size` [S1, unofficial].
5.  **Coordinate Transformation:** Transform vertex coordinates from voxel grid space to world/camera space by adding `voxel_grid_origin` to each vertex coordinate [S1, unofficial]. Alternatively, normalize vertices to the range $[-scale, scale]$ using `vertices = (vertices / grid_size - 0.5) * 2 * scale` [S2, unofficial]. Note: Sources [S1, unofficial] and [S2, unofficial] describe slightly different coordinate handling; [S1, unofficial] adds an origin offset, while [S2, unofficial] normalizes based on grid size. Implementers should verify which coordinate system matches their pipeline [S1, unofficial][S2, unofficial].
6.  **PLY Construction:** Create PLY elements for vertices and faces using `plyfile.PlyElement.describe`. Write the PLY data to the output file [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
import torch
from skimage import measure
import plyfile

def sdf_to_ply(implicit_fn, grid_size=128, scale=0.5, thresh=0.0, chunk_size=262144, voxel_grid_origin=np.array([0.0, 0.0, 0.0])):
    # Step 1: Generate grid
    # Create linspace from -scale to scale with grid_size + 1 points
    coords = np.linspace(-scale, scale, grid_size + 1)
    x, y, z = np.meshgrid(coords, coords, coords, indexing='ij')
    grid_points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    
    # Step 2: Evaluate SDF in chunks
    num_points = grid_points.shape[0]
    sdfs_flat = np.zeros(num_points, dtype=np.float32)
    
    for start in range(0, num_points, chunk_size):
        end = min(start + chunk_size, num_points)
        chunk = grid_points[start:end]
        # Evaluate implicit function on chunk
        # Note: implicit_fn.get_distance expects a tensor or array of points
        sdfs_flat[start:end] = implicit_fn.get_distance(chunk)
        
    # Step 3: Reshape to 3D grid
    # skimage.measure.marching_cubes_lewiner expects array in (z, y, x) order
    sdfs_3d = sdfs_flat.reshape(grid_size + 1, grid_size + 1, grid_size + 1).transpose(2, 1, 0)
    
    # Step 4: Marching Cubes
    # Calculate voxel size
    voxel_size = 2.0 * scale / grid_size
    spacing = [voxel_size, voxel_size, voxel_size]
    
    # Extract vertices, faces, normals, values
    # level=thresh
    vertices, faces, normals, values = measure.marching_cubes_lewiner(sdfs_3d, level=thresh, spacing=spacing)
    
    # Step 5: Coordinate Transformation
    # Apply origin offset as per [S1, unofficial]
    vertices += voxel_grid_origin
    
    # Step 6: Construct PLY
    # Create structured array for vertices
    vertices_struct = np.zeros(len(vertices), dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
    vertices_struct['x'] = vertices[:, 0]
    vertices_struct['y'] = vertices[:, 1]
    vertices_struct['z'] = vertices[:, 2]
    
    # Create structured array for faces
    faces_struct = np.zeros(len(faces), dtype=[('vertex_indices', 'i4', (3,))])
    faces_struct['vertex_indices'] = faces
    
    # Create PLY elements
    vertex_element = plyfile.PlyElement.describe(vertices_struct, 'vertex')
    face_element = plyfile.PlyElement.describe(faces_struct, 'face')
    
    # Write to file
    plyfile.PlyData([vertex_element, face_element]).write('output.ply')
    
    return vertices, faces
```

**Parameters:**
- `grid_size`: 128 [S2, unofficial].
- `scale`: 0.5 [S2, unofficial].
- `thresh`: 0 [S2, unofficial].
- `chunk_size`: 262144 [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Memory Usage:** Evaluating the SDF on the entire grid at once can exceed memory limits. Chunking is necessary for large `grid_size` [S2, unofficial].
- **Coordinate Systems:** Discrepancies exist between source implementations regarding coordinate transformation. [S1, unofficial] adds `voxel_grid_origin`, while [S2, unofficial] normalizes vertices [S1, unofficial][S2, unofficial]. Ensure the output coordinates match the expected world space.
- **Voxel Spacing:** The `spacing` parameter in Marching Cubes must match the physical distance between grid points, calculated as `2 * scale / grid_size` [S1, unofficial].
- **Array Orientation:** `skimage.measure.marching_cubes_lewiner` expects the input array to be indexed in `(z, y, x)` order. Failing to transpose the reshaped SDF array will cause axis misalignment and potentially empty extraction results [G].

## Subtopics

### [SDF to Mesh Extraction](8429-sdf-to-mesh-extraction.md)
Converts a continuous SDF into a discrete triangle mesh by extracting its zero-level set. It builds on [SDF to PLY Conversion](2343-sdf-to-ply-conversion.md) by explicitly constructing triangle connectivity via isosurface extraction algorithms rather than outputting unconnected points.

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of grid points, dominated by SDF evaluation and Marching Cubes.
- **Memory Complexity:** $O(N)$ for storing the SDF grid and grid points. Chunking reduces peak memory usage during evaluation [S2, unofficial].
- **Strengths:** Simple pipeline; leverages robust Marching Cubes implementations; produces standard PLY output [S1, unofficial][S2, unofficial].
- **Limitations:** Resolution is limited by `grid_size`; high resolution requires significant memory and compute time [S2, unofficial].
- **When to use:** When a quick mesh extraction from a pre-computed SDF grid is needed.
- **When not to use:** When adaptive resolution or higher precision is required; consider [Two-Step Surface Reconstruction Method](7364-two-step-surface-reconstruction-method.md) or [Local Hull-Based Surface Construction](11865-local-hull-based-surface-construction.md) instead.

## Background
This method is derived from implementations in the `DIST-Renderer` [S1, unofficial] and `Neural_Surfaces` [S2, unofficial] repositories. It represents a standard approach to converting implicit neural representations or grid-based SDFs into explicit mesh formats for rendering or further processing.

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S2] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
