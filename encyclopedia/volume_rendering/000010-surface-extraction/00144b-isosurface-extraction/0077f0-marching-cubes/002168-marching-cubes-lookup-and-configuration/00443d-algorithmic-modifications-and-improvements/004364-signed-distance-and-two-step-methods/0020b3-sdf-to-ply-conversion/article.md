# SDF to PLY Conversion

Also called: Implicit to Mesh Conversion, Marching Cubes from SDF

## Overview
SDF to PLY Conversion converts a discrete Signed Distance Field (SDF) defined on a 3D grid into a polygonal triangle mesh in PLY format using the Marching Cubes algorithm [S2, unofficial]. It builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G].

## How it works
**Inputs:**
- `grid_size`: Integer resolution of the grid (default 128) [S2, unofficial].
- `scale`: Spatial extent of the grid, defining the range $[-scale, scale]$ (default 0.5) [S2, unofficial].
- `thresh`: Isosurface threshold value (default 0.0) [S2, unofficial].
- `chunk_size`: Number of points to evaluate per chunk to limit memory usage (default 262144) [S2, unofficial].
- `voxel_grid_origin`: 3D offset added to vertex coordinates during transformation [S1, unofficial].
- `voxel_size`: Scalar size of a single voxel (used for spacing in Marching Cubes) [S1, unofficial].
- `implicit_fn`: A callable object or function capable of evaluating the SDF at arbitrary 3D coordinates [S2, unofficial].

**Outputs:**
- A PLY file containing vertices and faces [S1, unofficial].
- Vertices: Structured array with fields `x`, `y`, `z` of type `float32` ('f4') [S1, unofficial].
- Faces: Structured array with field `vertex_indices` of type `int32` ('i4') and shape `(3,)` [S1, unofficial].

**Data Structures:**
1. **Grid Tensor**: A 3D grid of points. For dimensions $X, Y, Z$, `grid_size + 1` points are linearly spaced between `-scale` and `scale` [S2, unofficial].
2. **SDF Array**: A flat array of SDF values evaluated at grid points, reshaped to `(grid_size+1, grid_size+1, grid_size+1)` [S2, unofficial].
3. **Mesh Data**: Vertices and faces returned by the Marching Cubes implementation [S1, unofficial].

**Steps:**
1. **Grid Generation**: Create a 3D grid of points using linear spacing. For each axis, generate `grid_size + 1` points from `-scale` to `scale` [S2, unofficial].
2. **SDF Evaluation**: Evaluate the implicit function on the grid points. To manage memory, process points in chunks of `chunk_size` [S2, unofficial]. Reshape the flat SDF array back to 3D grid dimensions: $SDF_{3D} = SDF_{flat}.view(grid\_size+1, grid\_size+1, grid\_size+1)$ [S2, unofficial].
3. **Marching Cubes Extraction**: Run the Marching Cubes algorithm (e.g., `skimage.measure.marching_cubes_lewiner`) on the $SDF_{3D}$ array [S1, unofficial]. Parameters: `level=thresh` (default 0.0), `spacing=[voxel_size, voxel_size, voxel_size]` [S1, unofficial]. Output: Vertices, faces, normals, and values [S1, unofficial].
4. **Coordinate Transformation**: Transform vertex coordinates from voxel grid space to world/camera space by adding `voxel_grid_origin` to each vertex coordinate [S1, unofficial]. Some implementations normalize vertices to the range $[-scale, scale]$ via $V_{norm} = (\frac{V_{voxel}}{grid\_size} - 0.5) \times 2 \times scale$ [S2, unofficial].
5. **PLY Construction**: Create PLY elements for vertices and faces using `plyfile.PlyElement.describe` [S1, unofficial]. Vertices use fields `x`, `y`, `z` as `float32` [S1, unofficial]. Faces use field `vertex_indices` as `int32` with shape `(3,)` [S1, unofficial].
6. **File Write**: Write the PLY data to the output file [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from skimage import measure
import plyfile

def sdf_to_ply(implicit_fn, grid_size=128, scale=0.5, thresh=0.0, 
               chunk_size=262144, voxel_grid_origin=np.array([0.0, 0.0, 0.0]), 
               voxel_size=1.0, output_path="output.ply"):
    # Step 1: Create 3D grid of points
    coords = np.linspace(-scale, scale, grid_size + 1)
    x, y, z = np.meshgrid(coords, coords, coords, indexing='ij')
    grid_points = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    # Step 2: Evaluate SDF in chunks
    n_points = grid_points.shape[0]
    sdf_values = np.zeros(n_points)

    for start in range(0, n_points, chunk_size):
        end = min(start + chunk_size, n_points)
        chunk = grid_points[start:end]
        # Evaluate implicit function; assumes implicit_fn returns a 1D numpy array of SDF values
        sdfs_chunk = implicit_fn(chunk)
        sdf_values[start:end] = sdfs_chunk

    # Reshape to 3D grid
    sdf_grid = sdf_values.reshape(grid_size + 1, grid_size + 1, grid_size + 1)

    # Step 3: Run Marching Cubes
    vertices, faces, normals, values = measure.marching_cubes_lewiner(
        sdf_grid, level=thresh, spacing=(voxel_size, voxel_size, voxel_size)
    )

    # Step 4: Transform vertices to world space
    # [S1, unofficial] adds voxel_grid_origin to each vertex coordinate
    vertices = vertices + voxel_grid_origin

    # Step 5: Construct PLY elements
    vertices_data = np.zeros(vertices.shape[0], dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4')])
    vertices_data['x'] = vertices[:, 0]
    vertices_data['y'] = vertices[:, 1]
    vertices_data['z'] = vertices[:, 2]

    faces_data = np.zeros(faces.shape[0], dtype=[('vertex_indices', 'i4', (3,))])
    faces_data['vertex_indices'] = faces

    # Create PLY elements
    v_element = plyfile.PlyElement.describe(vertices_data, 'vertex')
    f_element = plyfile.PlyElement.describe(faces_data, 'face')

    # Write to file
    plyfile.PlyData([v_element, f_element]).write(output_path)
```

**Parameters with Typical Values:**
- `grid_size`: 128 [S2, unofficial].
- `scale`: 0.5 [S2, unofficial].
- `thresh`: 0.0 [S2, unofficial].
- `chunk_size`: 262144 [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Memory Usage**: Evaluating SDF on a full grid can exceed GPU/CPU memory. Chunking is necessary for large `grid_size` [S2, unofficial].
- **Precision**: Vertex coordinates are `float32`. For high-precision requirements, consider `float64` if the PLY writer supports it, though standard PLY often uses `float` [S1, unofficial].
- **Spacing vs. Origin**: The interaction between `spacing` in Marching Cubes and `voxel_grid_origin` must be consistent. If `spacing` is not 1.0, the resulting vertices are in world units. Adding `voxel_grid_origin` shifts them [S1, unofficial].
- **Degenerate Input**: If the SDF grid has no zero-crossings (entirely positive or negative), Marching Cubes returns empty vertices and faces [G].

## Subtopics

### [SDF to Mesh Extraction](8429-sdf-to-mesh-extraction.md)
Converts a continuous SDF into a discrete triangle mesh by extracting its zero-level set. It builds on this method by explicitly constructing triangle connectivity via isosurface extraction algorithms rather than outputting unconnected points.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**: Not given in the sources.
- **Scaling**: Not given in the sources.
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] B1ueber2y/DIST-Renderer, https://github.com/B1ueber2y/DIST-Renderer, fetched 2026-10-26 (unofficial)
[S2] omkarchittar/Neural_Surfaces, https://github.com/omkarchittar/Neural_Surfaces, fetched 2026-10-26 (unofficial)
