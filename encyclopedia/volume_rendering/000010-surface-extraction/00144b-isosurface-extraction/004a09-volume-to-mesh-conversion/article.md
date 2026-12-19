# Volume-to-Mesh Conversion

Also called: Mesh Generation from VDB Grids, MeshOp, SDF to Mesh Conversion, VolumeToMesh, vdb2mesh

## Overview
Volume-to-Mesh Conversion extracts a triangle (and optionally quad) mesh from a discretized signed distance field (SDF) or density grid at a specified isosurface value [S1, S2, unofficial]. It supports adaptive mesh refinement with optional geometric relaxation to improve mesh quality [S1, unofficial]. It is used to convert volumetric simulation data into renderable geometry, particularly for applications like volumetric displays where explicit solid geometry is required for slicing and rendering [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A VDB grid (typically `openvdb::FloatGrid` or similar) containing scalar values (SDF or density) [S1, S2, unofficial].
*   **Parameters:**
    *   `iso`: Isosurface value. If not explicitly provided, it defaults to half the minimum voxel size: $iso = \min(\text{voxelSize}_x, \text{voxelSize}_y, \text{voxelSize}_z) / 2.0$ [S1, unofficial]. Alternative defaults include $1/128$ [S1, unofficial], $0.0$ for level sets, or $0.01$ for other grids [S2, unofficial].
    *   `adapt`: Adaptive mesh refinement flag. Default: $0$ (false). Acts as an adaptivity threshold ranging from $0$ to $1$ [S1, unofficial].
    *   `flag_relax`: Mesh relaxation flag. Default: `true`. Toggles relaxation of disoriented triangles during adaptive meshing [S1, unofficial].
*   **Outputs:**
    *   `points`: Vector of vertex positions (`std::vector<openvdb::Vec3s>`) [S1, unofficial].
    *   `faces`: Vector of triangle indices (`std::vector<openvdb::Vec3I>`) [S1, unofficial].
    *   `quads`: Vector of quad indices (`std::vector<openvdb::Vec4I>`) [S1, unofficial].

**Data Structures:**
The implementation uses `openvdb::Vec3s` for 3D coordinates and `openvdb::Vec3I`/`Vec4I` for integer indices [S1, unofficial].

**Algorithm Steps:**
1.  Determine `iso` if not provided using the grid's voxel scale [S1, unofficial].
2.  Initialize the mesher with the specified threshold ($0.0$ for level sets, $0.01$ for others) [S2, unofficial].
3.  Run the mesher on the input grid [S2, unofficial].
4.  Extract point positions from `pointList()` into a float array; each point is stored as `Vec3s` [S2, unofficial].
5.  Iterate over `polygonPoolList` to collect quad vertex indices [S2, unofficial].
6.  Calculate normals for each quad: $e_1 = P_1 - P_0$, $e_2 = P_2 - P_1$, $n = e_1 \times e_2$ [S2, unofficial].
7.  Normalize $n$ only if $|n| > 1.0 \times 10^{-7}$ [S2, unofficial].
8.  Assign the negated normal to all $4$ vertices of the quad [S2, unofficial].
9.  Generate GPU buffers for vertices, normals, and indices [S2, unofficial].
10. Write OBJ file: vertices as `v x y z`, triangles as `f z+1 y+1 x+1`, quads as `f w+1 z+1 y+1 x+1` (1-based indexing, reversed order) [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_to_mesh(grid, iso=None, adapt=False, relax=True):
    # 1. Determine isovalue if not provided
    if iso is None:
        voxel_size = grid.get_transform().get_scale()
        iso = min(voxel_size.x, voxel_size.y, voxel_size.z) / 2.0

    # 2. Initialize mesher with threshold (0.0 for level sets, 0.01 for others) [S2, unofficial]
    mesher = VolumeToMesh(grid, threshold=iso)

    # 3. Run the mesher on the grid [S2, unofficial]
    mesher.run()

    # 4. Extract point positions from pointList() into a float array [S2, unofficial]
    points = [p.to_float_array() for p in mesher.point_list()]

    # 5. Extract quad indices from polygonPoolList [S2, unofficial]
    quad_indices = []
    for quad in mesher.polygon_pool_list():
        quad_indices.append(quad.vertex_indices)

    # 6-8. Calculate and assign normals for quads [S2, unofficial]
    normals = []
    for idx in quad_indices:
        P0, P1, P2 = points[idx[0]], points[idx[1]], points[idx[2]]
        e1 = [P1[i] - P0[i] for i in range(3)]
        e2 = [P2[i] - P1[i] for i in range(3)]
        normal = [e1[1]*e2[2] - e1[2]*e2[1],
                  e1[2]*e2[0] - e1[0]*e2[2],
                  e1[0]*e2[1] - e1[1]*e2[0]]
        length = (normal[0]**2 + normal[1]**2 + normal[2]**2)**0.5
        if length > 1.0e-7:
            normal = [n / length for n in normal]
        # Negate before storage [S2, unofficial]
        normal = [-n for n in normal]
        normals.append(normal)

    # 9. Generate GPU buffers (conceptual step per source [S2, unofficial])
    # vertex_buffer = gen_vertex_buffer(points)
    # normal_buffer = gen_normal_buffer(normals)
    # index_buffer = gen_index_buffer(quad_indices, GL_QUADS)

    return points, quad_indices, normals

def write_obj(filename, points, triangles, quads):
    with open(filename, 'w') as f:
        # Write vertices [S1, unofficial]
        for v in points:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        # Write triangles: 1-based indexing, reversed order [S1, unofficial]
        for tri in triangles:
            f.write(f"f {tri[2]+1} {tri[1]+1} {tri[0]+1}\n")
        # Write quads: 1-based indexing, reversed order [S1, unofficial]
        for q in quads:
            f.write(f"f {q[3]+1} {q[2]+1} {q[1]+1} {q[0]+1}\n")
```

**Edge Cases and Pitfalls:**
*   **Precision:** Normal normalization must check for length $> 1.0 \times 10^{-7}$ to avoid division by zero [S2, unofficial].
*   **Indexing:** OBJ files use 1-based indexing, while internal vectors are 0-based [S1, unofficial].
*   **Winding Order:** The source specifies a reversed order for OBJ output (`f z+1 y+1 x+1` for triangles), which corrects for coordinate system differences or winding direction [S1, unofficial].
*   **Volumetric Materials:** Applying volumetric materials to objects does not automatically fill clipped objects with solid volume; explicit Volume-to-Mesh conversion is required for renderable geometry in slicing contexts [S3, unofficial].

## Subtopics

### OpenVDB Volume-to-Mesh Conversion for Volumetric Displays
This variant focuses on converting baked volumetric simulation data (e.g., fluid/fire) in OpenVDB format into a renderable mesh for slicing and display on volumetric LED displays [S3, unofficial]. It involves thresholding density values and applying a boolean intersection with a camera slice to generate the final geometry [S3, unofficial]. It is used to render fire simulations on volumetric displays by generating 24 rotated slices [S3, unofficial]. The process includes importing OpenVDB data into a 3D application (like Blender), applying a Volume to Mesh modifier with a threshold value, and then applying a boolean modifier with a camera slice object [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The conversion is part of the OpenVDB library, which is optimized for sparse data structures [S2, unofficial]. The adaptive meshing option (`adapt`) may increase computation time but reduces mesh size and improves quality [S1, unofficial].
*   **Strengths:** Handles sparse VDB grids efficiently; supports adaptive refinement; provides quad mesh support in addition to triangles [S1, S2, unofficial].
*   **Limitations:** Requires explicit conversion for solid volume rendering in slicing contexts; normal calculation for quads may need manual implementation depending on the pipeline [S2, S3, unofficial].
*   **When to use:** When converting OpenVDB simulation data (SDF or density) to a mesh for rendering, particularly for volumetric displays or applications requiring quad meshes [S1, S3, unofficial].
*   **When not to use:** When working with dense grids where standard marching cubes might be simpler; when real-time performance is critical and adaptive meshing is too slow (though specific timings are not provided) [S1, unofficial].

## Background
The method is implemented in the OpenVDB library [S2, unofficial]. It is used in visual effects and simulation pipelines to convert volumetric data into polygonal meshes for rendering and further processing [S1, unofficial]. The specific application to volumetric displays involves baking simulations into OpenVDB and converting them to meshes for slicing [S3, unofficial].

## Sources
[S1] Mesh2Volume, https://github.com/zzilch/Mesh2Volume, fetched 2026-10-26 (unofficial)
[S2] openvdb, https://github.com/AcademySoftwareFoundation/openvdb, fetched 2026-10-27 (unofficial)
[S3] Tiny volumetric display, https://mitxela.com/projects/candle, fetched 2026-10-26 (unofficial)
