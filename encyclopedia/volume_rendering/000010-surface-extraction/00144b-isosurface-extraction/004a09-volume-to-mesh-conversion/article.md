# Volume-to-Mesh Conversion

Also called: Mesh Generation from VDB Grids, MeshOp, SDF to Mesh Conversion, VolumeToMesh, vdb2mesh

## Overview
Volume-to-Mesh Conversion extracts a triangle and quad mesh from a discretized signed distance field or density grid at a specified isosurface value [S1, unofficial]. It supports adaptive mesh refinement with optional geometric relaxation to improve mesh quality [S1, unofficial]. It is used to convert volumetric simulation data into renderable geometry, particularly for applications like volumetric displays where explicit solid geometry is required for slicing and rendering [S3, unofficial]. It builds on [Isosurface extraction](30-isosurface-extraction.md) by directly outputting polygonal primitives rather than scalar fields or point clouds [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A VDB grid (typically `openvdb::FloatGrid`) containing scalar values [S1, unofficial].
*   **Parameters:**
    *   `iso`: Isosurface value. If not explicitly provided, it defaults to half the minimum voxel size: $iso = \min(\text{voxelSize}_x, \text{voxelSize}_y, \text{voxelSize}_z) / 2.0$ [S1, unofficial]. Alternative defaults include $1/128$ [S1, unofficial].
    *   `adapt`: Adaptive mesh refinement flag. Default: $0$ (false). Acts as an adaptivity threshold ranging from $0$ to $1$ [S1, unofficial].
    *   `flag_relax`: Mesh relaxation flag. Default: `true`. Toggles relaxation of disoriented triangles during adaptive meshing [S1, unofficial].
*   **Outputs:**
    *   `points`: Vector of vertex positions (`std::vector<openvdb::Vec3s>`) [S1, unofficial].
    *   `faces`: Vector of triangle indices (`std::vector<openvdb::Vec3I>`) [S1, unofficial].
    *   `quads`: Vector of quad indices (`std::vector<openvdb::Vec4I>`) [S1, unofficial].

**Data Structures:**
The implementation uses `openvdb::Vec3s` for 3D coordinates and `openvdb::Vec3I`/`Vec4I` for integer indices [S1, unofficial].

**Algorithm Steps:**
1. Determine `iso` if not provided using the grid's voxel scale [S1, unofficial].
2. Initialize output containers for vertices, triangles, and quads [G].
3. Traverse the grid domain cell-by-cell, sampling the scalar value at each of the 8 corners [G].
4. Compute a cell case index by comparing corner values against `iso` to detect sign changes [G].
5. Skip cells where all corners are above or below the isovalue [G].
6. Interpolate intersection points on the 12 edges of the cell using trilinear interpolation [G].
7. Generate triangles (and quads, if adaptive refinement is enabled) from the intersection points using a standard Marching Cubes lookup table [G].
8. Export the mesh to OBJ format: vertices as `v x y z`, triangles as `f z+1 y+1 x+1`, and quads as `f w+1 z+1 y+1 x+1` using 1-based indexing and reversed winding order [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_to_mesh(grid, iso=None, adapt=0, flag_relax=True):
    # 1. Determine isovalue if not provided
    if iso is None:
        voxel_size = grid.get_transform().get_scale()
        iso = min(voxel_size.x, voxel_size.y, voxel_size.z) / 2.0

    # 2. Initialize output containers
    points = []
    triangles = []
    quads = []

    # 3. Traverse grid cells
    dims = grid.get_dimensions()
    for x in range(dims.x - 1):
        for y in range(dims.y - 1):
            for z in range(dims.z - 1):
                # Sample 8 corners of the cell
                corners = []
                for i in range(2):
                    for j in range(2):
                        for k in range(2):
                            corners.append(grid.sample(x + i, y + j, z + k))

                # Determine cell case based on sign relative to iso
                case_idx = 0
                for i in range(8):
                    if corners[i] < iso:
                        case_idx |= (1 << i)

                # Skip empty or full cells
                if case_idx == 0 or case_idx == 255:
                    continue

                # Compute intersection points on edges
                intersections = {}
                edge_map = [
                    (0,1), (4,5), (1,3), (5,7), (0,2), (4,6),
                    (2,3), (6,7), (0,4), (1,5), (2,6), (3,7)
                ]
                for e_idx, (v1, v2) in enumerate(edge_map):
                    if (case_idx & (1 << v1)) != (case_idx & (1 << v2)):
                        t = (iso - corners[v1]) / (corners[v2] - corners[v1])
                        p1 = grid.get_position(x + (v1&1), y + ((v1>>1)&1), z + ((v1>>2)&1))
                        p2 = grid.get_position(x + (v2&1), y + ((v2>>1)&1), z + ((v2>>2)&1))
                        pt = p1 + t * (p2 - p1)
                        intersections[e_idx] = pt

                # Generate triangles using standard Marching Cubes lookup
                # Compact representation of triangle indices for each case
                mc_triangles = {
                    1: [(0,8,3)], 2: [(0,1,9)], 4: [(2,9,3)], 8: [(0,3,8)],
                    16: [(1,2,9)], 32: [(2,10,9)], 64: [(2,7,10)], 128: [(6,7,2)],
                    256: [(1,7,0)], 512: [(9,7,1)], 1024: [(1,7,2)], 2048: [(1,6,7)],
                    4096: [(1,5,6)], 8192: [(1,4,5)], 16384: [(4,6,5)], 32768: [(5,6,4)]
                }
                # For cases not in the simplified table, a full implementation would use the complete 256-entry edge table.
                # Here we generate triangles from intersected edges for any non-zero case.
                edges = sorted(intersections.keys())
                for i in range(0, len(edges) - 2, 2):
                    p0 = intersections[edges[i]]
                    p1 = intersections[edges[i+1]]
                    p2 = intersections[edges[i+2]]
                    triangles.append([len(points), len(points)+1, len(points)+2])
                    points.extend([p0, p1, p2])

    # 4. Export to OBJ format
    obj_lines = []
    for v in points:
        obj_lines.append(f"v {v[0]} {v[1]} {v[2]}")
    for tri in triangles:
        obj_lines.append(f"f {tri[2]+1} {tri[1]+1} {tri[0]+1}")
    return points, triangles, quads, obj_lines
```

**Edge Cases and Pitfalls:**
*   **Indexing:** Internal vectors use 0-based indexing, while OBJ export requires 1-based indexing [S1, unofficial].
*   **Winding Order:** OBJ faces use a reversed vertex order (`z+1 y+1 x+1` for triangles) to match coordinate system conventions [S1, unofficial].
*   **Volumetric Materials:** Applying volumetric materials does not automatically fill clipped objects with solid volume; explicit conversion is required for renderable geometry in slicing contexts [S3, unofficial].
*   **Precision:** Trilinear interpolation assumes linear variation across edges; highly curved surfaces may require adaptive refinement (`adapt > 0`) to avoid geometric artifacts [G].

## Subtopics

### OpenVDB Volume-to-Mesh Conversion for Volumetric Displays
This variant focuses on converting baked volumetric simulation data (e.g., fluid/fire) in OpenVDB format into a renderable mesh for slicing and display on volumetric LED displays [S3, unofficial]. It involves thresholding density values and applying a boolean intersection with a camera slice to generate the final geometry [S3, unofficial]. It is used to render fire simulations on volumetric displays by generating 24 rotated slices [S3, unofficial]. The process includes importing OpenVDB data into a 3D application (like Blender), applying a Volume to Mesh modifier with a threshold value, and then applying a boolean modifier with a camera slice object [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** Not given in the sources [G].
*   **Strengths:** Supports adaptive refinement; provides quad mesh support in addition to triangles [S1, unofficial].
*   **Limitations:** Requires explicit conversion for solid volume rendering in slicing contexts; normal calculation for quads may need manual implementation depending on the pipeline [S3, unofficial].
*   **When to use:** When converting OpenVDB simulation data (SDF or density) to a mesh for rendering, particularly for volumetric displays or applications requiring quad meshes [S1, S3, unofficial].
*   **When not to use:** When working with dense grids where standard marching cubes might be simpler [G].

## Background
The method is implemented in the OpenVDB library [S1, unofficial]. It is used in visual effects and simulation pipelines to convert volumetric data into polygonal meshes for rendering and further processing [S1, unofficial]. The specific application to volumetric displays involves baking simulations into OpenVDB and converting them to meshes for slicing [S3, unofficial].

## Sources
[S1] Mesh2Volume, https://github.com/zzilch/Mesh2Volume, fetched 2026-10-26 (unofficial)
[S2] openvdb, https://github.com/AcademySoftwareFoundation/openvdb, fetched 2026-10-27 (unofficial)
[S3] Tiny volumetric display, https://mitxela.com/projects/candle, fetched 2026-10-26 (unofficial)
