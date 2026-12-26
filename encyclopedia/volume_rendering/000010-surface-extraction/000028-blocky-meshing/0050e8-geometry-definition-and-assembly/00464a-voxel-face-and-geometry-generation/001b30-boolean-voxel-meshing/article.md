# Boolean Voxel Meshing

Also called: Blocky Mesh, VoxelGrid to Mesh, VoxelGrid To Mesh Hull, VoxelGrid Mesh Hull Generation

## Overview
Boolean Voxel Meshing converts a 3D boolean occupancy grid into a triangular mesh by generating geometry for every occupied voxel [S1, S3, unofficial]. It solves the problem of creating a blocky, voxel-based representation of binary data, producing a "Minecraft-like" appearance [S4, unofficial]. Unlike interpolation-based methods like Marching Cubes, it outputs axis-aligned cube meshes directly, preserving the discrete nature of the input [S4, unofficial]. Builds on [Voxel Face and Geometry Generation](11724-voxel-face-and-geometry-generation.md). The naive implementation generates all 12 triangles for every occupied voxel without culling internal faces, resulting in redundant geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D boolean voxel grid (occupancy field) representing occupied (`true`) and empty (`false`) space [S1, S3, unofficial].
*   **Output:** A list of vertex positions and triangle indices representing the mesh [S1, S3, unofficial].

**Data Structures:**
*   **Voxel Grid:** Stored as a 3D array of booleans. In C++, this is often implemented as a dynamically allocated 3D array of pointers (`bool *** data`) or a flattened 1D array accessed via index mapping $i \cdot W \cdot H + j \cdot H + k$ [S1, S3, unofficial].
*   **Vertex Buffer:** A list of 3D coordinates (e.g., `std::vector<std::array<GLfloat, 3>>`) [S1, unofficial].
*   **Index Buffer:** A list of integer indices (e.g., `std::vector<std::array<GLuint, 3>>`) [S1, unofficial].

**Steps:**
1.  **Iterate Grid:** Loop through all voxel coordinates $(i, j, k)$ within the grid dimensions [S3, unofficial].
2.  **Check Occupancy:** If the voxel at $(i, j, k)$ is occupied (`true`):
    a.  **Generate Vertices:** Add 8 vertices to the vertex buffer representing the corners of the unit cube [S1, unofficial]. The world coordinates are calculated by scaling the grid indices by a width factor $dWidth$ [S1, unofficial]. Alternatively, vertex coordinates can be computed using bit masks relative to the voxel center and grid step $s$:
        $$v_x = x_{coord} + \frac{s}{2} \cdot ((v \ \& \ 4) ? 1 : -1)$$
        $$v_y = y_{coord} + \frac{s}{2} \cdot ((v \ \& \ 2) ? 1 : -1)$$
        $$v_z = z_{coord} + \frac{s}{2} \cdot ((v \ \& \ 1) ? 1 : -1)$$
        where $v \in [0,7]$ is the vertex index [S3, unofficial].
    b.  **Generate Indices:** Add 12 triangle indices to the index buffer. These indices reference the 8 newly added vertices (local indices 0–7) [S1, S3, unofficial]. Each occupied voxel generates 8 vertices and 12 triangles (2 per face) [S1, S3, unofficial].
3.  **Upload to GPU:** Create Vertex Array Objects (VAO) and Vertex Buffer Objects (VBO) for vertices and indices, then bind and upload the data using `glBufferData` [S1, unofficial].
4.  **Draw:** Render using `glDrawElements` with `GL_TRIANGLES` [S1, unofficial].

**Parameters:**
*   **dWidth (float):** Scaling factor to convert voxel grid coordinates to world space [S1, unofficial].
*   **desiredStep (float):** Target voxel edge length, used to compute optimal grid dimensions (e.g., 0.2f) [S3, unofficial].
*   **Fake Shadow (bool):** If true, applies a fake shadow to the mesh using a fixed light direction `(-0.495633, 0.142501, 0.856762)` and colors (White/Black) for visualization [S6, unofficial].
*   **color (RGBA array):** Mesh color specification [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Redundant Geometry:** The naive approach draws 12 triangles for every voxel regardless of adjacency, creating significant redundancy for internal faces [S1, unofficial]. It is better to check for adjacent occupied voxels and remove shared faces [S1, unofficial].
*   **T-Junctions:** Pruning shared faces can leave unconnected vertices (T-junctions), which may cause visible discontinuities or prevent mesh transformation algorithms like Catmull-Clark smoothing [S7, unofficial].
*   **Non-Procedural Indexing:** Cube faces are hardcoded, requiring manual indexing for all 12 triangles per cube [S3, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_boolean_voxel_mesh(voxel_grid, d_width):
    """
    Generates a naive blocky mesh from a 3D boolean voxel grid.
    Does not cull internal faces.
    
    Args:
        voxel_grid: 3D list or array of booleans (occupied=True).
        d_width: Scaling factor for world coordinates.
        
    Returns:
        vertices: List of (x, y, z) tuples.
        indices: List of (i, j, k) tuples.
    """
    vertices = []
    indices = []
    
    dim_x = len(voxel_grid)
    dim_y = len(voxel_grid[0])
    dim_z = len(voxel_grid[0][0])
    
    # Base vertices relative to (0,0,0)
    base_verts = [
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
        (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)
    ]
    
    # 12 triangles (2 per face) with consistent CCW winding for outward normals
    base_tris = [
        (0, 1, 3), (0, 3, 2), # -Y (Bottom)
        (4, 6, 7), (4, 7, 5), # +Y (Top)
        (0, 2, 3), (0, 3, 1), # -Z (Front)
        (4, 5, 7), (4, 7, 6), # +Z (Back)
        (0, 4, 6), (0, 6, 2), # -X (Left)
        (1, 3, 7), (1, 7, 5)  # +X (Right)
    ]

    for x in range(dim_x):
        for y in range(dim_y):
            for z in range(dim_z):
                if voxel_grid[x][y][z]:
                    offset_x = x * d_width
                    offset_y = y * d_width
                    offset_z = z * d_width
                    
                    start_idx = len(vertices)
                    for vx, vy, vz in base_verts:
                        vertices.append((
                            offset_x + vx * d_width,
                            offset_y + vy * d_width,
                            offset_z + vz * d_width
                        ))
                    
                    for tri in base_tris:
                        indices.append((
                            start_idx + tri[0],
                            start_idx + tri[1],
                            start_idx + tri[2]
                        ))
                        
    return vertices, indices
```

## Subtopics

### [Voxel Occupancy Boundary Detection](1011-voxel-occupancy-boundary-detection.md)
Identifies voxels in a 3D occupancy grid that lie on the interface between occupied and unoccupied space, producing a boundary mask for downstream geometry assembly. It differs from its siblings by explicitly computing boundary status via local neighborhood checks rather than traversing octrees or greedily merging triangles. Choose when a precise boundary mask is needed for downstream assembly.

### [Octree Traversal for Surface Extraction](2113-octree-traversal-for-surface-extraction.md)
Extracts a triangular mesh from a boolean voxel occupancy grid by recursively traversing an octree structure and generating geometry for leaf nodes. It differs from interpolation-based methods like Marching Cubes by outputting axis-aligned cube meshes directly from octree leaves, resulting in simpler but blocky geometry unless voxel resolution is high. Choose when working with hierarchical data structures.

### [VoxelGrid Mesh Generation](2714-voxelgrid-mesh-generation.md)
Constructs a combined triangle mesh from a list of voxel linear IDs by transforming a base voxel mesh and adjusting triangle indices to maintain connectivity. It generates a triangle mesh from a set of voxels in a VoxelGrid that satisfy a specific condition or are identified by a list of IDs, transforming a base cell mesh into world space for each selected voxel. Choose when processing sparse or ID-listed voxel sets.

### [Voxel Grid to Triangle Mesh Conversion](6291-voxel-grid-to-triangle-mesh-conversion.md)
Extracts a triangular mesh that represents the exact volume of a discrete voxel grid by generating triangles only for the exposed faces of surface voxels. It solves the problem of creating a watertight mesh from voxel data without the interpolation artifacts of methods like Marching Cubes, ensuring that every edge in the resulting mesh connects exactly two faces. Choose when a watertight blocky mesh is required.

### [Blocky Surface Extraction](6418-blocky-surface-extraction.md)
Generates a voxel-aligned triangle mesh by iterating over voxels inside the isosurface and adding faces to the exterior boundary where adjacent voxels are outside the shape. Choose when extracting surfaces from isosurfaces within a voxel volume.

### [VoxelBodyMeshing](6947-voxelbodymeshing.md)
A blocky surface extraction method that converts a boolean voxel occupancy grid into a triangular mesh by processing sub-chunks of a `VoxelBody`. It builds on Boolean Voxel Meshing by handling the meshing of individual chunks in a multi-threaded worker loop, supporting both hard-edged (face-merging) and smooth (Marching Cubes) modes. Choose when integrating with `VoxelEngine` architecture or requiring multi-threaded chunk processing.

### [Voxels Grid to Compressed Mesh Conversion](8742-voxels-grid-to-compressed-mesh-conversion.md)
Converts a boolean voxel occupancy grid into a compressed triangular mesh by detecting faces and vertices at voxel boundaries and sharing them across adjacent voxels to reduce redundancy. It differs from Voxel Grid to Triangle Mesh Conversion by explicitly optimizing for vertex and face sharing to produce a compressed representation. Choose when memory efficiency and reduced vertex duplication are priorities.

### [Surface Nets Mesh Generation](11602-surface-nets-mesh-generation.md)
Generates a smooth triangle mesh from a binary density field or Signed Distance Field (SDF) by computing vertex positions at voxel centers based on local gradients, producing significantly fewer vertices and smoother geometry than blocky voxel-based methods. Choose when smooth surfaces are required instead of blocky geometry.

### [Greedy Triangle Meshing](15263-greedy-triangle-meshing.md)
A voxel mesher that generates optimized triangle meshes from voxel data, specifically designed for BabylonJS integration. It reduces vertex and index counts by merging adjacent coplanar faces before triangulation [G]. Choose when maximizing face area and reducing draw calls is necessary.

### [Collision Mesh Generation](19341-collision-mesh-generation.md)
Creates a watertight triangular mesh from a set of 3D splat points by voxelizing the input, enclosing the occupied voxels with vertical walls and a ceiling, and extracting the surface. Choose when generating closed meshes specifically for physics collision detection.

### [Hybrid Blocky-Smooth Voxel Meshing](22280-hybrid-blocky-smooth-voxel-meshing.md)
Generates a triangular mesh from binary voxel data by preserving sharp, 90-degree blocky features in specific regions while smoothing others, using separate meshing passes for different material types. Choose when a scene requires mixed sharp and smooth geometry without combinatorial case tables.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of occupied voxels, as each voxel generates a constant number of vertices and triangles [S1, S3, unofficial].
*   **Memory Complexity:** $O(N)$ for vertex and index storage. The naive approach stores 8 vertices and 36 indices (12 triangles) per occupied voxel [S1, S3, unofficial].
*   **Performance:** The naive approach is fast to implement and compute but generates excessive geometry for dense volumes due to unculled internal faces [S1, unofficial]. Culling internal faces reduces geometry count significantly [G].
*   **Strengths:** Simple implementation; preserves exact discrete boundaries; no interpolation artifacts; suitable for blocky aesthetic [S4, unofficial].
*   **Limitations:** High vertex/face count if internal faces are not culled; T-junctions may require post-processing; geometry is not smooth [S1, S7, unofficial].
*   **When to use:** When a blocky, voxel-accurate representation is desired [S4, unofficial].
*   **When not to use:** When vertex sharing or compressed geometry is required [S7, unofficial].

## Background
Boolean Voxel Meshing is used in various tools for exporting voxelized geometry, such as `OBJGeometryData::generateFromVoxelGrid` [S3, unofficial]. The method is demonstrated in tutorials for voxel engine chunk generation [S1, unofficial]. It has been implemented in libraries like `voxel-to-mesh` for WebGL [S7, unofficial]. It serves as the basis for more advanced methods like VoxelBodyMeshing and Greedy Triangle Meshing [G].

## Sources
[S1] VBO Generate Verts for Chunks (Voxel Engine, Cpp), https://stackoverflow.com/questions/23427243/vbo-generate-verts-for-chunks-voxel-engine-cpp, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S3] antonmartynov/OBJ-Solidizer-And-Voxelizer, https://github.com/antonmartynov/OBJ-Solidizer-And-Voxelizer, fetched 2026-10-27 (unofficial)
[S4] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S5] Procedural Generation of Voxel Worlds with Castles, https://researchcommons.waikato.ac.nz/entities/publication/70d98783-1629-43df-9d01-b973ddbb5d75, fetched 2026-10-28 (unofficial)
[S6] voxeltool, https://github.com/arendvw/voxeltools, fetched 2026-10-29 (unofficial)
[S7] voxel-to-mesh | Converts voxel array to webgl mesh data, https://jzwood.github.io/voxel-to-mesh/, fetched 2026-10-30 (unofficial)
