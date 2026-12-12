# Boolean Voxel Meshing

Also called: Blocky Mesh, VoxelGrid to Mesh, VoxelGrid To Mesh Hull, VoxelGrid Mesh Hull Generation

## Overview
Boolean Voxel Meshing converts a 3D boolean occupancy grid into a triangular mesh by generating geometry for every occupied voxel [S1, S3, unofficial]. It solves the problem of creating a blocky, voxel-based representation of binary data, producing a "Minecraft-like" appearance [S4, unofficial]. Unlike interpolation-based methods like Marching Cubes, it outputs axis-aligned cube meshes directly, preserving the discrete nature of the input [S4, unofficial]. The naive implementation generates all 12 triangles for every occupied voxel without culling internal faces, resulting in redundant geometry [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D boolean voxel grid (occupancy field) representing occupied (`true`) and empty (`false`) space [S1, S3, unofficial].
*   **Output:** A list of vertex positions and triangle indices representing the mesh [S1, S3, unofficial].

**Data Structures:**
*   **Voxel Grid:** Stored as a 3D array of booleans. In C++, this is often implemented as a dynamically allocated 3D array of pointers (`bool *** data`) or a flattened 1D array accessed via index mapping $i \cdot W \cdot H + j \cdot H + k$ [S1, S3, unofficial].
*   **Vertex Buffer:** A list of 3D coordinates (e.g., `std::vector<std::array<GLfloat, 3>>`) [S1, unofficial].
*   **Index Buffer:** A list of integer indices (e.g., `std::vector<std::array<GLuint, 3>>`) [S1, unofficial].

**Steps:**
1.  **Initialize Storage:** Create empty vectors for vertices and indices [S1, unofficial].
2.  **Iterate Grid:** Loop through all voxel coordinates $(i, j, k)$ within the grid dimensions [S1, S3, unofficial].
3.  **Check Occupancy:** If the voxel at $(i, j, k)$ is occupied (`true`):
    a.  **Generate Vertices:** Add 8 vertices to the vertex buffer representing the corners of the unit cube [S1, unofficial]. The world coordinates are calculated by scaling the grid indices by a width factor $dWidth$ [S1, unofficial]. Alternatively, vertex coordinates can be computed using bit masks relative to the voxel center and grid step $s$:
        $$v_x = x_{coord} + \frac{s}{2} \cdot ((v \ \& \ 4) ? 1 : -1)$$
        $$v_y = y_{coord} + \frac{s}{2} \cdot ((v \ \& \ 2) ? 1 : -1)$$
        $$v_z = z_{coord} + \frac{s}{2} \cdot ((v \ \& \ 1) ? 1 : -1)$$
        where $v \in [0,7]$ is the vertex index [S3, unofficial].
    b.  **Generate Indices:** Add 12 triangle indices to the index buffer. These indices reference the 8 newly added vertices (local indices 0–7) [S1, S3, unofficial]. Each occupied voxel generates 8 vertices and 12 triangles (2 per face) [S1, S3, unofficial].
4.  **Upload to GPU:** Create Vertex Array Objects (VAO) and Vertex Buffer Objects (VBO) for vertices and indices, then bind and upload the data using `glBufferData` [S1, unofficial].
5.  **Draw:** Render using `glDrawElements` with `GL_TRIANGLES` [S1, unofficial].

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
        (0, 2, 3), (0, 3, 1), # -Y (Bottom)
        (4, 5, 7), (4, 7, 6), # +Y (Top)
        (0, 1, 3), (0, 3, 2), # -Z (Front)
        (4, 6, 7), (4, 7, 5), # +Z (Back)
        (0, 4, 6), (0, 6, 2), # -X (Left)
        (1, 5, 7), (1, 7, 3)  # +X (Right)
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
Identifies boundary voxels via local neighborhood checks to produce a boundary mask, differing from siblings by explicit boundary computation rather than octree traversal or greedy merging.

### [Octree Traversal for Surface Extraction](2113-octree-traversal-for-surface-extraction.md)
Extracts mesh from octree leaves, handling hierarchical data structures rather than flat grids, resulting in simpler but blocky geometry.

### [VoxelGrid Mesh Generation](2714-voxelgrid-mesh-generation.md)
Constructs a combined mesh from voxel linear IDs, transforming a base cell mesh for each selected voxel without sharing vertices between adjacent voxels.

### [Voxel Grid to Triangle Mesh Conversion](6291-voxel-grid-to-triangle-mesh-conversion.md)
Extracts a watertight triangular mesh for exposed faces, preserving blocky geometry without interpolation artifacts.

### [Blocky Surface Extraction](6418-blocky-surface-extraction.md)
Generates voxel-aligned mesh by adding faces to the exterior boundary where adjacent voxels are outside the shape.

### [VoxelBodyMeshing](6947-voxelbodymeshing.md)
Processes sub-chunks of a `VoxelBody` in a multi-threaded loop, supporting hard-edged and smooth modes within a specific engine architecture.

### [Voxels Grid to Compressed Mesh Conversion](8742-voxels-grid-to-compressed-mesh-conversion.md)
Optimizes for vertex and face sharing to produce a compressed representation, differing from non-indexed sibling methods.

### [Surface Nets Mesh Generation](11602-surface-nets-mesh-generation.md)
Generates a smooth mesh from SDFs by computing vertices at voxel centers, contrasting with the blocky output of this method.

### [Greedy Triangle Meshing](15263-greedy-triangle-meshing.md)
Adds a greedy merging step to maximize face area, reducing vertex and index counts compared to individual quad output.

### [Collision Mesh Generation](19341-collision-mesh-generation.md)
Creates watertight meshes from splat points by enclosing occupied voxels with walls and a ceiling for physics.

### [Hybrid Blocky-Smooth Voxel Meshing](22280-hybrid-blocky-smooth-voxel-meshing.md)
Decouples geometry generation into distinct "smooth" and "blocky" passes to handle mixed material types.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of occupied voxels, as each voxel generates a constant number of vertices and triangles [S1, S3, unofficial].
*   **Memory Complexity:** $O(N)$ for vertex and index storage. The naive approach stores 8 vertices and 36 indices (12 triangles) per occupied voxel [S1, S3, unofficial].
*   **Performance:** The naive approach is fast to implement and compute but generates excessive geometry for dense volumes due to unculled internal faces [S1, unofficial]. Culling internal faces reduces geometry count significantly [G].
*   **Strengths:** Simple implementation; preserves exact discrete boundaries; no interpolation artifacts; suitable for blocky aesthetic [S4, unofficial].
*   **Limitations:** High vertex/face count if internal faces are not culled; T-junctions may require post-processing; geometry is not smooth [S1, S7, unofficial].
*   **When to use:** When a blocky, voxel-accurate representation is desired, or as a base for further optimization (culling, merging) [S4, unofficial].
*   **When not to use:** When smooth surfaces are required (use Surface Nets or Marching Cubes) or when memory efficiency is critical for large dense volumes without culling [S4, unofficial].

## Background
Boolean Voxel Meshing is a fundamental technique in voxel-based rendering, often associated with games like Minecraft [S1, S4, unofficial]. It is used in various tools for exporting voxelized geometry, such as `OBJGeometryData::generateFromVoxelGrid` [S3, unofficial]. The method has been implemented in libraries like `voxel-to-mesh` for WebGL [S7, unofficial], and serves as a foundational approach for voxel engine chunk generation [S1, unofficial]. It serves as the basis for more advanced methods like VoxelBodyMeshing and Greedy Triangle Meshing [G].

## Sources
[S1] VBO Generate Verts for Chunks (Voxel Engine, Cpp), https://stackoverflow.com/questions/23427243/vbo-generate-verts-for-chunks-voxel-engine-cpp, fetched 2026-10-26 (unofficial)
[S2] autonomousvision/differentiable_volumetric_rendering, https://github.com/autonomousvision/differentiable_volumetric_rendering, fetched 2026-10-26 (unofficial)
[S3] antonmartynov/OBJ-Solidizer-And-Voxelizer, https://github.com/antonmartynov/OBJ-Solidizer-And-Voxelizer, fetched 2026-10-27 (unofficial)
[S4] lijiemark/floating-islands-generator, https://github.com/lijiemark/floating-islands-generator, fetched 2026-10-27 (unofficial)
[S5] Procedural Generation of Voxel Worlds with Castles, https://researchcommons.waikato.ac.nz/entities/publication/70d98783-1629-43df-9d01-b973ddbb5d75, fetched 2026-10-28 (unofficial)
[S6] voxeltool, https://github.com/arendvw/voxeltools, fetched 2026-10-29 (unofficial)
[S7] voxel-to-mesh | Converts voxel array to webgl mesh data, https://jzwood.github.io/voxel-to-mesh/, fetched 2026-10-30 (unofficial)
