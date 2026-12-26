# Node Mesh Generation

Also called: GetNodeVerticeFace

## Overview
Node Mesh Generation constructs a polygonal mesh from a voxel grid by explicitly generating vertex positions and triangle indices for each voxel cube [S1, unofficial]. It differs from standard Marching Cubes by bypassing isosurface intersection logic and lookup tables, outputting a fixed set of triangular faces per voxel to represent voxel boundaries directly [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel grid defined by an axis-aligned bounding box with minimum corner `kMin` and maximum corner `kMax`, along with grid dimensions `GetWidth()`, `GetHeight()`, and `GetDepth()` [S1, unofficial].
*   **Output:** A vertex list and an index list forming the mesh [S1, unofficial].

**Data Structures:**
*   **Vertices:** A dynamic array of 3D coordinates. Each voxel contributes 8 unique vertices [S1, unofficial].
*   **Indices:** A dynamic array of integers. Each voxel contributes 12 triangular faces (24 triangle indices) [S1, unofficial].
*   **Global Counter:** A static integer `k` initialized to 1, used to generate unique vertex indices across the mesh [S1, unofficial].

**Steps:**
1.  **Initialize Global Counter:** Set `k = 1` [S1, unofficial].
2.  **Iterate Voxels:** For each voxel in the grid:
    a.  **Compute Vertices:** Calculate the 8 corner positions of the current voxel cube using `kMin`, `kMax`, and the grid dimensions, assigning them to local variables `v1` through `v8` [S1, unofficial].
    b.  **Assign Indices:** For each vertex `v_i` (where `i` is 1 to 8), assign the global index `k + i - 1` to the vertex list [S1, unofficial].
    c.  **Generate Faces:** Create 12 triangular faces using the fixed winding order: back (`v1,v2`), bottom (`v3,v4`), right (`v5,v6`), top (`v7,v8`), left (`v9,v10`), front (`v11,v12`) [S1, unofficial].
    d.  **Increment Counter:** After processing all 8 vertices of the voxel, increment `k` by 8 [S1, unofficial].
3.  **Finalize:** Return the accumulated vertex and index lists [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_node_mesh(kMin, kMax, width, height, depth):
    # Self-contained 3D vector definition
    class Vector3:
        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z

    # Static global counter for vertex indexing
    k = 1
    vertices = []
    indices = []

    # Compute voxel dimensions from AABB bounds
    dx = (kMax.x - kMin.x) / width
    dy = (kMax.y - kMin.y) / height
    dz = (kMax.z - kMin.z) / depth

    # Iterate through all voxels in the grid
    for x in range(width):
        for y in range(height):
            for z in range(depth):
                # Compute 8 cube vertices from kMin and kMax using dimensions
                v1 = Vector3(kMin.x + x * dx, kMin.y + y * dy, kMin.z + z * dz)
                v2 = Vector3(kMin.x + (x + 1) * dx, kMin.y + y * dy, kMin.z + z * dz)
                v3 = Vector3(kMin.x + x * dx, kMin.y + (y + 1) * dy, kMin.z + z * dz)
                v4 = Vector3(kMin.x + (x + 1) * dx, kMin.y + (y + 1) * dy, kMin.z + z * dz)
                v5 = Vector3(kMin.x + x * dx, kMin.y + y * dy, kMin.z + (z + 1) * dz)
                v6 = Vector3(kMin.x + (x + 1) * dx, kMin.y + y * dy, kMin.z + (z + 1) * dz)
                v7 = Vector3(kMin.x + x * dx, kMin.y + (y + 1) * dy, kMin.z + (z + 1) * dz)
                v8 = Vector3(kMin.x + (x + 1) * dx, kMin.y + (y + 1) * dy, kMin.z + (z + 1) * dz)

                # Push vertices v1-v8 to global list
                base_index = k
                vertices.extend([v1, v2, v3, v4, v5, v6, v7, v8])

                # Generate 12 triangular faces (6 quads split into triangles)
                # Fixed winding order per source notes: back, bottom, right, top, left, front
                face_triangles = [
                    (0, 1, 3, 0, 3, 2), # Back
                    (0, 1, 5, 0, 5, 4), # Bottom
                    (1, 3, 7, 1, 7, 5), # Right
                    (2, 3, 7, 2, 7, 6), # Top
                    (0, 4, 6, 0, 6, 2), # Left
                    (4, 5, 7, 4, 7, 6)  # Front
                ]
                for t1, t2, t3, t4, t5, t6 in face_triangles:
                    indices.extend([base_index + t1, base_index + t2, base_index + t3,
                                    base_index + t4, base_index + t5, base_index + t6])

                # Increment global counter by 8
                k += 8

    return vertices, indices
```

**Edge Cases and Pitfalls:**
*   **Thread Safety:** The method uses a static global counter `k` for vertex indexing, which is not thread-safe and produces incorrect indices if called concurrently or across multiple independent octrees without resetting `k` [S1, unofficial].

## Subtopics

### Marching Cubes Node Mesh Generation
A script that handles Marching Cubes mesh generation, vertex creation, triangle index creation, material-to-vertex-color encoding, and smooth normal calculation [S2, unofficial].

### [Transvoxel Transition Face Generation](4459-transvoxel-transition-face-generation.md)
A method for creating manifold mesh geometry at the boundary between different levels of detail in a voxel grid, specifically bridging the gap between a coarse LOD and the finest LOD. It differs from standard Marching Cubes by sampling a larger, non-uniform voxel block and computing midpoints to ensure connectivity, addressing the holes that typically arise when merging meshes of varying resolution.

## Operating characteristics
*   **Time Complexity:** $O(V)$, where $V$ is the number of voxels [G].
*   **Memory Complexity:** $O(V)$ for vertices and indices [G].
*   **Strengths:** Deterministic output; no requirement for scalar field interpolation or lookup tables [G].
*   **Limitations:** Generates a high-polygon mesh with redundant geometry; not suitable for isosurface extraction [G].
*   **When to Use:** Voxel-based rendering where the mesh topology is uniform and determined by the grid structure [G].
*   **When Not to Use:** Isosurface extraction; high-performance rendering with large voxel grids [G].

## Background
Node Mesh Generation is a straightforward voxel meshing approach found in voxel-based engines and visualization tools [G]. The implementation relies on a static global counter for vertex indexing to maintain unique indices across the mesh [S1, unofficial].

## Sources
[S1] itsyouyi/Voxelizer, https://github.com/itsyouyi/Voxelizer, fetched 2026-10-27 (unofficial)
[S2] TsokasGit/primitive-voxels-godot, https://github.com/TsokasGit/primitive-voxels-godot, fetched 2026-10-27 (unofficial)
