# Naive Voxel Meshing

Also called: Naive Meshing, Classic Voxel Meshing, Naive mesh generation, Naïve Voxel Mesh Generation

## Overview

Naive Voxel Meshing is a brute-force surface extraction technique that generates a mesh by iterating through every voxel in a chunk and creating geometry for all six faces of every solid voxel, without checking for occlusion or adjacency [S7, unofficial]. Unlike its sibling [Face Culling Voxel Meshing](2268-face-culling-voxel-meshing.md), which omits faces shared between adjacent solid voxels, Naive Voxel Meshing emits all six faces regardless of neighbors, resulting in high vertex redundancy and duplicate geometry for internal surfaces [S4, unofficial]. It builds on the shared principles of [Voxel Chunk Meshing with Culling](2523-voxel-chunk-meshing-with-culling.md) but explicitly ignores the culling step [S2, unofficial].

## How it works

**Inputs and Outputs**
*   **Input:** A 3D voxel chunk of dimensions $W \times H \times D$ [G]. The chunk contains material IDs where $0$ represents empty/air and non-zero values represent solid materials [G].
*   **Output:** A list of quads (or triangles), where each quad represents a single unit face ($1 \times 1$) [G]. Each quad is defined by `axis`, `dir`, `slice`, `u`, `v`, and `material` [G].

**Data Structures**
The algorithm typically uses two buffers to accumulate geometry before upload:
1.  **Vertices:** A list of vertex structures. A common layout includes position (3 floats), normal (3 floats), and color/diffuse (3 floats), totaling 9 floats (36 bytes) per vertex [S3, unofficial]. Alternatively, some implementations use a packed vertex format with position (4 components, e.g., x,y,z,material) [S4, unofficial].
2.  **Indices:** A list of integer indices (e.g., `GLuint` or `uint16`) defining the triangles for each quad [S5, unofficial]. A standard quad is split into two triangles using indices `{0, 3, 2, 0, 2, 1}` relative to the quad's four vertices [S6, unofficial].

**Steps**
1.  Initialize an empty vertex buffer and an empty index buffer [S4, unofficial].
2.  Iterate through every voxel coordinate $(x, y, z)$ in the chunk, where $0 \le x < W$, $0 \le y < H$, and $0 \le z < D$ [S6, unofficial].
3.  Retrieve the material ID of the current voxel at $(x, y, z)$ [S6, unofficial].
4.  If the material ID is $0$ (empty), skip to the next voxel [S6, unofficial].
5.  For each of the six axes (X, Y, Z) and both directions ($+1, -1$):
    a.  Calculate the neighbor coordinate $(nx, ny, nz)$ by adding the direction vector to $(x, y, z)$ [G].
    b.  Check boundary conditions. If the neighbor is outside the chunk bounds, apply the `boundary_policy` [G].
        *   If `boundary_policy` is "air", treat the neighbor as empty ($0$) [G].
        *   If `boundary_policy` is "solid", treat the neighbor as solid (non-zero) [G].
    c.  Retrieve the material ID of the neighbor [G].
    d.  **Naive Step:** In strict Naive Voxel Meshing, the neighbor check is often skipped entirely, or the algorithm simply generates the face for *every* solid voxel regardless of the neighbor's state [S2, S7, unofficial]. However, many implementations labeled "Naive" still perform the neighbor check but do not optimize vertex sharing or index buffers, effectively generating duplicate vertices for shared faces if they were to be included [S4, S6, unofficial]. *Note: The purest definition (S2, S7) generates all 6 faces for every solid voxel. The variant (S3, S5, S6) checks neighbors but produces a non-indexed, high-redundancy mesh.* For implementation purposes, the "Naive" distinction primarily refers to the lack of vertex sharing/indexing optimization, even if face culling is applied [S4, unofficial].
    e.  If the face is to be generated (either always, or if the neighbor is empty):
        i.  Determine the local axes $u$ and $v$ for the face's plane:
            $$ u = (\text{axis} + 1) \pmod 3 $$
            $$ v = (\text{axis} + 2) \pmod 3 $$
        ii. Define the four vertices of the quad. For a face with normal `axis` at `dir`, the vertices are typically defined relative to the voxel's integer coordinates. For example, for the Right face (axis=0, dir=1) at voxel $(x,y,z)$, vertices might be:
            $$ V_0 = (x+1, y, z) $$
            $$ V_1 = (x+1, y, z+1) $$
            $$ V_2 = (x+1, y+1, z+1) $$
            $$ V_3 = (x+1, y+1, z) $$
            (Exact vertex ordering depends on winding order requirements, typically counter-clockwise) [S7, unofficial].
        iii. Add the 4 vertices to the vertex buffer [S6, unofficial].
        iv. Add 6 indices to the index buffer to form two triangles from the 4 vertices [S6, unofficial].
6.  Upload the vertex and index buffers to GPU memory (e.g., VBO/IBO) [S4, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def naive_voxel_meshing(chunk, boundary_policy="air"):
    """
    Generates a mesh for a voxel chunk using naive meshing.
    Note: This implementation follows the 'neighbor-checking but no vertex sharing'
    variant often found in tutorials labeled 'Naive', as pure 'all 6 faces' 
    (S2) is a specific subset. The key 'Naive' trait is the lack of index optimization.
    """
    vertices = []
    indices = []
    vertex_count = 0
    
    W, H, D = chunk.dimensions
    
    # Pre-define vertex offsets for a unit cube to simplify coordinate calculation
    # Vertices are ordered to form two triangles: (0,1,2) and (0,2,3)
    # This order ensures correct winding for outward normals depending on axis/dir
    cube_vertex_offsets = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), # Bottom face (y=0)
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)  # Top face (y=1)
    ]
    
    # Face definitions: (axis, dir, vertex_indices_for_quad)
    # axis: 0=X, 1=Y, 2=Z
    # dir: 1=positive, -1=negative
    # vertex_indices: indices into cube_vertex_offsets that form the face
    faces = [
        (0, 1, [5, 6, 2, 1]), # Right (X+)
        (0, -1, [4, 0, 3, 7]), # Left (X-)
        (1, 1, [3, 2, 6, 7]), # Top (Y+)
        (1, -1, [4, 5, 1, 0]), # Bottom (Y-)
        (2, 1, [6, 7, 3, 2]), # Front (Z+)
        (2, -1, [4, 0, 1, 5])  # Back (Z-)
    ]
    
    for z in range(D):
        for y in range(H):
            for x in range(W):
                material = chunk.get(x, y, z)
                
                # Skip empty voxels
                if material == 0:
                    continue
                
                for axis, dir, quad_indices in faces:
                    # Calculate neighbor coordinate
                    nx, ny, nz = x, y, z
                    if axis == 0: nx += dir
                    elif axis == 1: ny += dir
                    else: nz += dir
                    
                    # Check boundary
                    if nx < 0 or nx >= W or ny < 0 or ny >= H or nz < 0 or nz >= D:
                        if boundary_policy == "air":
                            neighbor_material = 0
                        else: # solid
                            neighbor_material = 1
                    else:
                        neighbor_material = chunk.get(nx, ny, nz)
                    
                    # Generate face if neighbor is empty (or always, for pure naive)
                    # Here we follow the common "Naive" implementation that checks neighbors
                    # but does not optimize vertex sharing.
                    if neighbor_material == 0:
                        # Add 4 vertices
                        for idx in quad_indices:
                            vx, vy, vz = cube_vertex_offsets[idx]
                            # Local vertex position relative to voxel
                            lx = x + vx
                            ly = y + vy
                            lz = z + vz
                            
                            # Calculate normal
                            normal = [0.0, 0.0, 0.0]
                            normal[axis] = dir
                            
                            # Add vertex (position, normal, material)
                            vertices.append({
                                'pos': (lx, ly, lz),
                                'norm': normal,
                                'mat': material
                            })
                            indices.append(vertex_count)
                            vertex_count += 1
                            
    return vertices, indices
```

## Subtopics

### [Naive Surface Net](3679-naive-surface-net.md)
A GPU-accelerated variant that averages intersection points on voxel edges to create smoothed feature points before constructing quads, producing a smoother surface than standard voxel extraction.

### [Unindexed Triangle Meshing](10999-unindexed-triangle-meshing.md)
A technique that generates a complete, watertight cube geometry (12 triangles) for every active voxel, ignoring neighbor relationships entirely and performing no face culling.

## Operating characteristics

*   **Time Complexity:** $O(N)$, where $N$ is the number of voxels in the chunk. The algorithm iterates through each voxel once and performs a constant number of operations (up to 6 face checks) per voxel [S4, unofficial].
*   **Memory Complexity:** $O(F)$, where $F$ is the number of exposed faces. In the worst case (a single solid voxel in an empty chunk), $F = 6$. In a solid chunk, if face culling is applied, $F=0$, but naive meshing without culling still generates $6 \times N$ faces [S2, unofficial].
*   **Performance:** On a solid $32^3$ cube, naive meshing produces 196,608 quads [S2, unofficial]. On a $32^3$ terrain chunk with 17,191 solid voxels, it produces 103,146 quads, 412,584 vertices, and 206,292 triangles [S2, unofficial]. On an Apple M2 Pro, the median generation time for such a chunk is approximately 5.60 ms [S2, unofficial].
*   **Strengths:** Simple to implement; deterministic output; no complex data structures required [S4, unofficial].
*   **Limitations:** High vertex redundancy due to lack of vertex sharing; high polygon count for dense scenes; inefficient for rendering due to excessive draw calls if not batched [S1, S4, unofficial].
*   **When to use:** Small scenes, debugging, or as a baseline for comparison with more optimized algorithms like Greedy Meshing [S1, unofficial].
*   **When not to use:** Large open worlds or scenes with high voxel density where performance is critical [S1, unofficial].

## Background

Naive Voxel Meshing is one of the earliest and most straightforward methods for converting voxel data into a renderable mesh. It is often cited in introductory graphics tutorials and voxel engine demonstrations as the baseline approach before introducing optimizations like face culling or greedy meshing [S1, unofficial]. The method is described in various unofficial sources and code repositories, including presentations on voxel game engines and open-source voxel engine implementations [S1, S3, S4, S5, S6, S7, unofficial].

## Sources

[S1] Presentation on the noa voxel game engine, made and presented in-engine (2015), http://andyhall.github.io/noa-lt/, fetched 2026-10-26 (unofficial)
[S2] m2-md/voxel-greedy-meshing-typescript, https://github.com/m2-md/voxel-greedy-meshing-typescript, fetched 2026-10-26 (unofficial)
[S3] TanTanDev/first_voxel_engine, https://github.com/TanTanDev/first_voxel_engine, fetched 2026-10-26 (unofficial)
[S4] jshrake/lexov, https://github.com/jshrake/lexov, fetched 2026-10-27 (unofficial)
[S5] Justinj68/OM3D_PROJECT, https://github.com/Justinj68/OM3D_PROJECT, fetched 2026-10-27 (unofficial)
[S6] MrAlvaroRamirez/Unity-SurfaceNet-VoxelTerrain, https://github.com/MrAlvaroRamirez/Unity-SurfaceNet-VoxelTerrain, fetched 2026-10-27 (unofficial)
[S7] GitHub - nicolas-goyon/Voxel-Mesh-Optimization-Library, https://github.com/nicolas-goyon/Voxel-Mesh-Optimization-Library, fetched 2026-10-29 (unofficial)
