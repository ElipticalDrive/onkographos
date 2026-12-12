# Naive Voxel Mesh Generation

Also called: Debug BlockMesher, Full Cube Meshing, Naive Mesh Generation, Per-Block Vertex Generation, Voxel Chunk Meshing

## Overview
Naive Voxel Mesh Generation is a brute-force surface extraction algorithm that iterates through every voxel in a chunk, checks its six immediate neighbors, and generates geometry for any exposed faces [S1, S3, unofficial]. Unlike optimized methods that cull internal geometry or merge adjacent faces, this approach explicitly constructs full cube meshes for every solid block, regardless of occlusion [S2, unofficial]. It is primarily used for debugging voxel data structures and SDF correctness, producing "big blocky terrain" that is easy to verify visually [S3, unofficial]. It differs from [Cube Strip Geometry Generation](16045-cube-strip-geometry-generation.md) by emitting individual quads per face rather than optimized strip-based geometry, and from [Voxel Mesh Generation with Adjacency Culling](19348-voxel-mesh-generation-with-adjacency-culling.md) by failing to prevent triangles from connecting across voxel boundaries where neighbors are solid [S1, unofficial].

## How it works
**Inputs:**
- A voxel grid (chunk) of dimensions $N \times N \times N$ (typically $16^3$) [S2, unofficial].
- A data structure storing voxel values (e.g., density, block ID, or occupancy) [S1, S3, unofficial].
- A world offset vector $\vec{O}$ to position the chunk in world space [S1, unofficial].
- A voxel size scalar $s$ (optional, for scaling unit cubes) [S3, unofficial].

**Outputs:**
- A mesh object containing a list of vertices and a list of indices [S2, unofficial].

**Data Structures:**
1.  **Voxel Grid:**
    -   Can be a flat array accessed via linear indexing [S1, unofficial].
    -   Stride shifts for a 3D grid with max depth $D$: $shift_y = 2^{2D}$, $shift_z = 2^D$ [S1, unofficial].
    -   Linear index for $(x, y, z)$: $idx = (y \cdot shift_y) + (z \cdot shift_z) + x$ [S1, unofficial].
    -   Emptiness check: Value equals $T::default()$ (e.g., 0 or air) [S1, unofficial] or density $\le 0$ [S3, unofficial].
2.  **Vertex:**
    -   Fields: `position` (vec3), `normal` (vec3), `color` (vec4), `texture` (vec2) [S2, unofficial].
3.  **ChunkMesh:**
    -   Fields: `vertices` (vector of Vertex), `indices` (vector of GLushort/uint16) [S2, unofficial].
    -   Methods: `addVertex(v)` pushes to vertices and returns index; `addFace(i0, i1, i2)` pushes three indices [S2, unofficial].

**Algorithm Steps:**

1.  **Initialization:**
    -   Create an empty `ChunkMesh` object [S2, unofficial].
    -   If the chunk is a leaf node in a sparse voxel octree (SVO), generate a single cube mesh scaled by chunk size, apply offset $\vec{O}$, and add quads for all six faces [S1, unofficial].
    -   Otherwise, retrieve the flat voxel data array [S1, unofficial].

2.  **Iteration:**
    -   Iterate through all coordinates $(x, y, z)$ where $0 \le x, y, z < CHUNK\_SIZE$ [S2, unofficial].
    -   Calculate the linear index $idx$ if using a flat array [S1, unofficial].

3.  **Occupancy Check:**
    -   Retrieve the voxel value $V$ at $(x, y, z)$ [S2, unofficial].
    -   If $V$ represents air/empty (e.g., $V == T::default()$ or density $< 0$), skip to the next iteration [S1, S3, unofficial].

4.  **Vertex Generation:**
    -   For a solid voxel, generate 8 vertices representing the unit cube corners, scaled by $s$ and translated by the block's world position [S2, S3, unofficial].
    -   World position $\vec{P}_{world} = \vec{O} + (x, y, z) \cdot s$ [S1, S2, unofficial].
    -   The 8 vertices are defined relative to $(0,0,0)$ and $(1,1,1)$ in local space, then transformed [S2, unofficial].
    -   Assign normals, colors, and texture coordinates to each vertex [S2, unofficial].
    -   Add these 8 vertices to `ChunkMesh.vertices` and store their indices $i_0 \dots i_7$ [S2, unofficial].

5.  **Face Exposure Check & Indexing:**
    -   For each of the 6 faces (Top $y+$, Bottom $y-$, Front $z-$, Back $z+$, Right $x+$, Left $x-$), check if the adjacent block is air or out of bounds [S1, S2, unofficial].
    -   **Top ($y+$):** Exposed if $y + 1 \ge CHUNK\_SIZE$ or voxel at $(x, y+1, z)$ is air [S1, unofficial].
    -   **Bottom ($y-$):** Exposed if $y == 0$ or voxel at $(x, y-1, z)$ is air [S1, unofficial].
    -   **Front/Back/Left/Right:** Similar checks for $z$ and $x$ neighbors [S2, unofficial].
    -   If a face is exposed, add two triangles (6 indices) using the pre-generated vertex indices [S2, unofficial].
    -   Example for Top face (using indices from [S2, unofficial]): `addFace(i2, i3, i7)` and `addFace(i2, i7, i6)`.

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def generate_naive_mesh(chunk_size, voxel_data, world_offset, voxel_size=1.0):
    """
    Generates a naive mesh for a voxel chunk.
    
    Args:
        chunk_size (int): Dimension of the chunk (e.g., 16).
        voxel_data (dict or array): Accessor for voxel values. 
                                    Must support get(x, y, z) and check for air/empty.
        world_offset (Vec3): Translation for the chunk in world space.
        voxel_size (float): Scale factor for unit cubes.
        
    Returns:
        ChunkMesh: Object containing vertices and indices.
    """
    vertices = []
    indices = []
    
    # Helper to add vertex and return index
    def add_vertex(pos, normal, color, tex):
        idx = len(vertices)
        vertices.append({'pos': pos, 'normal': normal, 'color': color, 'tex': tex})
        return idx

    # Helper to add triangle
    def add_triangle(i0, i1, i2):
        indices.append(i0)
        indices.append(i1)
        indices.append(i2)

    # Pre-calculate world offset
    offset = world_offset

    for x in range(chunk_size):
        for y in range(chunk_size):
            for z in range(chunk_size):
                # Check if voxel is solid
                # Note: Definition of "solid" varies by source (density < 0 [S3, unofficial] or != air [S2, unofficial])
                if is_air(voxel_data, x, y, z):
                    continue

                # Calculate world position of the block
                block_pos = offset + Vec3(x * voxel_size, y * voxel_size, z * voxel_size)
                
                # Generate 8 vertices for the unit cube scaled by voxel_size
                # Vertices are at (0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1)
                # Mapping from [S2, unofficial] indices:
                # i0: (0,0,1), i1: (1,0,1), i2: (0,1,1), i3: (1,1,1)
                # i4: (0,0,0), i5: (1,0,0), i6: (0,1,0), i7: (1,1,0)
                
                # Note: [S2, unofficial] uses a specific vertex ordering. We replicate it.
                # Normal is assumed to be (0,1,0) for all in [S2, unofficial], though physically incorrect for side faces.
                # Color is (1,1,1,1). Texture is (0,0).
                normal = Vec3(0, 1, 0)
                color = Vec4(1, 1, 1, 1)
                tex = Vec2(0, 0)
                
                verts = [
                    add_vertex(block_pos + Vec3(0, 0, 1) * voxel_size, normal, color, tex), # i0
                    add_vertex(block_pos + Vec3(1, 0, 1) * voxel_size, normal, color, tex), # i1
                    add_vertex(block_pos + Vec3(0, 1, 1) * voxel_size, normal, color, tex), # i2
                    add_vertex(block_pos + Vec3(1, 1, 1) * voxel_size, normal, color, tex), # i3
                    add_vertex(block_pos + Vec3(0, 0, 0) * voxel_size, normal, color, tex), # i4
                    add_vertex(block_pos + Vec3(1, 0, 0) * voxel_size, normal, color, tex), # i5
                    add_vertex(block_pos + Vec3(0, 1, 0) * voxel_size, normal, color, tex), # i6
                    add_vertex(block_pos + Vec3(1, 1, 0) * voxel_size, normal, color, tex), # i7
                ]

                # Check face exposure
                # Top (y+)
                if y + 1 >= chunk_size or is_air(voxel_data, x, y + 1, z):
                    add_triangle(verts[2], verts[3], verts[7])
                    add_triangle(verts[2], verts[7], verts[6])
                
                # Bottom (y-)
                if y - 1 < 0 or is_air(voxel_data, x, y - 1, z):
                    add_triangle(verts[0], verts[4], verts[5])
                    add_triangle(verts[0], verts[5], verts[1])
                
                # Front (z-)
                if z - 1 < 0 or is_air(voxel_data, x, y, z - 1):
                    add_triangle(verts[0], verts[1], verts[2])
                    add_triangle(verts[1], verts[3], verts[2])
                
                # Back (z+)
                if z + 1 >= chunk_size or is_air(voxel_data, x, y, z + 1):
                    add_triangle(verts[4], verts[6], verts[7])
                    add_triangle(verts[4], verts[7], verts[5])
                
                # Right (x+)
                if x + 1 >= chunk_size or is_air(voxel_data, x + 1, y, z):
                    add_triangle(verts[1], verts[7], verts[3])
                    add_triangle(verts[1], verts[5], verts[7])
                
                # Left (x-)
                if x - 1 < 0 or is_air(voxel_data, x - 1, y, z):
                    add_triangle(verts[2], verts[6], verts[4])
                    add_triangle(verts[0], verts[2], verts[4])

    return ChunkMesh(vertices, indices)

def is_air(voxel_data, x, y, z):
    """
    Checks if a voxel is air.
    Implementation depends on data structure:
    - Flat array: check if value == T::default() [S1, unofficial]
    - Density: check if density < 0 [S3, unofficial]
    - Block ID: check if != BLOCK_TYPE_AIR [S2, unofficial]
    """
    # Placeholder for specific data structure logic
    pass
```

**Parameters:**
-   `CHUNK_SIZE`: Typically 16 [S2, unofficial].
-   `MAX_BLOCKS`: $CHUNK\_SIZE^3$ (e.g., 4096), used for buffer allocation sizing [S2, unofficial].
-   `max_depth`: Controls resolution in sparse structures; determines stride shifts [S1, unofficial].
-   `voxelSize`: Scalar for scaling unit cubes [S3, unofficial].
-   `offset`: Vec3 translation for world positioning [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Vertex Overcounting:** Generating 8 vertices for every solid block, even if fully occluded, leads to excessive vertex counts and memory overhead [S2, unofficial].
-   **Memory Reallocation:** Using `std::vector::push_back` without prior `reserve()` causes frequent reallocations, significantly slowing down generation [S2, unofficial].
-   **Boundary Checks:** Failing to check chunk boundaries when accessing neighbors can cause out-of-bounds memory access [S1, S2, unofficial].
-   **Performance:** Mesh generation for one chunk takes approximately 0.36 seconds [S2, unofficial]. Loading 512 chunks can take 189 seconds [S2, unofficial].

## Subtopics

### [Voxel Mesh Generation with Adjacency Culling](19348-voxel-mesh-generation-with-adjacency-culling.md)
Constructs a mesh by iterating through active blocks and generating geometry only for faces adjacent to inactive blocks or world boundaries. It prevents triangles from connecting across voxel boundaries, which is the primary failure mode of naive block-based meshing. Choose this when you need to reduce overdraw and correct the visual artifacts of naive meshing, but do not require the full optimization of greedy meshing.

## Operating characteristics
-   **Time Complexity:** $O(N^3)$ where $N$ is the chunk dimension, as every voxel is visited and up to 6 faces are checked [S2, unofficial].
-   **Memory Complexity:** $O(N^3)$ for vertex storage, as every solid block generates 8 vertices regardless of visibility [S2, unofficial].
-   **Measured Performance:** One chunk (16³) takes ~0.36 seconds to generate [S2, unofficial]. Loading 512 chunks takes 189 seconds [S2, unofficial].
-   **Strengths:** Simple to implement; provides a complete, unoptimized mesh that is easy to debug for voxel correctness and SDF validation [S3, unofficial].
-   **Limitations:** Extremely inefficient due to generating vertices for occluded blocks and not culling internal faces [S2, unofficial]. High vertex count leads to poor rendering performance [S2, unofficial].
-   **When to use:** Debugging voxel data structures, validating SDF generation, or prototyping [S3, unofficial].
-   **When not to use:** Production rendering where performance is critical [S2, S3, unofficial].

## Background
Naive Voxel Mesh Generation is a foundational technique in voxel engine development, often used as a baseline for debugging. It was implemented in various community projects such as *Voxelis* (Rust) [S1, unofficial], *VoxelTerraria* (C#) [S3, unofficial], and discussed in Stack Overflow threads regarding C++/OpenGL voxel engines [S2, unofficial]. The method is characterized by its lack of optimization, explicitly emitting full cube faces for debugging purposes [S3, unofficial]. It serves as a precursor to more advanced techniques like Greedy Meshing or Marching Cubes, which address its inefficiencies.

## Sources
[S1] WildPixelGames/voxelis, https://github.com/WildPixelGames/voxelis, fetched 2026-10-26 (unofficial)
[S2] Creating chunks mesh in a voxel engine is slow, https://stackoverflow.com/questions/38374535/creating-chunks-mesh-in-a-voxel-engine-is-slow, fetched 2026-10-26 (unofficial)
[S3] 4.2.1 – Implement Debug BlockMesher, https://github.com/Hritvik16/VoxelTerraria/issues/81, fetched 2026-10-27 (unofficial)
