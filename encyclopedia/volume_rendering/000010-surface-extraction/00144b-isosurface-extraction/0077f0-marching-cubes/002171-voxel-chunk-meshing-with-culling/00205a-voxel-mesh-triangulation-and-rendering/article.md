# Voxel Mesh Triangulation and Rendering

Also called: ChunkMesher, Dynamic Voxel Mesh Triangulation, Marching Cubes Triangulation, Marching Cubes Voxel Mesher, MarchingCubes::triangulateFieldGPU, VoxelMeshProcessor

## Overview
This method generates a triangle mesh from a 3D voxel grid of density values using the Marching Cubes algorithm [S1, S3, unofficial]. It converts a scalar field into a surface by iterating over cubes, determining intersection cases via a lookup table, and interpolating vertex positions on cube edges [S3, unofficial]. It is chosen when a smooth isosurface is required from voxel data [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid of density values with dimensions $W \times H \times D$ [S3, unofficial]. A cutoff threshold value $m_{Cutoff}$ [S3, unofficial]. A transformation matrix $M_{trans}$ [S1, unofficial].
*   **Output:** A triangle mesh consisting of vertices and indices [S3, unofficial].

**Data Structures:**
*   **Density Grid:** A 1D array storing density values. The value at 3D position $(x, y, z)$ is accessed via the index:
    $$ id = z \cdot (W \cdot H) + y \cdot W + x $$
    where $W, H, D$ are the grid dimensions [S3, unofficial].
*   **Vertex Buffer:** A contiguous array of floats. Each vertex occupies 8 floats (32 bytes) [S3, unofficial]:
    *   Indices 0–2: Position $(x, y, z)$ [S3, unofficial].
    *   Indices 3–5: Normal $(n_x, n_y, n_z)$ [S3, unofficial].
    *   Indices 6–7: UV coordinates $(u, v)$, typically $(0, 0)$ [S3, unofficial].
*   **Lookup Tables:**
    *   `triTable[256][16]`: The standard Marching Cubes triangle table, mapping the 256 possible cube cases to a list of triangle edge indices. Entries are $-1$ terminated [S3, unofficial].
    *   `sidesTable[12][2]`: Maps an edge index (0–11) to the two corner indices (0–7) that define that edge [S3, unofficial].

**Parameters:**
*   $m_{Cutoff}$: The density threshold. Corners with density $< m_{Cutoff}$ are considered "inside" (bit set in case ID) [S3, unofficial].
*   $\delta$: Finite difference step size for gradient calculation. Value: $127 \times 0.05$ [S3, unofficial].
*   $M_{trans}$: Transformation matrix applied to vertices. Calculated as $T(minPoint) \cdot S(cellSize) \cdot T(-0.5 \cdot cellSize)$ [S1, unofficial].

**Algorithm Steps:**

1.  **Initialization:** Reserve vertex buffer capacity. The source reserves capacity based on $W \cdot H \cdot D \cdot 5 \cdot 3 \cdot 8$ bytes [S3, unofficial].
2.  **Iteration:** Loop over all internal cubes. The loops for $z, x, y$ range from $1$ to $m_{Samples}-2$ (inclusive) to avoid boundary checks for neighbors [S3, unofficial].
3.  **Case ID Calculation:** For the current cube at $(x, y, z)$, retrieve the density values for its 8 corners. The corners are indexed 0–7 as follows [S3, unofficial]:
    *   0: $(x-1, y-1, z)$
    *   1: $(x, y-1, z)$
    *   2: $(x, y-1, z-1)$
    *   3: $(x-1, y-1, z-1)$
    *   4: $(x-1, y, z)$
    *   5: $(x, y, z)$
    *   6: $(x, y, z-1)$
    *   7: $(x-1, y, z-1)$
    Compute the `caseID` bitmask:
    ```python
    caseID = 0
    for i in range(8):
        if corner_density[i] < m_Cutoff:
            caseID |= (1 << i)
    ```
4.  **Skip Empty/Full:** If `caseID` is 0 (all outside) or 255 (all inside), skip the cube [S3, unofficial].
5.  **Triangle Generation:** Iterate through `triTable[caseID]` in steps of 3. For each triplet of edge indices $(e_1, e_2, e_3)$:
    *   If `triTable[caseID][i] == -1`, break.
    *   For each edge index $e$, determine the two corner positions defining the edge using `sidesTable[e]`.
    *   Compute the interpolated vertex position and normal for that edge.
    *   Add the three resulting vertex indices to the index buffer.
6.  **Vertex Interpolation and Normalization:**
    *   **Position:** For an edge between corner A (value $val_A$, pos $pos_A$) and corner B (value $val_B$, pos $pos_B$):
        $$ t = \frac{m_{Cutoff} - val_A}{val_B - val_A} $$
        $$ pos_{interp} = pos_A + t \cdot (pos_B - pos_A) $$
    *   **Normal:** Calculate the gradient at the interpolated position using central differences:
        $$ dx = D(pos + (\delta, 0, 0)) - D(pos - (\delta, 0, 0)) $$
        $$ dy = D(pos + (0, \delta, 0)) - D(pos - (0, \delta, 0)) $$
        $$ dz = D(pos + (0, 0, \delta)) - D(pos - (0, 0, \delta)) $$
        $$ normal = normalize(-vec3(dx, dy, dz)) $$
        where $D$ is the density sampling function [S3, unofficial].
7.  **Deduplication:** Use a hash map keyed by the sorted edge corner indices (to ensure consistent ordering regardless of edge direction) to store and reuse vertex indices [S3, unofficial]. If a vertex for an edge already exists, return its index; otherwise, create it, compute normal, and store it.
8.  **Transformation:** Apply $M_{trans}$ to all vertex positions [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def triangulate_field_gpu(density_grid, dimensions, cutoff, transform_matrix, delta):
    """
    dimensions: (W, H, D)
    density_grid: 1D array of size W*H*D
    """
    W, H, D = dimensions
    vertices = []
    vertex_map = {}
    indices = []
    
    # Standard Marching Cubes lookup tables [G]
    TRI_TABLE = [...] # 256x16 array, -1 terminated
    SIDES_TABLE = [
        (0, 1), (1, 5), (0, 4), (7, 5), (4, 5), (4, 7), (6, 3), (0, 1), (1, 5), (4, 5), (4, 7), (6, 3),
        (0, 2), (2, 6), (2, 3), (2, 7), (6, 7), (6, 2), (5, 1), (7, 3), (7, 3), (3, 2), (3, 2), (2, 6),
        (5, 1), (0, 3), (0, 3), (3, 7), (3, 7), (7, 6), (3, 2), (4, 6), (3, 7), (5, 4), (2, 5), (2, 6),
        (5, 1), (0, 4), (0, 3), (3, 7), (3, 7), (7, 6), (3, 2), (4, 6), (3, 7), (5, 4), (2, 5), (2, 6)
    ]
    # Note: SIDES_TABLE above is a placeholder for the standard 12-edge mapping [G].
    # In practice, implement the exact 12x2 array from the Marching Cubes specification.

    # Corner offsets for a cube at (x, y, z) relative to (x-1, y-1, z-1)
    CORNER_OFFSETS = [
        (-1, -1, 0), (0, -1, 0), (0, -1, -1), (-1, -1, -1),
        (-1, 0, 0), (0, 0, 0), (0, 0, -1), (-1, 0, -1)
    ]

    def get_density(x, y, z):
        if not (0 <= x < W and 0 <= y < H and 0 <= z < D):
            return 0.0
        return density_grid[z * W * H + y * W + x]

    def get_or_add_vertex(edge_corners):
        key = tuple(sorted(edge_corners))
        if key in vertex_map:
            return vertex_map[key]
        
        idx_a, idx_b = edge_corners
        pos_a = (x + CORNER_OFFSETS[idx_a][0], y + CORNER_OFFSETS[idx_a][1], z + CORNER_OFFSETS[idx_a][2])
        pos_b = (x + CORNER_OFFSETS[idx_b][0], y + CORNER_OFFSETS[idx_b][1], z + CORNER_OFFSETS[idx_b][2])
        
        val_a = get_density(*pos_a)
        val_b = get_density(*pos_b)
        
        t = (cutoff - val_a) / (val_b - val_a) if val_b != val_a else 0.5
        interp_pos = (
            pos_a[0] + t * (pos_b[0] - pos_a[0]),
            pos_a[1] + t * (pos_b[1] - pos_a[1]),
            pos_a[2] + t * (pos_b[2] - pos_a[2])
        )
        
        d_pos = delta
        d_x = get_density(*interp_pos) - get_density(*interp_pos) # Placeholder for float sampling
        # Standard float sampling uses trilinear interpolation or nearest neighbor [G]
        # Implementing exact gradient formula from source [S3, unofficial]:
        def sample_float(fx, fy, fz):
            ix, iy, iz = int(fx), int(fy), int(fz)
            return get_density(ix, iy, iz)
            
        d_x = sample_float(interp_pos[0] + d_pos, interp_pos[1], interp_pos[2]) - \
              sample_float(interp_pos[0] - d_pos, interp_pos[1], interp_pos[2])
        d_y = sample_float(interp_pos[0], interp_pos[1] + d_pos, interp_pos[2]) - \
              sample_float(interp_pos[0], interp_pos[1] - d_pos, interp_pos[2])
        d_z = sample_float(interp_pos[0], interp_pos[1], interp_pos[2] + d_pos) - \
              sample_float(interp_pos[0], interp_pos[1], interp_pos[2] - d_pos)
              
        normal = normalize((-d_x, -d_y, -d_z))
        
        vertex_index = len(vertices)
        vertices.append((interp_pos, normal, (0.0, 0.0)))
        vertex_map[key] = vertex_index
        return vertex_index

    for z in range(1, D - 1):
        for x in range(1, W - 1):
            for y in range(1, H - 1):
                corner_densities = [get_density(x + ox, y + oy, z + oz) for ox, oy, oz in CORNER_OFFSETS]
                
                case_id = 0
                for i in range(8):
                    if corner_densities[i] < cutoff:
                        case_id |= (1 << i)
                
                if case_id == 0 or case_id == 255:
                    continue
                
                tri_table = TRI_TABLE[case_id]
                i = 0
                while i < len(tri_table) and tri_table[i] != -1:
                    e1, e2, e3 = tri_table[i], tri_table[i+1], tri_table[i+2]
                    i += 3
                    
                    v1 = get_or_add_vertex(SIDES_TABLE[e1])
                    v2 = get_or_add_vertex(SIDES_TABLE[e2])
                    v3 = get_or_add_vertex(SIDES_TABLE[e3])
                    
                    indices.extend([v1, v2, v3])

    transformed_vertices = []
    for pos, normal, uv in vertices:
        new_pos = transform_matrix * vec4(pos, 1.0)
        transformed_vertices.append((new_pos.xyz, normal, uv))
        
    return transformed_vertices, indices
```

**Edge Cases and Pitfalls:**
*   Boundary cubes are skipped by starting loops at index 1 and ending at $m_{Samples}-2$, avoiding out-of-bounds access for neighbors [S3, unofficial].
*   Vertex deduplication relies on consistent ordering of edge endpoints ($id_A < id_B$) to ensure the same hash key is generated regardless of edge direction [S3, unofficial].
*   Precision issues may arise if $val_B - val_A$ approaches zero during interpolation; a fallback $t=0.5$ is applied [G].

## Operating characteristics
*   **Time Complexity:** $O(W \cdot H \cdot D)$, as every internal cube is processed once [S3, unofficial].
*   **Memory Complexity:** $O(W \cdot H \cdot D)$ for the vertex buffer and hash map [S3, unofficial].
*   **Performance:** GPU-accelerated via SSBOs allows for high throughput on large chunks [S1, unofficial].
*   **Strengths:** Produces smooth surfaces; handles complex topology; standard algorithm with well-known lookup tables [S3, unofficial].
*   **Limitations:** Can produce artifacts if the density field is noisy or if the cutoff is not chosen carefully; vertex deduplication overhead on CPU; boundary handling requires care [S3, unofficial].
*   **When to use:** When a smooth isosurface is needed from voxel data [G].
*   **When not to use:** When a blocky, voxel-accurate aesthetic is desired (use Face Culling Voxel Meshing [2268-face-culling-voxel-meshing.md]) or when memory is extremely constrained and vertex count must be minimized (use specialized decimation) [G].

## Background
The Marching Cubes algorithm was originally introduced by Lorensen and Cline in 1987 [S1, S3, unofficial]. It is a standard technique in scientific visualization and game development for extracting polygonal meshes from volumetric data [S3, unofficial]. The method described here adapts this classic algorithm for dynamic voxel worlds, often integrating it with entity-component systems (e.g., `DynamicVoxelMesh` components) and GPU rendering pipelines [S1, S2, unofficial].

## Sources
[S1] AlfonsoLRz/VoxelFragmentML, https://github.com/AlfonsoLRz/VoxelFragmentML, fetched 2026-10-26 (unofficial)
[S2] Kurble/amethyst_voxel, https://github.com/Kurble/amethyst_voxel, fetched 2026-10-27 (unofficial)
[S3] Agustin-E-Garcia/Forgex_engine, https://github.com/Agustin-E-Garcia/Forgex_engine, fetched 2026-10-28 (unofficial)
