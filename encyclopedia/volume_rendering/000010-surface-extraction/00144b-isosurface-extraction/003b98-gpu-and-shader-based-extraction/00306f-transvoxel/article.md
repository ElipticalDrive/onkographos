# Transvoxel

Also called: LOD-aware Marching Cubes, Transvoxel Geometry Shader Implementation, Transvoxel Marching Cubes

## Overview
Transvoxel is an algorithm that introduces a specific set of polygon configurations for "transition cells" to connect meshes extracted from voxel grids with different Levels of Detail (LOD) [S1]. It solves the problem of non-watertight surfaces and visible cracks that occur when neighboring voxels have different resolutions, ensuring a continuous geometry across LOD boundaries [S2, unofficial]. It sets itself apart from standard GPU Marching Cubes implementations by explicitly handling multi-resolution adjacency through pre-computed transition cell data structures rather than dynamic edge interpolation [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D voxel grid with hierarchical LODs; an isovalue; a function `lod_function` that determines the LOD for any voxel coordinate; transition cell lookup tables (`transitionCellClass`, `transitionCellData`, `transitionCellVertexData`) [S2, unofficial].
*   **Output:** A stream of triangles (positions and normals) emitted by the geometry shader [S2, unofficial].

**Data Structures:**
The method relies on three lookup textures (or arrays) stored in GPU memory, indexed by the `left_index` (a 9-bit integer representing the material configuration of the 8 corners of a voxel):
1.  `transitionCellClass`: Maps `left_index` to a class ID [S2, unofficial].
2.  `transitionCellData`: Maps class ID to geometry counts. The value is packed as:
    *   Bits 0-3: `trans_triangle_count`
    *   Bits 4-7: `trans_vertex_count`
    *   The source explicitly derives `trans_vertex_count = geometry_count >> 4` and `trans_triangle_count = geometry_count & 0x0F` [S2, unofficial].
3.  `transitionCellVertexData`: Stores vertex indices for the transition cells. Each entry contains vertex indices, where `-1` indicates no vertex [S2, unofficial].

**Algorithm Steps:**
The implementation is performed in a Geometry Shader processing voxels [S2, unofficial].

1.  **Base Position Calculation:**
    Calculate the base voxel position by rounding down the current position to the nearest multiple of $2 \times \text{voxel\_size}$:
    $$ x_{base} = (x - (x \% 2)) \times \text{voxel\_size} $$
    (Repeat for $y$ and $z$) [S2, unofficial].

2.  **LOD Determination:**
    Determine the LOD of the current voxel using `lod_function(vec3(x_base, y_base, z_base))` and store in `voxel_size_lod` [S2, unofficial].

3.  **Transition Cell Identification:**
    *   If `voxel_size_lod == 2` and any coordinate is odd (`x % 2 == 1 || y % 2 == 1 || z % 2 == 1`), set `draw_voxel = false` and calculate `pos` offset based on parity bits [S2, unofficial].
    *   Query the LOD of six neighbors (left, right, down, top, front, back) at distance $2 \times \text{voxel\_size}$ [S2, unofficial].
    *   If a neighbor (e.g., `lod_left == 1`) has lower resolution, set `transvoxel = true` and add `transvoxel_size` to specific indices of the `transvoxel_adjust` array [S2, unofficial].

4.  **Volume Sampling:**
    Sample the volume at 13 positions:
    *   8 corners of the current voxel.
    *   4 face centers (indices 1, 3, 5, 7 in the source's specific indexing scheme).
    *   1 center (index 4).
    *   4 additional positions defined by `transvoxel_adjust` (indices 9-12) [S2, unofficial].

5.  **Material Index Calculation:**
    Compute `left_index` by iterating $i$ from 0 to 8, sampling `corner_sample[i]`, and setting bit $k$ if `corner_sample[i] < iso_value` [S2, unofficial].

6.  **Transition Cell Data Fetch:**
    *   Copy corner samples to indices 9-12: `corner_sample[9]=corner_sample[0]`, `corner_sample[10]=corner_sample[2]`, `corner_sample[11]=corner_sample[4]`, `corner_sample[12]=corner_sample[6]` [S2, unofficial].
    *   Sample the volume at positions 9-12 [S2, unofficial].
    *   If `left_index != 0 && left_index != 511`, fetch `trans_cell_class` from `transitionCellClass` texture using `left_index` [S2, unofficial].
    *   Fetch `geometry_count` from `transitionCellData` using `trans_cell_class & 0x7F`. Derive `trans_vertex_count = geometry_count >> 4` and `trans_triangle_count = geometry_count & 0x0F` [S2, unofficial].
    *   Fetch 12 vertex data entries from `transitionCellVertexData` using `left_index` [S2, unofficial].

7.  **Vertex Generation:**
    *   For each vertex $i$ from 0 to `trans_vertex_count - 1`:
        *   Fetch vertex index. Break if 0.
        *   Extract `corner_1` and `corner_2`.
        *   Interpolate vertex position if signs differ or use endpoint if values are close [S2, unofficial].
    *   For each triangle:
        *   Fetch 3 vertex indices from `transitionCellData`.
        *   Retrieve positions.
        *   Compute normal via cross product.
        *   Emit vertices [S2, unofficial].

8.  **Standard Marching Cubes Fallback (if not transition):**
    *   If `transvoxel` is true, compute adjusted vertex positions `a_adj` and `b_adj` using `transvoxel_adjust` and `transvoxel_cell_multiplier` [S2, unofficial].
    *   Compute normals for adjusted vertices by interpolating gradients: `normal_a` and `normal_b` are computed via `compute_gradient`, then interpolated based on `iso_value` [S2, unofficial].
    *   If `project_transvoxel == 1`, project adjusted vertices onto the triangle plane defined by the interpolated normal [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def process_voxel(x, y, z, voxel_size, iso_value, lod_function, grid, transitionCellClass, transitionCellData, transitionCellVertexData):
    # 1. Base Position
    x_base = (x - (x % 2)) * voxel_size
    y_base = (y - (y % 2)) * voxel_size
    z_base = (z - (z % 2)) * voxel_size

    # 2. LOD
    voxel_size_lod = lod_function((x_base, y_base, z_base))

    # 3. Transition Check
    is_transition = False
    transvoxel = False
    transvoxel_adjust = [0.0, 0.0, 0.0, 0.0]
    transvoxel_cell_multiplier = 1.0
    project_transvoxel = 1

    if voxel_size_lod == 2:
        if x % 2 == 1 or y % 2 == 1 or z % 2 == 1:
            is_transition = True
            # Calculate pos offset based on parity bits [G: Implementation detail omitted in source]

            # Query neighbors at distance 2 * voxel_size
            lod_left = lod_function((x_base - 2 * voxel_size, y_base, z_base))
            lod_right = lod_function((x_base + 2 * voxel_size, y_base, z_base))
            lod_down = lod_function((x_base, y_base - 2 * voxel_size, z_base))
            lod_top = lod_function((x_base, y_base + 2 * voxel_size, z_base))
            lod_front = lod_function((x_base, y_base, z_base - 2 * voxel_size))
            lod_back = lod_function((x_base, y_base, z_base + 2 * voxel_size))

            if lod_left == 1:
                transvoxel = True
                transvoxel_adjust[0] = voxel_size
            if lod_right == 1:
                transvoxel = True
                transvoxel_adjust[1] = voxel_size
            if lod_down == 1:
                transvoxel = True
                transvoxel_adjust[2] = voxel_size
            if lod_top == 1:
                transvoxel = True
                transvoxel_adjust[3] = voxel_size

    # 4. Sampling 13 positions
    corners = [
        (x_base, y_base, z_base), (x_base + voxel_size, y_base, z_base),
        (x_base, y_base + voxel_size, z_base), (x_base + voxel_size, y_base + voxel_size, z_base),
        (x_base, y_base, z_base + voxel_size), (x_base + voxel_size, y_base, z_base + voxel_size),
        (x_base, y_base + voxel_size, z_base + voxel_size), (x_base + voxel_size, y_base + voxel_size, z_base + voxel_size)
    ]
    face_centers = [
        (x_base + voxel_size/2, y_base, z_base),
        (x_base + voxel_size, y_base + voxel_size/2, z_base),
        (x_base, y_base + voxel_size/2, z_base + voxel_size/2),
        (x_base + voxel_size/2, y_base + voxel_size, z_base + voxel_size/2)
    ]
    center = (x_base + voxel_size/2, y_base + voxel_size/2, z_base + voxel_size/2)
    adjust_positions = [
        (x_base + transvoxel_adjust[0], y_base, z_base),
        (x_base + transvoxel_adjust[1], y_base + voxel_size, z_base),
        (x_base, y_base + transvoxel_adjust[2], z_base + voxel_size/2),
        (x_base + voxel_size, y_base + transvoxel_adjust[3], z_base + voxel_size/2)
    ]

    samples = corners + face_centers + [center] + adjust_positions
    corner_samples = [grid.sample(p) for p in samples[:8]]
    face_samples = [grid.sample(p) for p in samples[8:12]]
    center_sample = grid.sample(center)
    adjust_samples = [grid.sample(p) for p in samples[13:17]]

    # 5. Left Index (0 to 8)
    samples_for_index = corner_samples + [center_sample]
    left_index = 0
    for i in range(9):
        if samples_for_index[i] < iso_value:
            left_index |= (1 << i)

    # 6. Transition Data Fetch & Vertex Generation
    output = []
    if is_transition and left_index != 0 and left_index != 511:
        trans_cell_class = transitionCellClass[left_index]
        geometry_count = transitionCellData[trans_cell_class & 0x7F]
        trans_vertex_count = geometry_count >> 4
        trans_triangle_count = geometry_count & 0x0F
        vertex_data = transitionCellVertexData[left_index]

        vertices = []
        for i in range(trans_vertex_count):
            v_idx = vertex_data[i]
            if v_idx == 0: break
            corner_1 = v_idx // 9
            corner_2 = v_idx % 9
            val1 = samples_for_index[corner_1] if corner_1 < 9 else adjust_samples[corner_1 - 9]
            val2 = samples_for_index[corner_2] if corner_2 < 9 else adjust_samples[corner_2 - 9]
            pos1 = corners[corner_1] if corner_1 < 8 else center
            pos2 = corners[corner_2] if corner_2 < 8 else center
            if (val1 < iso_value) != (val2 < iso_value):
                t = (iso_value - val1) / (val2 - val1)
                pos = (pos1[0] + t*(pos2[0]-pos1[0]), pos1[1] + t*(pos2[1]-pos1[1]), pos1[2] + t*(pos2[2]-pos1[2]))
            else:
                pos = pos1
            vertices.append(pos)

        for t in range(trans_triangle_count):
            idx0 = vertex_data[12 + t*3]
            idx1 = vertex_data[12 + t*3 + 1]
            idx2 = vertex_data[12 + t*3 + 2]
            p0, p1, p2 = vertices[idx0], vertices[idx1], vertices[idx2]
            normal = cross_product(p1[0]-p0[0], p1[1]-p0[1], p1[2]-p0[2],
                                   p2[0]-p0[0], p2[1]-p0[1], p2[2]-p0[2])
            output.append((p0, p1, p2, normal))
    else:
        if transvoxel:
            a_adj = (x_base + transvoxel_adjust[0] * transvoxel_cell_multiplier, y_base, z_base)
            b_adj = (x_base, y_base + transvoxel_adjust[1] * transvoxel_cell_multiplier, z_base)
            grad_a = compute_gradient(grid, a_adj)
            grad_b = compute_gradient(grid, b_adj)
            normal_a = normalize(grad_a)
            normal_b = normalize(grad_b)
            if project_transvoxel == 1:
                pass
        # Standard MC generation [G: Standard algorithm assumed]
    return output

def cross_product(x1, y1, z1, x2, y2, z2):
    return (y1*z2 - z1*y2, z1*x2 - x1*z2, x1*y2 - y1*x2)

def normalize(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    return (v[0]/mag, v[1]/mag, v[2]/mag) if mag > 0 else (0, 0, 0)

def compute_gradient(grid, pos):
    dx = (grid.sample((pos[0]+0.01, pos[1], pos[2])) - grid.sample((pos[0]-0.01, pos[1], pos[2]))) / 0.02
    dy = (grid.sample((pos[0], pos[1]+0.01, pos[2])) - grid.sample((pos[0], pos[1]-0.01, pos[2]))) / 0.02
    dz = (grid.sample((pos[0], pos[1], pos[2]+0.01)) - grid.sample((pos[0], pos[1], pos[2]-0.01))) / 0.02
    return (dx, dy, dz)
```

**Parameters:**
*   `iso_value`: The threshold for surface extraction.
*   `voxel_size`: The physical size of a voxel at the base LOD.
*   `lod_function`: Determines the resolution level for a given coordinate.

**Edge Cases and Pitfalls:**
*   **Precision:** Interpolation of vertex positions in transition cells must be precise to avoid gaps [S2, unofficial].
*   **Boundaries:** The method assumes a hierarchical grid structure where LOD changes occur at powers of 2 boundaries [S2, unofficial].
*   **Degenerate Input:** If `left_index` is 0 or 511, no geometry is generated for that cell [S2, unofficial].

## Subtopics

### [Transvoxel Smooth Terrain Texturing](7280-transvoxel-smooth-terrain-texturing.md)
Transvoxel Smooth Terrain Texturing is a shader-based technique for applying multi-material, slope-aware texturing to surfaces extracted via the Transvoxel algorithm. It solves the problem of visually discontinuous textures at Level of Detail (LOD) boundaries and steep terrain features by blending between top, side, and procedural material textures based on surface orientation and geometry. It sets itself apart from simple single-texture mapping by using triplanar projection and dynamic weight blending to maintain visual coherence across varying voxel resolutions.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels, with a constant factor dependent on the number of transition cells. Transition cells require additional lookups and interpolation [S2, unofficial].
*   **Memory Complexity:** $O(1)$ per voxel for the algorithm state, plus $O(1)$ for the transition cell lookup tables (which are fixed size based on the 512 possible corner configurations) [S2, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales well with GPU parallelism as each voxel is processed independently in the geometry shader [S2, unofficial].
*   **Strengths:** Ensures watertight meshes across LOD boundaries; efficient lookup-based approach [S2, unofficial].
*   **Limitations:** Requires pre-computed transition cell data; limited to specific LOD ratios (typically factor of 2) [S2, unofficial].
*   **When to use:** Terrain rendering and large-scale voxel environments where LOD transitions are necessary [S2, unofficial].
*   **When not:** When uniform resolution is sufficient or when arbitrary LOD ratios are required [S2, unofficial].

## Background
The Transvoxel algorithm was presented by [4] (cited in [S1]) as a solution to the LOD problem in voxel rendering [S1]. It introduces another set of polygon configurations for transition cells to connect meshes of different LODs [S1].

## Sources
[S1] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S2] AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, https://github.com/AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, fetched 2026-10-27 (unofficial)
