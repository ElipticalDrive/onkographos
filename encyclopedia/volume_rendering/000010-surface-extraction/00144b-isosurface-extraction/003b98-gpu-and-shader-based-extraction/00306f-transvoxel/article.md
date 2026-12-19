# Transvoxel

Also called: LOD-aware Marching Cubes, Transvoxel Geometry Shader Implementation, Transvoxel Marching Cubes

## Overview
Transvoxel is a GPU-based surface extraction method that extends Marching Cubes to support Level of Detail (LOD) transitions in voxel grids [S1]. It solves the problem of non-watertight meshes and artifacts that occur when neighboring voxels have different resolutions by introducing a specialized set of polygon configurations for "transition cells" [S1]. Unlike standard Marching Cubes, which assumes a uniform grid, Transvoxel adjusts vertex positions and normals to maintain surface continuity across resolution boundaries [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar field (volume texture), a voxel size, an isovalue, and a LOD function that determines the resolution for any given voxel coordinate.
*   **Output:** A stream of triangles (positions and normals) emitted by a geometry shader.

**Data Structures:**
The method relies on pre-computed lookup tables stored in 1D or 2D textures to avoid dynamic memory allocation:
1.  `transitionCellClass`: Maps a cell's topological index (based on corner samples) to a class ID.
2.  `transitionCellData`: Stores geometry counts. For a given class, the entry contains `geometry_count`, where `trans_vertex_count = geometry_count >> 4` and `trans_triangle_count = geometry_count & 0x0F`.
3.  `transitionCellVertexData`: Stores vertex indices for the transition cells. Each entry contains a sequence of vertex indices (terminated by -1) defining the triangles for that class.

**Algorithm Steps:**

1.  **Voxel Positioning:**
    Calculate the base voxel position by rounding down the current position to the nearest multiple of $2 \times \text{voxel\_size}$:
    $$ x_{base} = (x - (x \% 2)) \times \text{voxel\_size} $$
    Determine the LOD of the current voxel using `lod_function(vec3(x_base, y_base, z_base))` and store in `voxel_size_lod` [S2, unofficial].

2.  **Transition Cell Detection:**
    If `voxel_size_lod == 2` (indicating a potential transition zone where neighbors might be coarser) and any coordinate is odd (`x % 2 == 1 || y % 2 == 1 || z % 2 == 1`), the cell is a candidate for transition handling [S2, unofficial].
    *   Set `draw_voxel = false` (standard MC is skipped).
    *   Calculate `pos` offset based on parity bits [S2, unofficial].
    *   Query the LOD of six neighbors (left, right, down, top, front, back) at distance $2 \times \text{voxel\_size}$ [S2, unofficial].
    *   If a neighbor has a lower resolution (e.g., `lod_left == 1`), add `transvoxel_size` to specific indices of the `transvoxel_adjust` array and set `transvoxel = true` [S2, unofficial].

3.  **Scalar Field Sampling:**
    Sample the volume at 13 positions:
    *   8 corners of the voxel.
    *   4 face centers (indices 1, 3, 5, 7 in the source's indexing scheme).
    *   1 center (index 4).
    *   4 additional positions defined by `transvoxel_adjust` (indices 9-12) [S2, unofficial].

4.  **Topological Classification:**
    Compute `left_index` by iterating `i` from 0 to 8, sampling `corner_sample[i]`, and setting bit `k` if `corner_sample[i] < iso_value` [S2, unofficial].
    *   Copy corner samples to indices 9-12:
        ```python
        corner_sample[9] = corner_sample[0]
        corner_sample[10] = corner_sample[2]
        corner_sample[11] = corner_sample[4]
        corner_sample[12] = corner_sample[6]
        ```
    *   Sample the volume at positions 9-12 [S2, unofficial].
    *   If `left_index != 0 && left_index != 511`, fetch `trans_cell_class` from `transitionCellClass` texture using `left_index` [S2, unofficial].

5.  **Geometry Retrieval:**
    *   Fetch `geometry_count` from `transitionCellData` using `trans_cell_class & 0x7F` [S2, unofficial].
    *   Derive `trans_vertex_count` and `trans_triangle_count` [S2, unofficial].
    *   Fetch 12 vertex data entries from `transitionCellVertexData` using `left_index` [S2, unofficial].

6.  **Vertex Generation:**
    For each vertex `i` from 0 to `trans_vertex_count - 1`:
    *   Fetch vertex index; break if 0 [S2, unofficial].
    *   Extract `corner_1` and `corner_2`.
    *   Interpolate vertex position if signs differ or use endpoint if values are close [S2, unofficial].
    *   If `transvoxel` is true, compute adjusted vertex positions `a_adj` and `b_adj` using `transvoxel_adjust` and `transvoxel_cell_multiplier` [S2, unofficial].
    *   Compute normals for adjusted vertices by interpolating gradients: `normal_a` and `normal_b` are computed via `compute_gradient`, then interpolated based on `iso_value` [S2, unofficial].
    *   If `project_transvoxel == 1`, project adjusted vertices onto the triangle plane defined by the interpolated normal [S2, unofficial].

7.  **Triangle Emission:**
    For each triangle, fetch 3 vertex indices from `transitionCellData`, retrieve positions, compute normal via cross product, and emit vertices [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for Transvoxel Geometry Shader
# Assumes access to volume texture, lookup tables, and helper functions

def process_voxel(x, y, z, voxel_size, iso_value, lod_function):
    # 1. Base Position
    x_base = (x - (x % 2)) * voxel_size
    y_base = (y - (y % 2)) * voxel_size
    z_base = (z - (z % 2)) * voxel_size
    
    # 2. LOD Determination
    voxel_size_lod = lod_function(vec3(x_base, y_base, z_base))
    
    # 3. Transition Check
    transvoxel = False
    transvoxel_adjust = [0, 0, 0, 0] # Indices 9-12 adjustments
    
    if voxel_size_lod == 2:
        if x % 2 == 1 or y % 2 == 1 or z % 2 == 1:
            # Check neighbors for lower LOD
            lod_left = lod_function(vec3(x_base - 2*voxel_size, y_base, z_base))
            lod_right = lod_function(vec3(x_base + 2*voxel_size, y_base, z_base))
            lod_down = lod_function(vec3(x_base, y_base - 2*voxel_size, z_base))
            lod_top = lod_function(vec3(x_base, y_base + 2*voxel_size, z_base))
            lod_front = lod_function(vec3(x_base, y_base, z_base - 2*voxel_size))
            lod_back = lod_function(vec3(x_base, y_base, z_base + 2*voxel_size))
            
            # Adjust based on neighbor LODs (simplified logic from notes)
            if lod_left == 1:
                transvoxel_adjust[0] = 1 # Example adjustment
                transvoxel = True
            # ... similar checks for other neighbors ...

    # 4. Sampling
    # 8 corners
    corner_samples = [0.0] * 8
    for i in range(8):
        corner_samples[i] = sample_volume(get_corner_pos(i, x_base, y_base, z_base, voxel_size))
        
    # Face centers and center
    face_samples = [0.0] * 4
    center_sample = 0.0
    # ... sample face centers (indices 1,3,5,7) and center (index 4) ...
    
    # Additional positions for transition
    extra_samples = [0.0] * 4
    if transvoxel:
        for i in range(4):
            extra_samples[i] = sample_volume(get_adjusted_pos(i, x_base, y_base, z_base, voxel_size, transvoxel_adjust))
            
    # 5. Classification
    left_index = 0
    for i in range(9): # 8 corners + 1 center? Notes say 0 to 8
        if corner_samples[i] < iso_value:
            left_index |= (1 << i)
            
    # Copy corners to 9-12
    corner_samples[9] = corner_samples[0]
    corner_samples[10] = corner_samples[2]
    corner_samples[11] = corner_samples[4]
    corner_samples[12] = corner_samples[6]
    
    # Sample 9-12 if needed (already done in extra_samples if transvoxel)
    # Note: The notes imply sampling at 9-12 positions defined by transvoxel_adjust
    # If transvoxel is false, these might not be needed or use standard positions
    
    if left_index != 0 and left_index != 511:
        trans_cell_class = texture(transitionCellClass, left_index)
        geometry_count = texture(transitionCellData, trans_cell_class & 0x7F)
        
        trans_vertex_count = geometry_count >> 4
        trans_triangle_count = geometry_count & 0x0F
        
        vertex_data = texture(transitionCellVertexData, left_index)
        
        # 6. Vertex Generation
        vertices = []
        for i in range(trans_vertex_count):
            v_idx = vertex_data[i]
            if v_idx == 0: break
            
            corner_1, corner_2 = extract_corners(v_idx)
            
            # Interpolate position
            pos = interpolate_position(corner_1, corner_2, corner_samples)
            
            if transvoxel:
                # Adjust position
                pos = adjust_position(pos, transvoxel_adjust, voxel_size)
                
                # Compute normal
                grad_a = compute_gradient(corner_1, x_base, y_base, z_base, voxel_size)
                grad_b = compute_gradient(corner_2, x_base, y_base, z_base, voxel_size)
                normal = interpolate_normal(grad_a, grad_b, iso_value)
                
                if project_transvoxel == 1:
                    pos = project_to_plane(pos, normal)
                    
            vertices.append((pos, normal))
            
        # 7. Emit Triangles
        for t in range(trans_triangle_count):
            idx1, idx2, idx3 = fetch_triangle_indices(t, vertex_data)
            emit_triangle(vertices[idx1], vertices[idx2], vertices[idx3])
```

**Edge Cases and Pitfalls:**
*   **Precision:** Floating-point precision errors in gradient computation can cause normal artifacts at transition boundaries. Projecting vertices onto the triangle plane (`project_transvoxel`) helps mitigate this [S2, unofficial].
*   **Boundary Conditions:** The LOD function must handle coordinates outside the volume bounds gracefully.
*   **Degenerate Input:** If `left_index` is 0 or 511, no surface intersects the cell, and no geometry is emitted [S2, unofficial].

## Subtopics

### [Transvoxel Smooth Terrain Texturing](7280-transvoxel-smooth-terrain-texturing.md)
Applies procedural and texture-based shading to the geometry generated by the Transvoxel algorithm, calculating surface color based on block type, slope, and procedural noise. It distinguishes itself from standard voxel texturing by combining triplanar mapping with a slope-aware material blending system that adapts to the local surface orientation. The method operates in the vertex and fragment shaders of the Transvoxel renderer.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of voxels processed. Each voxel is processed in constant time, with geometry lookup and emission being $O(1)$ due to pre-computed tables.
*   **Memory Complexity:** $O(1)$ additional memory per voxel, as geometry data is stored in textures. The volume texture itself is $O(V)$ where $V$ is the volume size.
*   **Measured Performance:** Performance depends on the GPU's ability to handle geometry shader emissions and texture lookups. The use of pre-computed LUTs reduces computational overhead compared to dynamic mesh generation [S2, unofficial].
*   **Strengths:** Supports LOD transitions seamlessly; watertight surfaces; efficient GPU implementation using geometry shaders [S1][S2, unofficial].
*   **Limitations:** Requires pre-computed transition cell configurations; limited to specific LOD ratios (e.g., factor of 2); potential for normal artifacts if not projected correctly [S2, unofficial].
*   **When to use:** Real-time terrain rendering with LOD, voxel-based games, scenarios requiring smooth transitions between different resolution levels.
*   **When not to use:** Uniform resolution requirements, non-voxel data, scenarios where dynamic mesh generation is preferred over fixed transition configurations.

## Background
The Transvoxel algorithm was introduced as a solution to the LOD problem in voxel-based rendering [S1]. It extends the Marching Cubes technique by introducing a new set of polygon configurations for transition cells, allowing meshes of different LODs to connect seamlessly [S1]. The method has been implemented in various GPU-based rendering pipelines, particularly for terrain rendering [S1][S2, unofficial].

## Sources
[S1] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S2] AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, https://github.com/AnBenLa/OpenGL-MarchingCubes-MarchingTetrahedra-GeometryShader, fetched 2026-10-27 (unofficial)
