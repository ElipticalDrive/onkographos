# Transvoxel Smooth Terrain Texturing

Also called: Surface Color Blending

## Overview
Transvoxel Smooth Terrain Texturing is a shader-based technique for applying multi-material, slope-aware texturing to surfaces extracted via the Transvoxel algorithm [S2, unofficial]. It solves the problem of visually discontinuous textures at Level of Detail (LOD) boundaries and steep terrain features by blending between top, side, and procedural material textures based on surface orientation and geometry [S2, unofficial][S3, unofficial]. It sets itself apart from simple single-texture mapping by using triplanar projection and dynamic weight blending to maintain visual coherence across varying voxel resolutions [S2, unofficial].

## How it works
The method operates in two distinct shader stages: a vertex shader that prepares geometric data and a fragment shader that computes the final surface color [S2, unofficial]. It relies on the parent Transvoxel implementation to provide watertight geometry and vertex attributes [S2, unofficial].

### Inputs and Outputs
**Inputs:**
*   `VERTEX`: Local vertex position from the mesh [S2, unofficial].
*   `CUSTOM0`: Custom vertex attribute containing Transvoxel LOD metadata (e.g., chunk ID, resolution level) [S2, unofficial].
*   `NORMAL`: Interpolated vertex normal in view space [S2, unofficial].
*   `MODEL_MATRIX`, `VIEW_MATRIX`, `INV_VIEW_MATRIX`: Standard transformation matrices [S2, unofficial].
*   `u_texture_top`, `u_texture_sides`: 2D texture samplers for top and side materials [S2, unofficial].
*   `u_albedo_array`: Texture array sampler for multi-material blending (alternative path) [S2, unofficial].
*   `v_material_indices`, `v_material_weights`: Vertex attributes storing material IDs and blending weights (alternative path) [S2, unofficial].

**Outputs:**
*   `ALBEDO`: Final surface color (RGB) [S2, unofficial].
*   `v_world_pos`: World-space position passed to the fragment shader [S2, unofficial].
*   `v_vertex_pos_model`: Model-space vertex position [S2, unofficial].

### Data Structures
*   **Vertex Attributes:**
    *   `CUSTOM0`: Float or integer, size depends on implementation, used by `get_transvoxel_position` [S2, unofficial].
    *   `v_material_indices`: `vec4` (floating-point), used as texture array indices for up to four materials [S2, unofficial].
    *   `v_material_weights`: `vec4`, stores floating-point blending weights for the four materials [S2, unofficial].

### Steps

1.  **Vertex Shader: Position and Normal Preparation** [S2, unofficial]
    1.  Compute the final vertex position by calling the Transvoxel helper:
        ```python
        VERTEX = get_transvoxel_position(VERTEX, CUSTOM0)  # [S2, unofficial]
        ```
    2.  Store the model-space position:
        ```python
        v_vertex_pos_model = VERTEX  # [S2, unofficial]
        ```
    3.  Compute the world-space position:
        ```python
        v_world_pos = (MODEL_MATRIX @ vec4(VERTEX, 1.0)).xyz  # [S2, unofficial]
        ```
    4.  Compute the surface normal in view space using the Transvoxel helper:
        ```python
        NORMAL = get_voxel_normal_view(v_vertex_pos_model, NORMAL, VIEW_MATRIX @ MODEL_MATRIX)  # [S2, unofficial]
        ```
    5.  Transform the normal to world space for triplanar mapping:
        ```python
        normal = (INV_VIEW_MATRIX @ vec4(NORMAL, 0.0)).xyz  # [S2, unofficial]
        ```

2.  **Fragment Shader: Triplanar Mapping and Blending (Standard Terrain Path)** [S2, unofficial]
    1.  Scale the world position for texture sampling:
        ```python
        wpos = v_world_pos * 0.2  # [S2, unofficial]
        ```
    2.  Calculate the 'topness' factor based on the Y component of the normal:
        ```python
        topness_midlevel = 0.5
        topness_smoothness = 0.04
        topness_min = topness_midlevel - topness_smoothness
        topness_max = topness_midlevel + topness_smoothness
        topness = smoothstep(topness_min, topness_max, normal.y)  # [S2, unofficial]
        ```
    3.  Compute triplanar blending factors:
        ```python
        triplanar_sharpness = 8.0
        blending = get_triplanar_blend(normal, triplanar_sharpness)  # [S2, unofficial]
        ```
    4.  Sample the top and side textures using the computed blending factors:
        ```python
        top_col = texture_triplanar(u_texture_top, wpos, blending).rgb  # [S2, unofficial]
        side_col = texture_triplanar(u_texture_sides, wpos, blending).rgb  # [S2, unofficial]
        ```
    5.  Mix the colors based on topness:
        ```python
        ALBEDO = mix(side_col, top_col, topness)  # [S2, unofficial]
        ```
    6.  Discard fragments if they are in the LOD fade zone:
        ```python
        if get_lod_fade_discard(SCREEN_UV):  # [S2, unofficial]
            discard()
        ```

3.  **Fragment Shader: Multi-Material Blending (Texture Array Path)** [S2, unofficial]
    1.  Sample the texture array for each of the four materials using the triplanar blend and material indices:
        ```python
        col0 = texture_triplanar(u_albedo_array, wpos, blending, v_material_indices.x).rgb  # [S2, unofficial]
        col1 = texture_triplanar(u_albedo_array, wpos, blending, v_material_indices.y).rgb  # [S2, unofficial]
        col2 = texture_triplanar(u_albedo_array, wpos, blending, v_material_indices.z).rgb  # [S2, unofficial]
        col3 = texture_triplanar(u_albedo_array, wpos, blending, v_material_indices.w).rgb  # [S2, unofficial]
        ```
    2.  Normalize the material weights to ensure they sum to 1.0, adding a small epsilon for stability:
        ```python
        weights = v_material_weights
        weights /= (weights.x + weights.y + weights.z + weights.w + 0.00001)  # [S2, unofficial]
        ```
    3.  Compute the final albedo:
        ```python
        ALBEDO = col0 * weights.r + col1 * weights.g + col2 * weights.b + col3 * weights.a  # [S2, unofficial]
        ```

4.  **Procedural Terrain Texturing (Alternative/Supplementary)** [S3, unofficial]
    Some implementations calculate colors procedurally based on block type, slope, and noise rather than using texture samplers [S3, unofficial].
    1.  **Base Color:** Determine the top block type at the vertex's X/Z coordinates and height $h$:
        ```python
        top = gen.topBlock(x, z, floor(h), 0)
        out = [srgb(b.top, k) for k in range(3)]  # [S3, unofficial]
        ```
    2.  **Grass Blending:**
        *   Dry grass patches:
            ```python
            pa = smooth(fbm(x * 0.07, z * 0.07, 999, 2), 0.35, 0.7) * 0.6  # [S3, unofficial]
            ```
        *   Forest blending:
            ```python
            forest = fbm(x * 0.05 + 100, z * 0.05, gen.seed + 3, 2)
            fk = smooth(forest, 0.5, 0.62) * 0.75 * (1 - smooth(h, 170, 190)) + 0.08  # [S3, unofficial]
            ```
            Use `LEAF_DARK` if `forest > 0.6`, else `LEAF` [S3, unofficial].
        *   Terraced slopes:
            ```python
            sk = smooth(slope, 0.5, 2.2) * 0.55  # [S3, unofficial]
            ```
            Blend with `b.sideTop` [S3, unofficial].
        *   Steep ground:
            ```python
            st = smooth(slope, 2.1, 3.3)  # [S3, unofficial]
            ```
            Blend to stone using mixed stone top/side color [S3, unofficial].
    3.  **Stone Blending:**
        *   Blend side color based on slope:
            ```python
            stone_side_blend = smooth(slope, 1, 4) * 0.6  # [S3, unofficial]
            ```

### Formulas
*   **Smoothstep:**
    $$t = \min(1, \max(0, \frac{x-a}{b-a}))$$
    $$result = t^2(3-2t)$$
    [S3, unofficial]

### Parameters
*   **Grass Patch Noise:** Scale `x*0.07, z*0.07`, seed `999`, 2 octaves [S3, unofficial].
*   **Forest Noise:** Scale `x*0.05+100, z*0.05`, seed `gen.seed+3`, 2 octaves [S3, unofficial].
*   **Triplanar Sharpness:** `8.0` [S2, unofficial].
*   **Topness Thresholds:** Min `0.46`, Max `0.54` [S2, unofficial].

### Edge Cases and Pitfalls
*   **Weight Normalization:** Material weights must be normalized to prevent darkening or brightening artifacts if the sum deviates from 1.0 due to floating-point errors [S2, unofficial].
*   **LOD Fade:** Fragments in the transition zone between LOD levels must be discarded to prevent visual artifacts from overlapping geometry at different resolutions [S2, unofficial].
*   **Precision:** The `topness` calculation is sensitive to normal precision [S2, unofficial].

## Subtopics

### [Smooth Material Texturing with Texture Array](7282-smooth-material-texturing-with-texture-array.md)
Applies multi-material texturing using a texture array and triplanar mapping, supporting up to four materials per vertex with weights in vertex attributes. Choose this when complex material mixing is required.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per vertex/fragment, independent of voxel grid size [G].
*   **Memory Complexity:** $O(1)$ additional memory per vertex for attributes [G].
*   **Performance:** Efficient on modern GPUs due to parallel fragment processing [G].
*   **Strengths:** Seamless texturing across LOD boundaries [S2, unofficial].
*   **Limitations:** Requires accurate normals from the mesh extraction step [S2, unofficial].
*   **When to use:** Real-time terrain rendering with LOD [G].
*   **When not to use:** Static, low-poly terrain where LOD is not used [G].
*   **Measured Performance:** Not given in the sources. [S2, unofficial]

## Background
The Transvoxel algorithm was originally developed to handle LOD transitions in voxel grids [S2, unofficial]. Smooth terrain texturing extensions were developed to address the visual artifacts that arise when applying simple textures to these LOD-adaptive meshes [S2, unofficial]. The specific implementations cited here originate from Zylann's Voxel Plugin for Godot [S2, unofficial], a custom Rust WASM engine [S3, unofficial], and are adopted as drop-in dependencies in the `transvoxel` crate [S1, unofficial].

## Sources
[S1] feat(world,mesh): Mesh extraction from voxel SDF — fast-surface-nets primary + custom DC follow-up, https://github.com/lobinuxsoft/kooch/issues/393, fetched 2026-10-26 (unofficial)
[S2] Zylann/voxelgame, https://github.com/Zylann/voxelgame, fetched 2026-10-26 (unofficial)
[S3] 12.8B destructible voxels rendered in the browser with Rust WASM custom engine, https://github.com/cktang88/2.5d-experiment, fetched 2026-10-26 (unofficial)
