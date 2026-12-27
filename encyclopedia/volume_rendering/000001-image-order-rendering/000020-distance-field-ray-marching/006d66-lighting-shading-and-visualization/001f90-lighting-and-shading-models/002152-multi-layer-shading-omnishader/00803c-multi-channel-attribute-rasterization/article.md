# Multi-Channel Attribute Rasterization

Also called: ArchitectHead Rendering Pipeline

## Overview
Multi-Channel Attribute Rasterization is a technique for rendering 3D meshes by encoding multiple geometric and photometric attributes into a single rasterization pass, returning them as a multi-channel tensor. It solves the problem of efficiently generating synchronized albedo, normal, vertex, and UV maps without requiring multiple separate rendering passes. It differs from standard rasterization by concatenating attributes into a single tensor and from [Multi-Layer Shading / OmniShader](2511-multi-layer-shading-omnishader.md) by operating at the rasterization stage to produce raw attribute maps, which OmniShader then consumes for lighting computation.

## How it works
**Inputs:**
- Vertices $V \in \mathbb{R}^{N \times 3}$ and Faces $F \in \mathbb{R}^{M \times 3}$ (indices).
- Transformed vertices $V_{trans} \in \mathbb{R}^{N \times 3}$ (after model-view-projection).
- Optional detail normal images $N_{detail} \in \mathbb{R}^{B \times 3 \times H \times W}$.
- Optional background images $I_{bg} \in \mathbb{R}^{B \times 3 \times H \times W}$.
- Flags: `return_depth`, `return_alpha`, `return_grid`.

**Outputs:**
- If `return_depth`: Depth tensor $D \in \mathbb{R}^{B \times H \times W}$.
- If `return_alpha`: Alpha tensor $A \in \mathbb{R}^{B \times H \times W}$.
- If `return_grid`: UV grid tensor $U \in \mathbb{R}^{B \times H \times W \times 2}$.
- Primary output: Shaded image tensor $I_{out} \in \mathbb{R}^{B \times 3 \times H \times W}$.

**Data Structures:**
1.  **Attributes Tensor ($T_{attr}$):** Concatenated along the last dimension (channel dimension). Layout:
    -   Indices `[0:3]`: Colors (Albedo) $C \in \mathbb{R}^{M \times 3}$.
    -   Indices `[3:6]`: Transformed Face Normals $N_{trans} \in \mathbb{R}^{M \times 3}$.
    -   Indices `[6:9]`: Face Vertices $V_{face} \in \mathbb{R}^{M \times 3}$.
    -   Indices `[9:12]`: Face Normals $N_{face} \in \mathbb{R}^{M \times 3}$.
    -   Indices `[12:15]`: Face UV Coordinates $UV \in \mathbb{R}^{M \times 2}$ (padded to 3 with zeros or unused).
    -   Total channels: 14 (or 15 if UV is padded to 3).
2.  **Rendering Output Tensor ($T_{render}$):** Output of the rasterizer. Layout:
    -   Indices `[0:3]`: Albedo map $A_{lbedo} \in \mathbb{R}^{B \times 3 \times H \times W}$.
    -   Indices `[3:6]`: Transformed Normal Map $N_{trans\_map} \in \mathbb{R}^{B \times 3 \times H \times W}$.
    -   Indices `[6:9]`: Vertex Images $V_{img} \in \mathbb{R}^{B \times 3 \times H \times W}$.
    -   Indices `[9:12]`: Normal Images $N_{img} \in \mathbb{R}^{B \times 3 \times H \times W}$.
    -   Indices `[12:15]`: UV Coords Map $UV_{map} \in \mathbb{R}^{B \times 2 \times H \times W}$.
    -   Index `[-1]`: Alpha mask $\alpha \in \mathbb{R}^{B \times H \times W}$.

**Steps:**

1.  **Light Initialization:** If `lights` is `None`, create 5 light positions $L_{pos} = \{[-1,1,1], [1,1,1], [-1,-1,1], [1,-1,1], [0,0,1]\}$ and intensities $L_{int} = 1.7$. Concatenate positions and intensities along dimension 2 to form the light tensor [S1, unofficial].
2.  **Vertex Shift:** Shift transformed vertices along the Z-axis by adding 10: $V_{trans}[:, :, 2] \leftarrow V_{trans}[:, :, 2] + 10$ [S1, unofficial].
3.  **Attribute Construction:** Compute face normals from input vertices and faces. Compute transformed face normals from transformed vertices. Construct $T_{attr}$ by concatenating Colors, Detached Transformed Face Normals, Detached Face Vertices, Face Normals, and Face UV Coordinates along the channel dimension [S1, unofficial].
4.  **Rasterization:** Rasterize using the rasterizer with $V_{trans}$, $F$, and $T_{attr}$. The output $T_{render}$ contains the interpolated attributes per pixel and an alpha channel at index -1 [S1, unofficial].
5.  **Attribute Extraction:** Extract tensors from $T_{render}$:
    -   Albedo: $I_{albedo} = T_{render}[:, 0:3, :, :]$
    -   Transformed Normal Map: $I_{n\_trans} = T_{render}[:, 3:6, :, :]$
    -   Vertex Images: $I_{v} = T_{render}[:, 6:9, :, :]$
    -   Normal Images: $I_{n} = T_{render}[:, 9:12, :, :]$
    -   UV Coords: $I_{uv} = T_{render}[:, 12:15, :, :]$
    -   Alpha: $\alpha = T_{render}[:, -1, :, :]$ [S1, unofficial].
6.  **Position Masking:** Create a position mask $M_{pos}$ where the Z-component of the transformed normal map is less than 0.15: $M_{pos} = \mathbb{I}(I_{n\_trans}[:, 2, :, :] < 0.15)$. Convert to float [S1, unofficial].
7.  **Detail Normal Replacement:** If `detail_normal_images` is provided, replace $I_{n}$ with `detail_normal_images` [S1, unofficial].
8.  **Shading:** Compute shading by calling `add_directionlight` with normals reshaped to $[B, -1, 3]$ and the light tensor. Reshape the result back to $[B, 3, H, W]$ to get $I_{shade}$ [S1, unofficial].
9.  **Albedo Shading:** Multiply albedo by shading: $I_{shaded} = I_{albedo} \odot I_{shade}$ [S1, unofficial].
10. **Alpha Combination:** Combine alpha and position mask: $\alpha_{final} = \alpha \odot M_{pos}$ [S1, unofficial].
11. **Compositing:** Composite the shaded image with the background. If `images` is `None`, use zeros; otherwise use provided `images` as background $I_{bg}$.
    $$I_{out} = I_{shaded} \odot \alpha_{final} + I_{bg} \odot (1 - \alpha_{final})$$
    [S1, unofficial].
12. **Optional Outputs:**
    -   If `return_grid`: Extract UV coordinates from indices 12-15, permute to $[B, H, W, 3]$, and return the first 2 channels as the grid [S1, unofficial].
    -   If `return_depth`: Shift Z so min is 0 ($z = -V_{trans}[:, :, 2:]$; $z = z - z.min()$), normalize by max, and rasterize with Z as attribute [S1, unofficial].
    -   If `return_colors`: Pass colors as attributes to rasterizer, multiply result RGB by alpha [S1, unofficial].
    -   World-to-UV warp: Use `uv_rasterizer` with UV coordinates, UV faces, and face vertices to get UV vertices [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_channel_attribute_rasterization(
    transformed_vertices, faces, attributes_tensor, 
    rasterizer, lights=None, detail_normal_images=None,
    background_images=None, return_depth=False, return_alpha=False, return_grid=False
):
    # 1. Light Initialization
    if lights is None:
        light_positions = torch.tensor([
            [-1, 1, 1], [1, 1, 1], [-1, -1, 1], [1, -1, 1], [0, 0, 1]
        ], dtype=transformed_vertices.dtype, device=transformed_vertices.device)
        light_intensities = torch.full((5,), 1.7, dtype=transformed_vertices.dtype, device=transformed_vertices.device)
        # Concatenate positions and intensities along dim 2
        lights = torch.cat([light_positions, light_intensities.unsqueeze(1)], dim=1)

    # 2. Vertex Shift
    v_shifted = transformed_vertices.clone()
    v_shifted[:, :, 2] = v_shifted[:, :, 2] + 10

    # 3. Rasterization
    # attributes_tensor layout: [0:3] Colors, [3:6] Trans Normals, [6:9] Vertices, 
    # [9:12] Normals, [12:15] UVs. Total 14/15 channels.
    rendering = rasterizer(v_shifted, faces, attributes_tensor)
    
    # 4. Extraction
    # rendering shape: [B, C, H, W] where C includes alpha at -1
    albedo = rendering[:, 0:3, :, :]
    trans_normal_map = rendering[:, 3:6, :, :]
    vertex_images = rendering[:, 6:9, :, :]
    normal_images = rendering[:, 9:12, :, :]
    uv_coords = rendering[:, 12:15, :, :]
    alpha = rendering[:, -1, :, :]

    # 5. Position Mask
    # Z-component of transformed normal map < 0.15
    pos_mask = (trans_normal_map[:, 2, :, :] < 0.15).float()

    # 6. Detail Normal Replacement
    if detail_normal_images is not None:
        normal_images = detail_normal_images

    # 7. Shading
    # Reshape normals to [B, -1, 3] for lighting function
    normals_flat = normal_images.reshape(normal_images.shape[0], -1, 3)
    shading = add_directionlight(normals_flat, lights)
    shading = shading.reshape(normal_images.shape)
    
    # 8. Albedo Shading
    shaded_images = albedo * shading

    # 9. Alpha Combination
    alpha_images = alpha * pos_mask

    # 10. Compositing
    if background_images is None:
        background_images = torch.zeros_like(shaded_images)
    
    # Ensure alpha has correct shape for broadcasting
    alpha_final = alpha_images.unsqueeze(1) # [B, 1, H, W]
    shape_images = shaded_images * alpha_final + background_images * (1 - alpha_final)

    # 11. Optional Outputs
    result = {'rgb': shape_images}
    
    if return_alpha:
        result['alpha'] = alpha_images
        
    if return_grid:
        # Extract UV from 12:15, permute to [B, H, W, 3], return first 2 channels
        uv_perm = uv_coords.permute(0, 2, 3, 1) # [B, H, W, 3]
        result['grid'] = uv_perm[:, :, :, :2]
        
    if return_depth:
        # Shift Z so min is 0
        z = -v_shifted[:, :, 2:].repeat(1, 1, 3).clone()
        z_min = z.min()
        z = z - z_min
        z_max = z.max()
        # Normalize by max
        z_norm = z / (z_max + 1e-8)
        # Rasterize with Z as attribute (implementation specific to rasterizer)
        # This step assumes a separate rasterization call or attribute swap
        depth = rasterize_depth(v_shifted, faces, z_norm, rasterizer)
        result['depth'] = depth

    return result
```

**Parameters:**
-   Light positions: 5 lights at `[-1,1,1], [1,1,1], [-1,-1,1], [1,-1,1], [0,0,1]` [S1, unofficial].
-   Light intensity: `1.7` for all lights [S1, unofficial].
-   Z-shift: `10` units added to transformed vertices Z [S1, unofficial].
-   Position mask threshold: `0.15` for transformed normal Z component [S1, unofficial].

**Edge Cases and Pitfalls:**
-   **Precision:** The Z-shift of 10 is arbitrary and likely scene-specific; if the scene is not centered or scaled appropriately, the shift may cause clipping or incorrect depth [S1, unofficial].
-   **Boundaries:** The position mask threshold `0.15` is a hard-coded constant. If normals are not normalized or lighting changes, this threshold may incorrectly cull visible geometry [S1, unofficial].
-   **UV Padding:** UV coordinates are stored in 3 channels (indices 12-15) but only 2 are used. The third channel must be handled correctly during permutation [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Single rasterization pass for all attributes, plus one lighting pass. Complexity is dominated by rasterization $O(P)$ where $P$ is pixels, and lighting $O(P)$.
-   **Memory Complexity:** Stores 14-15 channels per pixel during rasterization. Output is multiple tensors.
-   **Performance:** Efficient for generating multiple visualization layers simultaneously.
-   **Strengths:** Synchronized attribute maps; single pass for geometry/photometry.
-   **Limitations:** Hard-coded lighting and masking; requires specific rasterizer support for multi-channel attributes.
-   **When to use:** When multiple attribute maps (albedo, normal, UV) are needed for downstream shading or analysis.
-   **When not to use:** When only a single image is needed, or when custom lighting/masking is required.

## Background
Originated in the ArchitectHead project by Peizhi Yan [S1, unofficial]. It is used in avatar rendering pipelines to generate latent fields and visualization layers.

## Sources
[S1] PeizhiYan/ArchitectHead, https://github.com/PeizhiYan/ArchitectHead, fetched 2026-11-03 (unofficial)
