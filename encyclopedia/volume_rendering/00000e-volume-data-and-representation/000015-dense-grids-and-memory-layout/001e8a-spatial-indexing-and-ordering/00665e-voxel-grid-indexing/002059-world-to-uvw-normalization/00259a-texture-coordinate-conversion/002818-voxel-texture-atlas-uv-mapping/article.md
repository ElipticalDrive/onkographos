# Voxel Texture Atlas UV Mapping
## Overview
Voxel Texture Atlas UV Mapping is a technique for mapping voxel face types and directions to a 2D texture atlas using calculated UV coordinates, with safety margins to prevent texture bleeding [S3, unofficial]. It differs from standard UV unwrapping by deterministically mapping discrete voxel faces to atlas tiles, ensuring consistent texture alignment across adjacent voxels [S3, unofficial]. It is primarily used to sample textures from a single atlas for meshed voxel geometry [S1, unofficial].

## How it works
**Inputs:**
- A voxel grid or chunk containing voxel data [S3, unofficial].
- A 2D texture atlas image (e.g., 512x512 pixels) [S3, unofficial].
- Configuration parameters: `ATLAS_WIDTH`, `ATLAS_HEIGHT`, `TILE_SIZE`, `BORDER_SIZE`, `SAFE_MARGIN` [S3, unofficial].

**Outputs:**
- A mesh with vertex attributes: `vt` (vertex texture coordinates), `ft` (face/vertex mapping indices), and `vmapping` (vertex-to-UV mapping) [S2, unofficial].
- A shader material that samples the texture atlas using the computed UVs [S3, unofficial].

**Data Structures:**
1. **Packed Face Data:** A 32-bit integer encoding voxel properties to minimize memory and bandwidth [S3, unofficial].
   - Bits 0-2: `direction` (3 bits, face index 0-5) [S3, unofficial].
   - Bits 3-10: `type` (8 bits, voxel type ID 0-255) [S3, unofficial].
   - Bits 11-14: `z` (4 bits, local Z coordinate 0-15) [S3, unofficial].
   - Bits 15-18: `y` (4 bits, local Y coordinate 0-15) [S3, unofficial].
   - Bits 19-22: `x` (4 bits, local X coordinate 0-15) [S3, unofficial].
   - Layout: `(x << 20) | (y << 16) | (z << 12) | (type << 4) | (direction & 0b111)` [S3, unofficial].
2. **Texture Atlas Configuration:**
   - `ATLAS_WIDTH`, `ATLAS_HEIGHT`: Total dimensions (e.g., 512) [S3, unofficial].
   - `TILE_SIZE`: Size of one texture tile (e.g., 16) [S3, unofficial].
   - `BORDER_SIZE`: Size of the safety border around each tile (e.g., 1) [S3, unofficial].
   - `TOTAL_TILE_SIZE`: `TILE_SIZE + 2 * BORDER_SIZE` (e.g., 17) [S3, unofficial].
   - `SAFE_MARGIN`: Offset in UV space to avoid bleeding (e.g., 0.002) [S3, unofficial].

**Steps:**
1. **Cache Check:** Check for a cached UV file at `cache_path + '_uv.npz'` [S2, unofficial]. If it exists, load `vt`, `ft`, and `vmapping` arrays directly [S2, unofficial].
2. **Face Processing:** For each visible face, determine the `direction` (0-5) and `type` (voxel ID) [S3, unofficial]. Pack the face data into a 32-bit integer using the defined layout [S3, unofficial].
3. **UV Coordinate Calculation:** Determine the tile position in the atlas based on the `type` or `direction` [S3, unofficial]. Let `col` and `row` be the tile coordinates in the atlas grid [S3, unofficial]. Calculate the base UV for the tile:
   $$ baseUV.x = \frac{col \times TOTAL\_TILE\_SIZE + BORDER\_SIZE}{ATLAS\_WIDTH} $$
   $$ baseUV.y = 1.0 - \frac{row \times TOTAL\_TILE\_SIZE + TOTAL\_TILE\_SIZE - BORDER\_SIZE}{ATLAS\_HEIGHT} $$
   Calculate the safe tile size in UV space:
   $$ safeTileSize.x = \frac{TILE\_SIZE - 2.0 \times BORDER\_SIZE}{ATLAS\_WIDTH} $$
   $$ safeTileSize.y = \frac{TILE\_SIZE - 2.0 \times BORDER\_SIZE}{ATLAS\_HEIGHT} $$
   For each vertex of the face quad, calculate the local UV coordinate `v_TexCoord` (0-1) within the quad [S3, unofficial]. Apply the safe margin to prevent texture bleeding:
   $$ withinTileUV.x = v\_TexCoord.x \times safeTileSize.x + SAFE\_MARGIN $$
   $$ withinTileUV.y = v\_TexCoord.y \times safeTileSize.y + SAFE\_MARGIN $$
   Compute the final UV:
   $$ finalUV = baseUV + withinTileUV $$
   Store `finalUV` in the `vt` attribute [S3, unofficial].
4. **Vertex Remapping (Optional):** If `vmap` is True, remap vertex and normal arrays to align with UV indices using `align_v_to_vt(vmapping)` [S2, unofficial]. This ensures each vertex has a unique UV coordinate [S2, unofficial].
5. **Shader Sampling:** In the fragment shader, sample the texture atlas:
   $$ color = texture2D(textureAtlas, finalUV) $$
   Apply additional effects such as water transparency (if `v_Type == 5.0`, `color.a = 0.5`) and directional shadowing:
   $$ shadowFactor = \max(0.5, \text{dot}(\text{normalize}(\vec{3}(v\_Direction, 0.5, 1.0)), \vec{3}(0.0, 1.0, 1.0))) $$
   $$ color.rgb *= shadowFactor $$
   [S3, unofficial].

**Parameters:**
- `v_Type`: Varying float, voxel type ID [S3, unofficial].
- `v_Direction`: Varying float, face direction index (0-5) [S3, unofficial].
- `v_TexCoord`: Varying vec2, vertex UV coordinate within the quad (0-1) [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Texture Bleeding:** Without `BORDER_SIZE` and `SAFE_MARGIN`, adjacent tiles may bleed into each other due to filtering or precision errors [S3, unofficial].
- **Cache Consistency:** If the voxel grid changes, the cache must be invalidated and regenerated [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_voxel_uv(type_id, direction, v_TexCoord, col, row, config):
    # Base UV calculation
    base_uv_x = (col * config['TOTAL_TILE_SIZE'] + config['BORDER_SIZE']) / config['ATLAS_WIDTH']
    base_uv_y = 1.0 - ((row * config['TOTAL_TILE_SIZE'] + config['TOTAL_TILE_SIZE'] - config['BORDER_SIZE']) / config['ATLAS_HEIGHT'])
    base_uv = (base_uv_x, base_uv_y)

    # Safe tile size calculation
    safe_tile_x = (config['TILE_SIZE'] - 2.0 * config['BORDER_SIZE']) / config['ATLAS_WIDTH']
    safe_tile_y = (config['TILE_SIZE'] - 2.0 * config['BORDER_SIZE']) / config['ATLAS_HEIGHT']

    # Apply safe margin
    within_tile_uv_x = v_TexCoord[0] * safe_tile_x + config['SAFE_MARGIN']
    within_tile_uv_y = v_TexCoord[1] * safe_tile_y + config['SAFE_MARGIN']

    # Final UV
    final_uv = (base_uv[0] + within_tile_uv_x, base_uv[1] + within_tile_uv_y)
    return final_uv

def pack_face_data(x, y, z, type_id, direction):
    return (x << 20) | (y << 16) | (z << 12) | (type_id << 4) | (direction & 0b111)

# Cache check: load vt, ft, vmapping from cache_path + '_uv.npz' if available [S2, unofficial].
# Vertex remapping: align_v_to_vt(vmapping) ensures unique UV per vertex [S2, unofficial].
```

## Subtopics

### [Voxel UV Unwrapping for AO Interpolation](6612-voxel-uv-unwrapping-for-ao-interpolation.md)
Computes 2D texture coordinates from a world-space hit position and normal to interpolate Ambient Occlusion values across a voxel surface. It projects voxel-space coordinates onto a 2D plane using the surface normal and wraps the result with modulo arithmetic to map onto a texture atlas. Choose when AO interpolation is required over standard texture sampling.

### [Voxel-based Surface Parameterization](10557-voxel-based-surface-parameterization.md)
Maps a 2D noise texture to a 3D surface by implicitly voxelizing the object's bounding box and projecting surface points to local voxel face coordinates. It transforms the world coordinate system to a system defined by one voxel, ensuring every component of every point is in $[0,1]$. Unlike explicit UV mapping, it determines texture coordinates based on the surface normal and the voxel side-plane whose normal is most similar to the surface normal. Choose when continuous parameterization with dynamic scale changes for automatic texture refinement is needed.

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Strengths:** Efficient memory usage through packed face data, consistent texture alignment across adjacent voxels, and reduced texture bind calls via a single atlas [S1, unofficial][S3, unofficial].
- **Limitations:** Limited by atlas size; large numbers of voxel types require larger atlases or texture arrays.
- **When to use:** Standard voxel rendering where deterministic face-to-tile mapping and minimal overdraw are priorities. [G]
- **When not to use:** When continuous surface parameterization or dynamic noise scaling is required. [G]

## Background
This method is commonly used in web-based voxel engines and games, leveraging greedy meshing and visible-face culling to optimize rendering [S1, S3, unofficial]. It is often implemented in JavaScript/TypeScript for browser-based applications [S1, S3, unofficial].

## Sources
[S1] Phase 2: voxel engine com chunks, meshing e edição, https://github.com/EduardoLavall/blockbound/issues/4, fetched 2026-10-26 (unofficial)
[S2] dreamgaussian/dreamgaussian, https://github.com/dreamgaussian/dreamgaussian, fetched 2026-10-27 (unofficial)
[S3] andrewbloese-00/web_voxel_terrain, https://github.com/andrewbloese-00/web_voxel_terrain, fetched 2026-10-27 (unofficial)
