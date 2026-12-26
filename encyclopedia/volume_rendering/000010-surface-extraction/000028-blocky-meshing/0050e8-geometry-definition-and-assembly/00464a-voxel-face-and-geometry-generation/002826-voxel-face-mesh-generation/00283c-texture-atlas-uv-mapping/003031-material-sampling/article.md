# Material Sampling

Also called: faceUV

## Overview
Material Sampling maps block identifiers to specific texture samplers and computes UV coordinates based on the face normal to support atlased textures in voxel rendering [S1, unofficial]. It differs from its parent, Texture Atlas UV Mapping, by implementing block-type-dependent texture selection and per-cell variation rather than just geometric UV projection [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** Block ID (integer), local position within the voxel (`localPos`, `vec3`), face normal (`faceNormal`, `vec3`), cell coordinates (`cell`, `ivec3`), texture atlas samplers (`samplerGrass`, `samplerGrassSide`, `samplerDirt`, `samplerStone`, `samplerWood`, `samplerWoodSide`, `samplerLeaves`), `tileScale` (float), and `atlasLod` (float) [S1, unofficial].
*   **Outputs:** Albedo color (`vec3`) [S1, unofficial].

**Data Structures**
*   **Texture Samplers:** A set of `sampler2D` uniforms corresponding to atlas regions [S1, unofficial].
*   **Parameters:** `tileScale` scales UV coordinates; `atlasLod` is fixed at `0.0` to disable mip-map selection [S1, unofficial].

**Steps**
1.  **Compute UV Coordinates:** Determine the 2D UV coordinates based on the dominant axis of the face normal using the `faceUV` logic [S1, unofficial].
    *   If $|normal.x| > 0.5$: $uv = (z, y) \times tileScale$ [S1, unofficial].
    *   Else if $|normal.y| > 0.5$: $uv = (x, z) \times tileScale$ [S1, unofficial].
    *   Else: $uv = (x, y) \times tileScale$ [S1, unofficial].
2.  **Select Sampler and Apply Block Logic:** Based on the Block ID, select the appropriate sampling function [S1, unofficial].
    *   **Grass (ID 1):**
        *   If $normal.y > 0$: Sample `samplerGrass` (top) and tint by mixing with a fixed "grass side green" pixel [S1, unofficial].
        *   If $normal.y < 0$: Sample `samplerDirt` [S1, unofficial].
        *   Otherwise (side faces): Sample `samplerGrassSide` [S1, unofficial].
    *   **Leaves (ID 5):**
        *   Sample `samplerLeaves` [S1, unofficial].
        *   Apply brightness variation using a hash function of cell coordinates [S1, unofficial].
        *   Darken if $abs(normal.y) > 0.5$ and $normal.y < 0.0$ [S1, unofficial].
        *   Mix the result with the "grass side green" pixel [S1, unofficial].
    *   **Wood (ID 4):**
        *   If $normal.y \neq 0.0$: Sample `samplerWood` (top/bottom) [S1, unofficial].
        *   Otherwise: Sample `samplerWoodSide` (sides) [S1, unofficial].
    *   **Other Blocks:** Sample corresponding static textures (e.g., Stone, Dirt) using the computed UVs [S1, unofficial].

**Formulas**
*   **UV Projection:**
    $$
    uv = \begin{cases} 
    (localPos.z, localPos.y) \cdot tileScale & \text{if } |normal.x| > 0.5 \\
    (localPos.x, localPos.z) \cdot tileScale & \text{if } |normal.y| > 0.5 \\
    (localPos.x, localPos.y) \cdot tileScale & \text{otherwise}
    \end{cases}
    $$ [S1, unofficial]
*   **Leaf Variation:**
    $$ v = hash12(vec2(cell.x \cdot 0.17, cell.y \cdot 0.29)) $$ [S1, unofficial]
    $$ base = base \cdot (0.82 + 0.28 \cdot v) $$ [S1, unofficial]
    $$ \text{if } (abs(normal.y) > 0.5 \land normal.y < 0.0) \quad base = base \cdot 0.70 $$ [S1, unofficial]
    $$ base = mix(base, grassGreen \cdot length(base), 0.72) $$ [S1, unofficial]
*   **Grass Top Tint:**
    $$ result = mix(top, top \cdot tint, 0.92) $$ [S1, unofficial]

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def texture_fetch(sampler, uv, lod):
    # Standard texture lookup operation
    return sampler.sample(uv, lod).rgb

def hash12(v):
    # Standard GLSL hash implementation [G]
    return fract(sin(dot(v, vec2(12.9898, 78.233))) * 43758.5453)

def fetch_grass_side_green_pixel(sampler_grass_side):
    uv = vec2(110.0 / 256.0, 222.0 / 256.0)
    return texture_fetch(sampler_grass_side, uv, 0.0)

def sample_block_material(block_id, local_pos, face_normal, cell, tile_scale, atlas_lod,
                          sampler_grass, sampler_grass_side, sampler_dirt,
                          sampler_wood, sampler_wood_side, sampler_leaves, sampler_fallback):
    # Step 1: Compute UV coordinates based on dominant normal axis
    if abs(face_normal.x) > 0.5:
        uv = vec2(local_pos.z, local_pos.y) * tile_scale
    elif abs(face_normal.y) > 0.5:
        uv = vec2(local_pos.x, local_pos.z) * tile_scale
    else:
        uv = vec2(local_pos.x, local_pos.y) * tile_scale

    # Step 2: Sample based on block ID
    if block_id == 1:  # Grass
        if face_normal.y > 0.0:
            top = texture_fetch(sampler_grass, uv, atlas_lod)
            tint = fetch_grass_side_green_pixel(sampler_grass_side)
            result = mix(top, top * tint, 0.92)
            return clamp(result, 0.0, 1.0)
        elif -face_normal.y > 0.0:
            return texture_fetch(sampler_dirt, uv, atlas_lod)
        else:
            return texture_fetch(sampler_grass_side, uv, atlas_lod)

    elif block_id == 5:  # Leaves
        base = texture_fetch(sampler_leaves, uv, atlas_lod)
        v = hash12(vec2(float(cell.x) * 0.17, float(cell.y) * 0.29))
        base = base * (0.82 + 0.28 * v)
        if abs(face_normal.y) > 0.5 and face_normal.y < 0.0:
            base = base * 0.70
        grass_green = fetch_grass_side_green_pixel(sampler_grass_side)
        base = mix(base, grass_green * length(base), 0.72)
        return base

    elif block_id == 4:  # Wood
        if face_normal.y != 0.0:
            return texture_fetch(sampler_wood, uv, atlas_lod)
        else:
            return texture_fetch(sampler_wood_side, uv, atlas_lod)

    else:
        # Fallback for other blocks (Stone, Dirt, etc.)
        return texture_fetch(sampler_fallback, uv, atlas_lod)
```

**Edge Cases and Pitfalls**
*   **Mipmapping:** `atlasLod` is fixed to `0.0`, disabling mip-map selection [S1, unofficial].
*   **Normal Fallback:** If the start-voxel normal is inaccurate (e.g., interior origin), the face selection may be incorrect; a fallback of `(0,1,0)` is used in some contexts but may be inaccurate [S1, unofficial].
*   **Boundary Conditions:** The `faceUV` function uses strict thresholds ($> 0.5$) [S1, unofficial]. Normals exactly on axes (e.g., `(1,0,0)`) satisfy the first condition ($|normal.x| > 0.5$) and route to the X-dominant UV projection [S1, unofficial].

## Subtopics

### Texture Atlas with Shader Wrapping
This variant addresses the limitation of hardware texture sampling on flat 2D atlases [S2, unofficial]. It requires splitting vertices shared by multiple block types and assigning distinct texture coordinates (top-left corner of the atlas region or array index) to each vertex copy [S2, unofficial]. The shader must manually perform texture wrapping math because hardware sampling cannot handle arbitrary atlas regions directly [S2, unofficial].

### Procedural Seamless PBR Texture Generation
This variant extends material sampling to generate procedural PBR textures (Albedo, Normal with tangent perturbations, Roughness/Metallic) for a specific set of feudal voxel blocks (Stone, Dirt, Grass, Oak Log, Oak Planks, Cobblestone, Brick, Sand, Water, Iron Ore, Gold Ore) [S3, unofficial]. These are packed into a unified PBR Texture Atlas and combined with triplanar shading to eliminate vertical stretching [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per fragment, involving a few comparisons, a hash lookup, and texture fetches [G].
*   **Strengths:** Efficient single-pass material application; supports visual variation (leaves) and directional textures (grass/wood) without complex geometry changes [G].
*   **Limitations:** Fixed LOD disables mipmaps [S1, unofficial].
*   **When to use:** When rendering voxel worlds with distinct block types that require different textures on different faces (e.g., grass, logs) and performance is critical [G].

## Background
The method originates from GLSL voxel world shaders, specifically those utilizing Hermite smoothing and trilinear interpolation for terrain generation [S1, unofficial]. The specific implementation details (hash values, UV coordinates) are derived from community-maintained repositories [S1, unofficial].

## Sources
[S1] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S2] Texturing different block types on an optimized voxel mesh, https://gamedev.stackexchange.com/questions/185036, fetched 2026-10-30 (unofficial)
[S3] feat(milestone-31): Implement Realistic PBR Voxel Textures, Triplanar Shader, Structural Load Physics & Atmospheric Realism, https://github.com/dilmurodmuxsinjonov/my-game/issues/21, fetched 2026-10-27 (unofficial)
