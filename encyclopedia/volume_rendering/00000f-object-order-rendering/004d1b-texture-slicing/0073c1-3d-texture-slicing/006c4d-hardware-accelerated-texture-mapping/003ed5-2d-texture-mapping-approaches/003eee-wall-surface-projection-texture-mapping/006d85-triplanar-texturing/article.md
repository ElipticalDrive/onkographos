# Triplanar Texturing

Also called: ApplyTriplanarTexturing, TriPlanar, TriPlanarBump

## Overview
Triplanar texturing projects 2D textures onto a 3D surface from three orthogonal axes (X, Y, Z) and blends the results based on the surface normal, thereby avoiding UV mapping artifacts [S1, S2, unofficial]. It eliminates the need for explicit texture coordinates, making it suitable for procedural terrain and complex meshes where UV unwrapping is difficult [S1, S2, unofficial].

## How it works
**Inputs:**
- World-space position ($P_{WS}$) and world-space normal ($N_{WS}$) of the surface point [S1, S2, unofficial].
- Texture sets for Albedo, Normal, Metallic, Occlusion, Height, and Smoothness (MOHS) for each axis [S1, unofficial].
- Parameters: `_CoordinateScaling`, `_Tiling`, `_BlendOffset`, `_BlendHeightStrength`, `_BlendExponent`, `_Shininess` [S1, S2, unofficial].

**Outputs:**
- Final Albedo color [S1, S2, unofficial].
- Final Normal vector [S1, S2, unofficial].
- Final Metallic, Occlusion, Height, and Smoothness values [S1, S2, unofficial].

**Data Structures:**
The implementation uses two primary structures to manage intermediate data:
1. `TriplanarUVs`: Contains `float2 x`, `float2 y`, `float2 z` representing the 2D texture coordinates for each projection axis [S1, unofficial].
2. `TriplanarData`: Contains `half4 albedo`, `half3 normalWS`, `half metallic`, `half occlusion`, `half height`, `half smoothness` [S1, unofficial].

**Step-by-Step Method:**

1. **Calculate Triplanar UVs:**
   Compute the 2D coordinates for each axis based on the world-space position [S1, S2, unofficial]. The position components are scaled by `_CoordinateScaling` and multiplied by `_Tiling` [S1, S2, unofficial]. The `frac()` function is applied to ensure periodicity [S1, S2, unofficial].
   - X-axis UVs ($UV_x$): Derived from $P_{WS}.yz$ [S1, S2, unofficial].
   - Y-axis UVs ($UV_y$): Derived from $P_{WS}.xz$ [S1, S2, unofficial].
   - Z-axis UVs ($UV_z$): Derived from $P_{WS}.xy$ [S1, S2, unofficial].
   *Signs are adjusted for mirrored mapping, and offsets are added to prevent repetitions [S1, unofficial].*

2. **Calculate Projection Weights:**
   Determine the influence of each axis based on the surface normal [S1, S2, unofficial].
   - Compute `projNormal`:
     $$ \text{projNormal} = \text{saturate}(\text{pow}(N_{WS} \times 1.4, 4)) $$
     [S2, unofficial].
   - Alternatively, weights are derived from absolute normal components, adjusted by `_BlendOffset`, blended with height using `_BlendHeightStrength`, raised to `_BlendExponent`, and normalized [S1, unofficial].

3. **Sample Textures:**
   Sample the texture maps for each axis using the calculated UVs [S1, S2, unofficial].
   - **Albedo:** Sample Albedo textures for X, Y, and Z axes [S1, S2, unofficial].
   - **Normals:** Sample Normal textures for X, Y, and Z axes. Unpack normal vectors from their storage format to [-1, 1] [S1, S2, unofficial].
   - **MOHS:** Sample Metallic, Occlusion, Height, and Smoothness textures for all three axes [S1, unofficial].
   - **Y-Axis Selection:** Select the "Top" texture if $N_{WS}.y > 0$, otherwise select the "Bottom" texture [S2, unofficial].

4. **Blend Albedo:**
   Combine the albedo samples using the projection weights [S2, unofficial].
   - Start with the Z-axis albedo ($A_z$).
   - Lerp with X-axis albedo ($A_x$) using weight `projNormal.x`:
     $$ A_{xz} = \text{lerp}(A_z, A_x, \text{projNormal}.x) $$
   - Lerp with Y-axis albedo ($A_y$) using weight `projNormal.y`:
     $$ A_{final} = \text{lerp}(A_{xz}, A_y, \text{projNormal}.y) $$

5. **Blend Normals (TriplanarBump):**
   Combine normal vectors using the projection weights [S2, unofficial].
   - Let $N_x, N_y, N_z$ be the unpacked normal vectors.
   - Lerp Z and X:
     $$ N_{zx} = \text{lerp}(N_z, N_x, \text{projNormal}.z) $$
   - Lerp result with Y:
     $$ N_{final} = \text{lerp}(N_{zx}, N_y, \text{projNormal}.x) $$
   - Normalize the result [G].

6. **Blend MOHS Properties:**
   Blend Metallic, Occlusion, Height, and Smoothness using the triplanar weights [S1, unofficial].
   - Calculate weights $W_x, W_y, W_z$ based on $N_{WS}$ and optional height data [S1, unofficial].
   - Normalize weights:
     $$ W_{sum} = W_x + W_y + W_z $$
     $$ W_x' = W_x / W_{sum}, \quad W_y' = W_y / W_{sum}, \quad W_z' = W_z / W_{sum} $$
   - Blend each property $P$ (Metallic, Occlusion, Height, Smoothness):
     $$ P_{final} = P_x \times W_x' + P_y \times W_y' + P_z \times W_z' $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_triplanar_texturing(position_ws, normal_ws, textures, params):
    # 1. Calculate UVs
    # X-axis projects onto YZ plane, Y-axis onto XZ, Z-axis onto XY
    uv_x = frac((position_ws.yz * params['CoordinateScaling']) * params['Tiling'])
    uv_y = frac((position_ws.xz * params['CoordinateScaling']) * params['Tiling'])
    uv_z = frac((position_ws.xy * params['CoordinateScaling']) * params['Tiling'])
    # Adjust signs for mirrored mapping and add offsets to prevent repetition [S1, unofficial]

    # 2. Calculate Weights
    # Method from [S2, unofficial]
    proj_normal = saturate(pow(normal_ws * 1.4, 4))
    # Alternative method from [S1, unofficial]:
    # abs_normal = abs(normal_ws)
    # weights = abs_normal - params['BlendOffset']
    # if params['BlendHeightStrength'] > 0:
    #     weights = lerp(weights, params['HeightData'], params['BlendHeightStrength'])
    # weights = pow(weights, params['BlendExponent'])
    # weights = weights / sum(weights)

    # 3. Sample Textures
    # Y-axis selection based on normal direction [S2, unofficial]
    y_idx = 0 if normal_ws.y > 0 else 1
    albedo_x = sample_texture(textures['albedo'][0], uv_x)
    albedo_y = sample_texture(textures['albedo'][y_idx], uv_y)
    albedo_z = sample_texture(textures['albedo'][2], uv_z)

    normal_x = unpack_normal(sample_texture(textures['normal'][0], uv_x))
    normal_y = unpack_normal(sample_texture(textures['normal'][y_idx], uv_y))
    normal_z = unpack_normal(sample_texture(textures['normal'][2], uv_z))

    metallic_x = sample_texture(textures['metallic'][0], uv_x)
    metallic_y = sample_texture(textures['metallic'][y_idx], uv_y)
    metallic_z = sample_texture(textures['metallic'][2], uv_z)

    occlusion_x = sample_texture(textures['occlusion'][0], uv_x)
    occlusion_y = sample_texture(textures['occlusion'][y_idx], uv_y)
    occlusion_z = sample_texture(textures['occlusion'][2], uv_z)

    height_x = sample_texture(textures['height'][0], uv_x)
    height_y = sample_texture(textures['height'][y_idx], uv_y)
    height_z = sample_texture(textures['height'][2], uv_z)

    smoothness_x = sample_texture(textures['smoothness'][0], uv_x)
    smoothness_y = sample_texture(textures['smoothness'][y_idx], uv_y)
    smoothness_z = sample_texture(textures['smoothness'][2], uv_z)

    # 4. Blend Albedo [S2, unofficial]
    albedo_xz = lerp(albedo_z, albedo_x, proj_normal.x)
    albedo_final = lerp(albedo_xz, albedo_y, proj_normal.y)

    # 5. Blend Normals [S2, unofficial]
    normal_zx = lerp(normal_z, normal_x, proj_normal.z)
    normal_final = lerp(normal_zx, normal_y, proj_normal.x)
    normal_final = normalize(normal_final)

    # 6. Blend MOHS [S1, unofficial]
    metallic_final = metallic_x * proj_normal.x + metallic_y * proj_normal.y + metallic_z * proj_normal.z
    occlusion_final = occlusion_x * proj_normal.x + occlusion_y * proj_normal.y + occlusion_z * proj_normal.z
    height_final = height_x * proj_normal.x + height_y * proj_normal.y + height_z * proj_normal.z
    smoothness_final = smoothness_x * proj_normal.x + smoothness_y * proj_normal.y + smoothness_z * proj_normal.z

    return {
        'albedo': albedo_final,
        'normal': normal_final,
        'metallic': metallic_final,
        'occlusion': occlusion_final,
        'height': height_final,
        'smoothness': smoothness_final
    }

def frac(x):
    return x - floor(x)

def sample_texture(tex, uv):
    # Standard texture sampling [G]
    pass

def unpack_normal(n):
    # Convert RGB [0,1] to normal [-1,1] [G]
    return 2.0 * n - 1.0

def saturate(x):
    return max(0.0, min(1.0, x))

def lerp(a, b, t):
    return a + t * (b - a)

def normalize(v):
    return v / length(v)
```

**Edge Cases and Pitfalls:**
- **Zero Weights:** If the normal is perfectly aligned with an axis, other weights may become zero. Ensure normalization of weights if using the absolute-normal method to avoid division by zero or zero-weight artifacts [S1, unofficial].
- **Normal Unpacking:** Incorrect unpacking of normal maps will cause visual artifacts [S1, unofficial].
- **Mirrored Mapping:** For seamless tiling, mirrored mapping may be required to avoid seams at texture boundaries. Signs of UVs must be adjusted accordingly [S1, unofficial].
- **Y-Axis Direction:** The Y-axis texture selection (Top vs. Bottom) depends on the normal's Y component [S2, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel, involving a fixed number of texture samples and arithmetic operations. Not given in the sources.
- **Memory Complexity:** $O(1)$ additional memory per pixel for intermediate UVs and weights. Texture memory usage depends on the number of texture sets (3x per property). Not given in the sources.
- **Strengths:** No UV seams, works on any geometry, easy to tile procedurally. Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to Use:** Procedural terrain, organic models, or scenarios where UV unwrapping is impractical [S1, S2, unofficial].
- **When Not to Use:** Not given in the sources.

## Background
Triplanar texturing is a technique used in procedural generation and real-time rendering to apply textures to 3D surfaces without explicit UV coordinates [S1, S2, unofficial]. It is implemented in Unity-based projects such as Tuntenfisch/Voxels and theSoenke/ProceduralTerrain [S1, S2, unofficial].

## Sources
[S1] Tantenfisch/Voxels, https://github.com/Tantenfisch/Voxels, fetched 2026-10-26 (unofficial)
[S2] theSoenke/ProceduralTerrain, https://github.com/theSoenke/ProceduralTerrain, fetched 2026-10-27 (unofficial)
