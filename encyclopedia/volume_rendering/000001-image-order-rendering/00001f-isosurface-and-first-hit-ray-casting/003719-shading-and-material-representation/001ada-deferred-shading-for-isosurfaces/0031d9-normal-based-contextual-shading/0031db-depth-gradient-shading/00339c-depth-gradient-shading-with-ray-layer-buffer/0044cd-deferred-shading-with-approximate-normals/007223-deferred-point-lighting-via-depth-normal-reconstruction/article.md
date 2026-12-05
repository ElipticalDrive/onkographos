# Deferred Point Lighting via Depth/Normal Reconstruction

Also called: G-Buffer Lighting, Lightmap Pass

## Overview
A lighting technique that reconstructs world-space position and normals from screen-space depth and normal textures (G-buffers) to calculate per-pixel point light attenuation and diffuse shading [S1, unofficial]. It performs lighting calculations in a deferred pass after geometry rendering, rather than multiplying shading coefficients with fragment color before warping [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:** `DepthTexture` (`sampler2D`, point filtering), `NormalTexture` (`sampler2D`, point filtering), `WorldViewProjection` ($4 \times 4$ matrix), `InvViewProjection` ($4 \times 4$ matrix), `LightPosition` ($float3$), `LightColor` ($float3$), `LightAttenuation` ($float$) [S1, unofficial].
*   **Output:** Final lighting color ($float4$) with alpha set to $1.0$ [S1, unofficial].

**Data Structures**
The method assumes two textures bound to the pixel shader: `depthSampler` for the depth buffer and `normalSampler` for the normal buffer [S1, unofficial].

**Steps**
1.  **Vertex Shader:** Transform the input vertex position by `WorldViewProjection` to obtain the clip-space position [S1, unofficial].
2.  **Vertex Shader:** Pass the clip-space position to the pixel shader as `TEXCOORD0` (labeled `LightPosition` in the source) [S1, unofficial].
3.  **Pixel Shader:** Calculate screen-space texture coordinates from the clip-space position: `texCoord = postProjToScreen(input.LightPosition) + halfPixel()` [S1, unofficial].
4.  **Pixel Shader:** Sample the depth value from the depth map: `depth = tex2D(depthSampler, texCoord)` [S1, unofficial].
5.  **Pixel Shader:** Reconstruct the position vector from UV and depth: `position.x = texCoord.x * 2 - 1; position.y = (1 - texCoord.y) * 2 - 1; position.z = depth.r; position.w = 1.0f` [S1, unofficial].
6.  **Pixel Shader:** Transform the reconstructed position to world space: `position = mul(position, InvViewProjection); position.xyz /= position.w` [S1, unofficial].
7.  **Pixel Shader:** Extract the normal from the normal map and convert it from the $[0, 1]$ range to the $[-1, 1]$ range: `normal = (tex2D(normalSampler, texCoord) - 0.5) * 2` [S1, unofficial].
8.  **Pixel Shader:** Calculate the light direction vector: `lightDirection = normalize(LightPosition - position)` [S1, unofficial].
9.  **Pixel Shader:** Calculate diffuse lighting: `lighting = clamp(dot(normal, lightDirection), 0, 1)` [S1, unofficial].
10. **Pixel Shader:** Calculate point light attenuation: `d = distance(LightPosition, position); att = 1 - pow(d / LightAttenuation, 6)` [S1, unofficial].
11. **Pixel Shader:** Output the final color: `LightColor * lighting * att` with alpha $1$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def deferred_point_lighting(depth_sampler, normal_sampler, inv_view_projection, light_color, light_position, light_attenuation, clip_position, resolution):
    # Convert clip-space [-1,1] to screen [0,1] with half-pixel offset [G]
    screen_uv = ((clip_position.xy + 1.0) * 0.5) + 0.5 / resolution
    # Sample depth
    depth = depth_sampler.sample(screen_uv)
    # Reconstruct NDC position
    ndc = float4(screen_uv.x * 2.0 - 1.0, (1.0 - screen_uv.y) * 2.0 - 1.0, depth.r, 1.0)
    # Transform to world space: world_pos = ndc * InvViewProjection
    world_pos = float4(
        ndc.x * inv_view_projection[0][0] + ndc.y * inv_view_projection[1][0] + ndc.z * inv_view_projection[2][0] + ndc.w * inv_view_projection[3][0],
        ndc.x * inv_view_projection[0][1] + ndc.y * inv_view_projection[1][1] + ndc.z * inv_view_projection[2][1] + ndc.w * inv_view_projection[3][1],
        ndc.x * inv_view_projection[0][2] + ndc.y * inv_view_projection[1][2] + ndc.z * inv_view_projection[2][2] + ndc.w * inv_view_projection[3][2],
        ndc.x * inv_view_projection[0][3] + ndc.y * inv_view_projection[1][3] + ndc.z * inv_view_projection[2][3] + ndc.w * inv_view_projection[3][3]
    )
    world_pos.xyz /= world_pos.w
    # Extract and unpack normal from [0,1] to [-1,1]
    normal = (normal_sampler.sample(screen_uv) - 0.5) * 2.0
    # Lighting calculation
    light_direction = normalize(light_position - world_pos.xyz)
    lighting = clamp(dot(normal, light_direction), 0.0, 1.0)
    d = distance(light_position, world_pos.xyz)
    att = 1.0 - pow(d / light_attenuation, 6.0)
    return float4(light_color * lighting * att, 1.0)
```

**Parameters**
*   `LightAttenuation`: Controls the falloff distance of the point light [S1, unofficial].
*   Typical values are not specified in the sources. [S1, unofficial].

**Edge Cases and Pitfalls**
*   The depth reconstruction assumes linear depth or requires specific handling if depth is non-linear, as `position.z = depth.r` is used directly without inverse projection of depth values [S1, unofficial].

## Operating characteristics
*   Time and memory complexity: Not given in the sources. [S1, unofficial].
*   Measured performance with its hardware, resolution and scene: Not given in the sources. [S1, unofficial].
*   Scaling: Not given in the sources. [S1, unofficial].
*   Strengths and limitations: Not given in the sources. [S1, unofficial].
*   When to use it and when not: Not given in the sources. [S1, unofficial].

## Background
*   Origin (who, when, which paper): The technique is documented in the `MonoGame_VoxelGameEngine` repository by TerryLyons16 [S1, unofficial].
*   History and development: Not given in the sources. [S1, unofficial].
*   Where it is used: Not given in the sources. [S1, unofficial].

## Sources
[S1] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
