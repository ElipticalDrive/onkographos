# Reflective Shadow Maps

Also called: Depth Shader

## Overview
Reflective Shadow Maps (RSM) approximate single-bounce indirect illumination by treating surface texels from a light-space depth map as virtual point lights [S1, unofficial]. Unlike standard shadow mapping which only determines occlusion, RSM stores geometric and photometric data (depth, normal, albedo) to enable screen-space splatting of indirect light [S1, unofficial]. It is distinguished from Light Propagation Volumes (LPV) by its reliance on screen-space splatting rather than 3D voxel grid propagation [S1, unofficial].

## How it works
The method consists of two primary passes: a shadow map generation pass and a final shading pass [S1, unofficial].

### Inputs and Outputs
**Inputs:**
*   Scene geometry and material properties [S1, unofficial].
*   Light position and orientation (view matrix) [S1, unofficial].
*   Light projection matrix [S1, unofficial].

**Outputs:**
*   **Shadow Texture (COLOR0):** A texture storing geometry data [S2, unofficial].
*   **Color Texture (COLOR1):** A texture storing fragment color/albedo [S2, unofficial].

### Data Structures
The fragment shader outputs a structure `f2a` [S2, unofficial]:
*   `COLOR0`: `float4(world_normal, depth)`
    *   `world_normal`: The surface normal in world space (xyz).
    *   `depth`: The depth value, transformed to a specific range.
*   `COLOR1`: `float4(color)`
    *   `color`: The fragment color (albedo * direct illumination) (rgb), with alpha typically unused or set to 1.0.

### Steps

1.  **Direct Lighting Pass (Shadow Map Generation):**
    Render the scene from the light's point of view [S1, unofficial].
    *   **Vertex Shader:**
        1.  Transform vertex position to clip space.
        2.  Transform vertex normal to world space [S2, unofficial].
    *   **Fragment Shader:**
        1.  Calculate depth.
        2.  If `UNITY_REVERSED_Z` is **not** defined:
            $$depth_{out} = depth_{raw} \times 64 - 63.5$$
        3.  If `UNITY_REVERSED_Z` is defined:
            $$depth_{out} = 0.5 - depth_{raw} \times 64$$
            This maps the depth to the range $[-0.5, 0.5]$ [S2, unofficial].
        4.  Output `float4(world_normal, depth_{out})` to `COLOR0` [S2, unofficial].
        5.  Output `tex2D(_MainTex, uv) * _Color` to `COLOR1` [S2, unofficial].

2.  **Final Shading Pass (Indirect Illumination):**
    Treat the texels of the generated shadow map as point lights to provide single-bounce indirect illumination [S1, unofficial].
    *   **Optimization (Screen-Space Splatting):**
        Instead of tracing rays from every pixel, reverse the processing: create several virtual lights based on the entire map and splat them in screen-space [S1, unofficial].
        *   Iterate through selected texels of the RSM [S1, unofficial].
        *   For each texel, reconstruct the world position and normal from the stored data [G].
        *   Project the virtual light's contribution onto the screen-space geometry [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_shadow_map(scene_vertices, light_view_matrix, light_proj_matrix, main_texture, material_color):
    shadow_texture = []
    color_texture = []
    for vertex in scene_vertices:
        # Vertex shader: transform to clip space and world space
        clip_pos = vertex.position * light_proj_matrix * light_view_matrix
        world_normal = vertex.normal * light_view_matrix
        
        # Fragment shader: calculate depth
        depth_raw = clip_pos.z / clip_pos.w
        
        # Depth mapping to [-0.5, 0.5]
        if not UNITY_REVERSED_Z:
            depth_out = depth_raw * 64.0 - 63.5
        else:
            depth_out = 0.5 - depth_raw * 64.0
            
        # Output to COLOR0 and COLOR1
        shadow_texture.append([world_normal.x, world_normal.y, world_normal.z, depth_out])
        color_texture.append(main_texture[vertex.uv] * material_color)
    return shadow_texture, color_texture

def apply_reflective_shadow_map(shadow_texture, color_texture, screen_geometry):
    indirect_light = [0.0, 0.0, 0.0]
    # Heuristic: Select a subset of texels to avoid excessive performance cost [S1, unofficial]
    # Note: The sources do not specify the exact heuristic for texel selection.
    selected_indices = [i for i in range(len(shadow_texture)) if i % 4 == 0]
    
    for i in selected_indices:
        normal = shadow_texture[i][:3]
        depth = shadow_texture[i][3]
        color = color_texture[i][:3]
        
        # Reconstruct world position from depth and screen coordinates
        # Note: The sources do not specify the exact reconstruction math.
        # world_pos = reconstruct_world_position(depth, screen_coords, proj_matrix)
        
        # Project virtual light's contribution onto screen-space geometry
        # Note: The sources do not specify the exact splatting math.
        # contribution = calculate_point_light_contribution(world_pos, color, normal, target_pos, target_normal)
        indirect_light = [indirect_light[j] + color[j] for j in range(3)]
    return indirect_light
```

### Parameters and Typical Values
*   **Texel Selection:** Not all texels are used. Heuristics are required to choose regions of the map to maintain performance [S1, unofficial].
*   **Light Count:** The number of virtual lights created from the map must be sufficient to prevent temporal stability issues [S1, unofficial].

### Edge Cases and Pitfalls
*   **Performance:** Using all texels leads to excessive performance cost [S1, unofficial].
*   **Temporal Stability:** An insufficient number of lights causes flickering when lights or the camera move [S1, unofficial].
*   **Depth Precision:** The specific depth transformation formulas ($64x - 63.5$) are critical for maintaining precision in the $[-0.5, 0.5]$ range [S2, unofficial].

## Subtopics

### Beer Shadow Maps
A shadowing mode that uses cascaded shadow maps to support far shadow distances for clouds and casting shadows on the ground [S3]. It is faster but less accurate than ray-marched shadows and lacks volumetric self-shadow color [S3]. It is recommended for console platforms (Xbox One, PlayStation 4) or systems with similar specifications [S3]. Parameters include `Cloud Shadow Ray Sample Count Scale` (drives generation), `Cloud Shadow Map Resolution Scale` (drives resolution/performance), and `Cloud Shadow Extent` (reduces radius to focus resolution) [S3].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. Performance cost increases significantly if all texels are processed, requiring heuristics to select regions [S1, unofficial].
*   **Memory Complexity:** Requires two textures per light (COLOR0 for geometry/depth, COLOR1 for color) [S2, unofficial].
*   **Strengths:** Efficient approximation of single-bounce indirect illumination; integrates with existing shadow mapping infrastructure [S1, unofficial].
*   **Limitations:** Limited to single-bounce indirect light; suffers from flickering if the number of virtual lights is insufficient [S1, unofficial].
*   **When to use:** Real-time scenes requiring approximate single-bounce indirect illumination [S1, unofficial].
*   **When not to use:** Scenes requiring multi-bounce indirect illumination or high-accuracy volumetric shadows [S1, unofficial].

## Background
The technique was inspired by Tabellion and Lamorlette's work in *Shrek 2*, which stored direct lighting results in textures to create one-bounce indirect lighting [S1, unofficial]. Dachsbacher and Stamminger formalized this as Reflective Shadow Maps, rendering from the light's perspective and treating texels as point lights [S1, unofficial]. The method is often used as an input for Light Propagation Volumes (LPV) to inject lighting into 3D cells [S1, unofficial].

## Sources
[S1] Real-Time Ray Traced Voxel Global Illumination, https://doi.org/10.34626/0vdq-7m27, fetched 2026-10-26 (unofficial)
[S2] arigo/LPVTest, https://github.com/arigo/LPVTest, fetched 2026-10-27 (unofficial)
[S3] Volumetric Cloud Component in Unreal Engine | Unreal Engine 5.8 Documentation | Epic Developer Community, https://dev.epicgames.com/documentation/en-us/unreal-engine/volumetric-cloud-component-in-unreal-engine, fetched 2026-10-30
