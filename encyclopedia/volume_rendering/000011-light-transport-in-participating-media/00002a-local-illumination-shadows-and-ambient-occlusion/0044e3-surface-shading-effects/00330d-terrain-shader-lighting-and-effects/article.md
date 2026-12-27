# Terrain Shader Lighting and Effects


## Overview
This method provides real-time lighting for voxel-based terrain rendered as chunk meshes, combining baked vertex colors with dynamic global and local illumination [S1, unofficial]. It solves the problem of achieving visually rich terrain appearance in voxel engines by blending face-dependent directional shading, soft shadows from spherical occluders, and point light attenuation, while applying post-processing effects like grid overlays and mode-switch visual rings [S1, unofficial]. It differs from pure volume rendering methods by operating on discrete surface normals of meshed chunks rather than continuous volume gradients, and from simple ambient occlusion methods by including explicit directional face shading and soft shadowing calculations [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Vertex Inputs:** `vertexPosition` (vec3), `vertexNormal` (vec3), `vertexColor` (vec4, where RGB is albedo and A is a mode-switch factor) [S1, unofficial].
*   **Uniforms:** Model matrix `matModel`, MVP matrix `mvp`, `sunDirection` (vec3), `sunColor` (vec3), `ambientColor` (vec3), `cameraPosition` (vec3), `fogColor` (vec3), `fogStart` (float), `fogEnd` (float), `occluders` (array of vec4, xyz=center, w=radius), `pointLights` (array of vec4, xyz=position, w=range), `pointLightColors` (array of vec4), `waveCenter` (vec3), `waveRadius` (float), `waveWidth` (float), `waveStrength` (float), `waveColor` (vec3), `gridSpacing` (float), `gridStrength` (float), `worldShade` (float) [S1, unofficial].
*   **Constants:** `MAX_OCCLUDERS = 8`, `MAX_POINT_LIGHTS = 8` [S1, unofficial].
*   **Output:** Fragment color (vec3) [S1, unofficial].

**Data Structures:**
*   **Occluders:** Array of 8 `vec4` structures. Each `vec4` represents a spherical occluder: `xyz` is the center position, `w` is the radius [S1, unofficial].
*   **Point Lights:** Array of 8 `vec4` structures. Each `vec4` represents a point light: `xyz` is the position, `w` is the maximum range [S1, unofficial].
*   **Point Light Colors:** Array of 8 `vec4` structures. Each `vec4` stores the color of the corresponding point light [S1, unofficial].

**Steps:**
1.  **Vertex Shader Processing:** Transform the vertex position to clip space: `gl_Position = mvp * vec4(vertexPosition, 1.0)` [S1, unofficial]. Transform the vertex normal to world space: `fragNormal = mat3(matModel) * vertexNormal` [S1, unofficial]. Pass the vertex position to world space: `fragPosition = vec3(matModel * vec4(vertexPosition, 1.0))` [S1, unofficial]. Pass the vertex color: `fragColor = vertexColor` [S1, unofficial].
2.  **Directional Face Shading:** Compute a directional shade factor based on the surface normal `n` (normalized `fragNormal`) [S1, unofficial]. The factor blends face shades based on squared normal components, making top faces brighter and bottom faces darker [S1, unofficial].
3.  **Sun Visibility and Shadowing:** Initialize `sunVisibility = 1.0` [S1, unofficial]. For each occluder, compute `toSun = -sunDirection` [S1, unofficial]. Compute `relative = occluder.xyz - fragPosition` [S1, unofficial]. Compute `along = dot(relative, toSun)` [S1, unofficial]. If `along <= 0.0`, the occluder is behind the surface; skip [S1, unofficial]. Compute perpendicular distance: `perpendicular = length(relative - toSun * along)` [S1, unofficial]. Apply soft edge shadowing using `smoothstep(occluder.w * 0.80, occluder.w * 1.20, perpendicular)` to account for sun disc size [S1, unofficial]. The accumulation of shadow factors across multiple occluders is implementation-specific [G].
4.  **Point Light Attenuation:** Initialize `pointLightSum = vec3(0.0)` [S1, unofficial]. For each point light, compute `distance = length(light.xyz - fragPosition)` [S1, unofficial]. If `distance >= range`, skip [S1, unofficial]. Compute attenuation as `(1.0 - distance / range)^2` to ensure zero at range limit [S1, unofficial]. Compute light direction: `toLight = normalize(light.xyz - fragPosition)` [S1, unofficial]. Compute Lambertian term: `lambert = max(dot(normalize(fragNormal), toLight / max(distance, 0.0001)), 0.0)` [S1, unofficial]. Add `color * lambert * attenuation` to sum [S1, unofficial].
5.  **Final Color Composition:** Normalize `fragNormal` [S1, unofficial]. Compute albedo as `fragColor.rgb * mix(1.0, directionalShade(normal), worldShade)` [S1, unofficial]. Compute diffuse sunlight `max(dot(normal, -sunDirection), 0.0)` modulated by sun visibility [S1, unofficial]. Add ambient and point lights [S1, unofficial]. Mix between lit and self-lit based on vertex alpha: `mix(lit, albedo, fragColor.a)` [S1, unofficial].
6.  **Grid Overlay:** If `gridStrength > 0.0`, compute `p = fragPosition / gridSpacing` [S1, unofficial]. Compute `w = max(fwidth(p), 1e-4)` [S1, unofficial]. Compute `g = abs(fract(p - 0.5) - 0.5) / w + abs(normal) * 10.0` [S1, unofficial]. Compute line mask `line = clamp(1.0 - min(min(g.x, g.y), g.z), 0.0, 1.0)` [S1, unofficial]. Fade with distance `near = 1.0 - smoothstep(6.0, 14.0, eyeDistance)` [S1, unofficial]. Apply: `color *= 1.0 - 0.16 * line * near * gridStrength` [S1, unofficial].
7.  **Mode-Switch Wave:** If `waveStrength > 0.0`, compute distance `d = length(fragPosition.xz - waveCenter.xz)` [S1, unofficial]. Compute band `1.0 - smoothstep(0.0, width, abs(d - waveRadius))` [S1, unofficial]. Compute rim lighting `pow(1.0 - max(dot(normal, toEye), 0.0), 2.0)` [S1, unofficial]. Add `waveColor * band * waveStrength * (0.3 + 0.5 * rim)` [S1, unofficial]. Mute outside terrain by mixing with luminance `dot(color, vec3(0.299, 0.587, 0.114))` using `smoothstep(waveRadius, waveRadius + width, d)` [S1, unofficial]. The exact composition order is implementation-specific [G].
8.  **Exponential Fog:** Compute `fog = smoothstep(fogStart, fogEnd, eyeDistance)` [S1, unofficial]. Mix color with fog color: `color = mix(color, fogColor, fog)` [S1, unofficial].

**Formulas:**
*   Directional shade: `shade = n.x^2 * 0.80 + n.z^2 * 0.72 + n.y^2 * (n.y > 0.0 ? 1.00 : 0.55)`, where `n` is the surface normal [S1, unofficial].
*   Point light attenuation: `attenuation = (1.0 - distance / range)^2` [S1, unofficial].
*   Grid line mask: `line = clamp(1.0 - min(min(g.x, g.y), g.z), 0.0, 1.0)` [S1, unofficial].
*   Rim lighting: `rim = pow(1.0 - max(dot(normal, toEye), 0.0), 2.0)` [S1, unofficial].
*   Fog factor: `fog = smoothstep(fogStart, fogEnd, eyeDistance)` [S1, unofficial].

**Parameters:**
*   `MAX_OCCLUDERS = 8`, `MAX_POINT_LIGHTS = 8` [S1, unofficial].
*   `gridSpacing`, `gridStrength`, `waveRadius`, `waveWidth`, `waveStrength`, `fogStart`, `fogEnd`, `worldShade` are runtime uniforms [S1, unofficial].
*   Typical values are not given in the sources.

**Edge Cases and Pitfalls:**
*   Division by zero in Lambertian term is guarded by `max(distance, 0.0001)` [S1, unofficial].
*   `fwidth(p)` requires fragment shader derivative context; if unavailable, substitute with screen-space pixel size approximation [G].
*   Degenerate normals or zero-length vectors should be normalized before dot products to avoid NaN propagation [G].
*   Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def terrain_shader_lighting_effects(
    vertex_position, vertex_normal, vertex_color,
    mvp, mat_model, sun_direction, sun_color, ambient_color,
    camera_position, fog_color, fog_start, fog_end,
    occluders, point_lights, point_light_colors,
    wave_center, wave_radius, wave_width, wave_strength, wave_color,
    grid_spacing, grid_strength, world_shade
):
    # Vertex Shader
    gl_position = mvp * vec4(vertex_position, 1.0)
    frag_normal = mat3(mat_model) * vertex_normal
    frag_position = vec3(mat_model * vec4(vertex_position, 1.0))
    frag_color = vertex_color

    # Directional Face Shading
    n = normalize(frag_normal)
    shade = n.x**2 * 0.80 + n.z**2 * 0.72 + n.y**2 * (1.0 if n.y > 0.0 else 0.55)

    # Sun Visibility
    sun_visibility = 1.0
    to_sun = -sun_direction
    for occluder in occluders:
        relative = vec3(occluder[0], occluder[1], occluder[2]) - frag_position
        along = dot(relative, to_sun)
        if along <= 0.0:
            continue
        perpendicular = length(relative - to_sun * along)
        shadow = smoothstep(occluder[3] * 0.80, occluder[3] * 1.20, perpendicular)
        sun_visibility *= (1.0 - shadow)

    # Point Light Attenuation
    point_light_sum = vec3(0.0)
    for i, light in enumerate(point_lights):
        distance = length(vec3(light[0], light[1], light[2]) - frag_position)
        range_limit = light[3]
        if distance >= range_limit:
            continue
        attenuation = (1.0 - distance / range_limit)**2
        to_light = normalize(vec3(light[0], light[1], light[2]) - frag_position)
        lambert = max(dot(n, to_light / max(distance, 0.0001)), 0.0)
        point_light_sum += vec3(point_light_colors[i][0], point_light_colors[i][1], point_light_colors[i][2]) * lambert * attenuation

    # Final Color Composition
    albedo = vec3(frag_color[0], frag_color[1], frag_color[2]) * mix(vec3(1.0), vec3(shade), world_shade)
    sun_diffuse = max(dot(n, -sun_direction), 0.0) * sun_visibility
    lit_color = albedo * (vec3(ambient_color[0], ambient_color[1], ambient_color[2]) + sun_diffuse * vec3(sun_color[0], sun_color[1], sun_color[2])) + point_light_sum
    final_color = mix(lit_color, albedo, frag_color[3])

    # Grid Overlay
    if grid_strength > 0.0:
        p = frag_position / grid_spacing
        w = max(fwidth(p), 1e-4)
        g = abs(fract(p - 0.5) - 0.5) / w + abs(n) * 10.0
        line = clamp(1.0 - min(min(g.x, g.y), g.z), 0.0, 1.0)
        eye_distance = length(camera_position - frag_position)
        near = 1.0 - smoothstep(6.0, 14.0, eye_distance)
        final_color *= 1.0 - 0.16 * line * near * grid_strength

    # Mode-Switch Wave
    if wave_strength > 0.0:
        d = length(vec2(frag_position.x, frag_position.z) - vec2(wave_center.x, wave_center.z))
        band = 1.0 - smoothstep(0.0, wave_width, abs(d - wave_radius))
        to_eye = normalize(camera_position - frag_position)
        rim = pow(1.0 - max(dot(n, to_eye), 0.0), 2.0)
        wave_contrib = vec3(wave_color.x, wave_color.y, wave_color.z) * band * wave_strength * (0.3 + 0.5 * rim)
        mute = smoothstep(wave_radius, wave_radius + wave_width, d)
        luminance = dot(final_color, vec3(0.299, 0.587, 0.114))
        final_color = mix(final_color, luminance, mute) + wave_contrib

    # Exponential Fog
    eye_distance = length(camera_position - frag_position)
    fog = smoothstep(fog_start, fog_end, eye_distance)
    final_color = mix(final_color, vec3(fog_color.x, fog_color.y, fog_color.z), fog)

    return final_color

# Standard math/vector helpers for valid Python execution
import math
def vec3(x, y, z): return (x, y, z)
def vec4(x, y, z, w): return (x, y, z, w)
def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def length(v): return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
def normalize(v): l = length(v); return (v[0]/l, v[1]/l, v[2]/l) if l > 0 else v
def mix(a, b, t): return a + (b - a) * t
def smoothstep(edge0, edge1, x): t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0))); return t * t * (3.0 - 2.0 * t)
def clamp(x, mn, mx): return max(mn, min(mx, x))
def fract(x): return x - math.floor(x)
def abs(x): return x if x >= 0 else -x
def fwidth(p): return abs(p) * 0.01  # GLSL fragment shader intrinsic [G]
def mat3(m): return m  # Placeholder for 3x3 matrix multiplication logic [G]
```

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of occluders and point lights; each requires a constant number of vector operations per fragment [G].
*   **Memory Complexity:** Constant, determined by the maximum number of occluders and point lights (8 each) [G].
*   **Strengths:** Provides visually appealing terrain lighting with soft shadows and face-dependent shading; efficient for real-time rendering on chunk meshes [G].
*   **Limitations:** Limited to spherical occluders and point lights; grid and wave effects are purely visual and do not affect lighting physics; performance degrades with a large number of dynamic lights or occluders [G].
*   **When to Use:** Suitable for voxel-based terrain rendering where visual fidelity is important but full global illumination is too expensive [G].
*   **When Not to Use:** Not suitable for physically accurate light transport or complex shadowing scenarios [G].

## Background
The method is defined in a GLSL 330 fragment shader for chunk meshes within the VoxelTerraformer project [S1, unofficial]. It is designed to provide a rich visual experience for voxel terrain by combining various lighting and post-processing effects in a fragment shader [S1, unofficial].

## Sources
[S1] GhostlyActive/VoxelTerraformer, https://github.com/GhostlyActive/VoxelTerraformer, fetched 2026-10-27 (unofficial)
