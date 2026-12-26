# SkyboxRendering

Also called: NoisyStarField, Procedural sky, SampleStars, Sky Gradient with Day/Night Cycle, Sky Shader, Skybox, Skybox Rendering with Day/Night Cycle, StableStarField

## Overview
SkyboxRendering generates a dynamic sky background for raymarched scenes by combining a day/night cycle gradient with a procedural star field, all computed in the fragment shader [S1, S2, S3, unofficial]. It solves the problem of providing a visually rich, time-varying environment without external texture assets [S1, unofficial]. Unlike [Sky Gradient](1262-sky-gradient.md), which uses a simple linear or smoothstep interpolation between horizon and zenith colors, SkyboxRendering introduces a sun/moon arc, atmospheric blending based on light direction, and a stable, jittered star field that fades with the horizon and time of day [S1, S2, unofficial].

## How it works
The method computes the final sky color for a given ray direction by blending day and night sky gradients based on the sun's position, adding a sun disk, and overlaying a procedural star field that is masked by horizon and night-time visibility [S2, unofficial].

### Inputs and Outputs
*   **Inputs**:
    *   `ray_dir`: The ray direction in world space (normalized) [S1, S2, unofficial].
    *   `sun_dir` (or `dirLight`): The normalized direction vector of the sun/light source [S2, unofficial].
    *   `time`: A scalar value present in the `SceneData` uniform buffer, though explicit animation formulas utilizing it are not detailed in the provided snippets [S1, unofficial].
*   **Outputs**:
    *   `FragColor`: The final RGB color of the sky pixel [S2, unofficial].

### Data Structures
The method relies on uniform data passed to the shader. Based on [S1, unofficial], the `SceneData` structure includes:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```wgsl
struct SceneData {
    sunDirX: f32,
    sunDirY: f32,
    sunDirZ: f32,
    sunIntensity: f32,
    time: f32
    // ... other fields not used in sky calculation
};
```
Based on [S2, unofficial], the light direction is passed as `dirLight`.

### Parameters
*   **Sun Size**: `SunSize = 10.0`. Higher values produce a smaller, sharper sun disk [S2, unofficial].
*   **Star Threshold**: `threshold = 0.99514`. Stars appear where the hash value exceeds this value [S1, unofficial].
*   **Star Grid Scale**: `4096.0`. The mapping from ray direction to star field coordinates [S1, unofficial].
*   **Day/Night Blend Factors**:
    *   `DayStartBlend = -0.5`, `DayEndBlend = 1.5` [S2, unofficial].
    *   `NightStartBlend = -0.5`, `NightEndBlend = 1.5` [S2, unofficial].
    *   `SunStartBlend = 1`, `SunEndBlend = 0.5` [S2, unofficial].
*   **Colors**:
    *   `DayTopColor = RGB(85, 105, 170)` [S2, unofficial].
    *   `DayBottomColor = RGB(205, 200, 252) * 1.3` [S2, unofficial].
    *   `NightTopColor = RGB(0, 10, 51) * 0.7` [S2, unofficial].
    *   `NightBottomColor = RGB(205, 220, 255) * 0.5` [S2, unofficial].
    *   `SunColorUp = RGB(255, 255, 255) * 0.8` [S2, unofficial].
    *   `SunColorDown = RGB(255, 255, 255) * 0.7` [S2, unofficial].
    *   `NIGHT_GROUND_COLOR`, `DAY_GROUND_COLOR`: Defined in [S1, unofficial] but values not provided.

### Steps

1.  **Calculate Light Dot and Normalized Light**:
    Compute the dot product of the sun direction and the vertical axis, then normalize to [0, 1] for blending [S2, unofficial].
    $$ \text{lightDot} = \text{dot}(\text{dirLight}, \text{vec3}(0, 1, 0)) $$
    $$ \text{lightDotNormalized} = \frac{\text{lightDot} + 1.0}{2.0} $$
    [S2, unofficial]

2.  **Compute Day Sky Gradient**:
    Interpolate between day bottom and top colors based on the ray's vertical component (`ray_world.y`) [S2, unofficial].
    $$ \text{day} = \text{mix}(\text{DayBottomColor}, \text{DayTopColor}, \text{smoothstep}(\text{DayStartBlend}, \text{DayEndBlend}, \text{ray\_world}.y + 0.5)) $$
    [S2, unofficial]

3.  **Compute Night Sky Gradient**:
    Interpolate between night bottom and top colors [S2, unofficial].
    $$ \text{night} = \text{mix}(\text{NightBottomColor}, \text{NightTopColor}, \text{smoothstep}(\text{NightStartBlend}, \text{NightEndBlend}, \text{ray\_world}.y + 0.5)) $$
    [S2, unofficial]

4.  **Compute Sun Contribution**:
    Calculate the sun's brightness based on the alignment between the ray and the sun direction [S2, unofficial].
    $$ \text{sundot} = \text{clamp}(\text{dot}(\text{ray\_world}, \text{dirLight}), 0.0, 1.0) $$
    $$ \text{sunColor} = \text{mix}(\text{SunColorDown}, \text{SunColorUp}, 1.0 - \text{smoothstep}(\text{SunStartBlend}, \text{SunEndBlend}, \text{lightDotNormalized})) $$
    $$ \text{sun} = \text{sunColor} \times \text{pow}(\text{sundot}, \text{SunSize}) $$
    [S2, unofficial]

5.  **Blend Day and Night Cycle**:
    Mix the day and night sky gradients based on the time of day (derived from `lightDotNormalized`) [S2, unofficial].
    $$ \text{cycleBlendValue} = 1.0 - \text{lightDotNormalized} $$
    $$ \text{cycleColor} = \text{mix}(\text{day}, \text{night}, \text{cycleBlendValue}) $$
    [S2, unofficial]

6.  **Add Sun to Cycle Color**:
    Blend the sun contribution into the cycle color [S2, unofficial].
    $$ \text{cycleColor} = \text{mix}(\text{cycleColor} + \text{sun}, \text{sun}, \text{clamp}(\text{pow}(\text{sundot}, \text{SunSize}), 0, 1)) $$
    [S2, unofficial]

7.  **Generate Star Field**:
    *   **Map Ray to 2D Coordinates**:
        $$ u = \text{fract}\left(0.5 + \frac{\text{atan2}(\text{ray\_dir}.z, \text{ray\_dir}.x)}{2\pi}\right) $$
        $$ v = (\text{ray\_dir}.y \times 0.5) + 0.5 $$
        $$ \text{sample\_pos} = \text{vec2}(u \times 4096.0, v \times 4096.0) $$
        [S1, unofficial]
    *   **Sample Stable Star Field**:
        Calculate integer base coordinates and fractional offsets [S1, unofficial].
        $$ \text{base\_x} = \lfloor \text{sample\_pos}.x \rfloor, \quad \text{base\_y} = \lfloor \text{sample\_pos}.y \rfloor $$
        $$ \text{fract\_x} = \text{fract}(\text{sample\_pos}.x), \quad \text{fract\_y} = \text{fract}(\text{sample\_pos}.y) $$
        Sample the hash function at the four surrounding integer positions:
        $$ h_{00} = \text{Hash2D}(\text{base\_x}, \text{base\_y}) $$
        $$ h_{10} = \text{Hash2D}(\text{base\_x} + 1, \text{base\_y}) $$
        $$ h_{01} = \text{Hash2D}(\text{base\_x}, \text{base\_y} + 1) $$
        $$ h_{11} = \text{Hash2D}(\text{base\_x} + 1, \text{base\_y} + 1) $$
        Perform bilinear interpolation:
        $$ h_{0} = \text{mix}(h_{00}, h_{10}, \text{fract\_x}) $$
        $$ h_{1} = \text{mix}(h_{01}, h_{11}, \text{fract\_x}) $$
        $$ \text{starValue} = \text{mix}(h_{0}, h_{1}, \text{fract\_y}) $$
        Apply threshold and power function for brightness:
        $$ \text{if } \text{starValue} \ge \text{threshold}: \text{starValue} = \text{pow}\left(\frac{\text{starValue} - \text{threshold}}{1.0 - \text{threshold}}, 6.0\right) $$
        $$ \text{else}: \text{starValue} = 0.0 $$
        [S1, unofficial]

8.  **Fade Stars**:
    Fade stars near the horizon and during the day [S1, unofficial].
    $$ \text{horizonFade} = \text{smoothstep}(0.0, 0.2, \text{ray\_dir}.y) $$
    $$ \text{nightFade} = \text{smoothstep}(1.0, 0.0, \text{mixFactor}) $$
    $$ \text{starValue} *= \text{horizonFade} \times \text{nightFade} $$
    [S1, unofficial]
    *Note: `mixFactor` is defined in [S1, unofficial] as `1.0 - pow(1.0 - sceneData.sunDirY, 4.0)`. This represents the day/night intensity based on sun elevation [S1, unofficial].*

9.  **Combine Sky and Stars**:
    $$ \text{baseColor} = \text{mix}(\text{groundColor}, \text{cycleColor}, \text{ray\_dir}.y) $$
    $$ \text{FinalColor} = \text{baseColor} + \text{starValue} $$
    [S1, S2, unofficial]
    *Note: `groundColor` is mixed from `NIGHT_GROUND_COLOR` and `DAY_GROUND_COLOR` using `mixFactor` [S1, unofficial].*

10. **Post-Processing**:
    Apply contrast and saturation adjustments [S2, unofficial].
    $$ \text{FragColor.rgb} = \text{FragColor.rgb} \times \text{FragColor.rgb} \times (3.0 - 2.0 \times \text{FragColor.rgb}) $$
    $$ \text{sat} = 0.2 $$
    $$ \text{FragColor.rgb} = \text{FragColor.rgb} \times (1.0 + \text{sat}) - \text{sat} \times \text{dot}(\text{FragColor.rgb}, \text{vec3}(0.33)) $$
    [S2, unofficial]

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mix(a, b, t):
    return [a[i] * (1.0 - t) + b[i] * t for i in range(3)]

def smoothstep(edge0, edge1, x):
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)

def clamp(x, min_val, max_val):
    return max(min_val, min(x, max_val))

def fract(x):
    return x - math.floor(x)

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def normalize(v):
    mag = math.sqrt(sum(x * x for x in v))
    return [x / mag for x in v]

def hash2d(x, y):
    # Hash2D implementation not provided in sources [S1, unofficial]
    # [G] Using a standard integer hash for procedural generation.
    n = x * 374761393 + y * 668265263
    n = (n ^ (n >> 13)) * 1274126177
    return (n ^ (n >> 16)) / 2147483647.0

def get_sky_color(ray_dir, sun_dir):
    # Constants
    SunSize = 10.0
    threshold = 0.99514
    
    DayTopColor = [85/255, 105/255, 170/255]
    DayBottomColor = [205/255, 200/255, 252/255] * 1.3
    NightTopColor = [0/255, 10/255, 51/255] * 0.7
    NightBottomColor = [205/255, 220/255, 255/255] * 0.5
    SunColorUp = [255/255, 255/255, 255/255] * 0.8
    SunColorDown = [255/255, 255/255, 255/255] * 0.7
    
    DayStartBlend = -0.5
    DayEndBlend = 1.5
    NightStartBlend = -0.5
    NightEndBlend = 1.5
    SunStartBlend = 1.0
    SunEndBlend = 0.5
    
    # Normalize inputs
    ray_world = normalize(ray_dir)
    dirLight = normalize(sun_dir)
    
    # Step 1: Light Dot
    lightDot = dot(dirLight, [0, 1, 0])
    lightDotNormalized = (lightDot + 1.0) / 2.0
    
    # Step 2: Day Sky
    day = mix(DayBottomColor, DayTopColor, smoothstep(DayStartBlend, DayEndBlend, ray_world[1] + 0.5))
    
    # Step 3: Night Sky
    night = mix(NightBottomColor, NightTopColor, smoothstep(NightStartBlend, NightEndBlend, ray_world[1] + 0.5))
    
    # Step 4: Sun Contribution
    sundot = clamp(dot(ray_world, dirLight), 0.0, 1.0)
    sunColor = mix(SunColorDown, SunColorUp, 1.0 - smoothstep(SunStartBlend, SunEndBlend, lightDotNormalized))
    sun = [sunColor[i] * pow(sundot, SunSize) for i in range(3)]
    
    # Step 5: Blend Day/Night
    cycleBlendValue = 1.0 - lightDotNormalized
    cycleColor = mix(day, night, cycleBlendValue)
    
    # Step 6: Add Sun
    sun_blend = clamp(pow(sundot, SunSize), 0, 1)
    cycleColor = mix([cycleColor[i] + sun[i] for i in range(3)], sun, sun_blend)
    
    # Step 7: Star Field
    u = fract(0.5 + math.atan2(ray_world[2], ray_world[0]) / (2.0 * math.pi))
    v = (ray_world[1] * 0.5) + 0.5
    sample_pos = [u * 4096.0, v * 4096.0]
    
    base_x = math.floor(sample_pos[0])
    base_y = math.floor(sample_pos[1])
    fract_x = fract(sample_pos[0])
    fract_y = fract(sample_pos[1])
    
    h00 = hash2d(base_x, base_y)
    h10 = hash2d(base_x + 1, base_y)
    h01 = hash2d(base_x, base_y + 1)
    h11 = hash2d(base_x + 1, base_y + 1)
    
    h0 = mix(h00, h10, fract_x)
    h1 = mix(h01, h11, fract_x)
    starValue = mix(h0, h1, fract_y)
    
    if starValue >= threshold:
        starValue = pow((starValue - threshold) / (1.0 - threshold), 6.0)
    else:
        starValue = 0.0
        
    # Step 8: Fade Stars
    # mixFactor from [S1, unofficial]
    mixFactor = 1.0 - pow(1.0 - sun_dir[1], 4.0)
    
    horizonFade = smoothstep(0.0, 0.2, ray_world[1])
    nightFade = smoothstep(1.0, 0.0, mixFactor)
    starValue *= horizonFade * nightFade
    
    # Step 9: Combine
    # groundColor is mixed from NIGHT_GROUND_COLOR and DAY_GROUND_COLOR using mixFactor [S1, unofficial]
    # Values not provided, assuming black for simplicity
    groundColor = [0, 0, 0]
    baseColor = mix(groundColor, cycleColor, ray_world[1])
    final_color = [baseColor[i] + starValue for i in range(3)]
    
    # Step 10: Post-processing
    # Contrast
    final_color = [c * c * (3.0 - 2.0 * c) for c in final_color]
    
    # Saturation
    sat = 0.2
    lum = dot(final_color, [0.33, 0.33, 0.33])
    final_color = [c * (1.0 + sat) - sat * lum for c in final_color]
    
    return final_color
```

### Edge Cases and Pitfalls
*   **Precision**: The star field uses `4096.0` scaling [S1, unofficial]. Ensure floating-point precision is sufficient for the hash function to remain uniform at this scale [G].
*   **Horizon**: The `horizonFade` uses `smoothstep(0.0, 0.2, ray_dir.y)` [S1, unofficial]. Rays exactly at `y=0` will have zero star contribution [S1, unofficial].
*   **Day/Night Transition**: The `mixFactor` in [S1, unofficial] and `lightDotNormalized` in [S2, unofficial] provide slightly different blending mechanisms [S1, S2, unofficial]. [S1, unofficial] uses sun elevation (`sunDirY`), while [S2, unofficial] uses the dot product with the vertical axis [S1, S2, unofficial]. Implementers should choose one consistent method or blend them [G].
*   **Sun Position**: The sun is a point source [S2, unofficial]. If `sundot` is 0, the sun is not visible [S2, unofficial].

## Subtopics

### [Hashed Star Field](4186-hashed-star-field.md)
A procedural star field generated by hashing sky directions into cells, with a sparse probability of holding a star, jittered position within the cell, and twinkle animation. It provides a deterministic, low-memory background for raymarched scenes without requiring external texture assets. It is used in [SkyboxRendering] to generate the star component.

## Operating characteristics
*   **Time Complexity**: O(1) per pixel. The star field requires 4 hash lookups and bilinear interpolation, which is constant time [S1, unofficial].
*   **Memory Complexity**: O(1). No textures are required [S1, unofficial].
*   **Performance**: Very fast, as it avoids texture sampling and complex lighting calculations. Suitable for real-time applications on low-end hardware [S1, S3, unofficial].
*   **Strengths**: No external assets required, deterministic, easy to animate [S1, S3, unofficial].
*   **Limitations**: The star field is static in position (unless animated via time, which is not detailed in the snippets) and may appear repetitive if the hash function is not well-distributed [S1, unofficial].
*   **When to use**: When a simple, asset-free sky is needed for a voxel or raymarched scene [S1, S3, unofficial].
*   **When not to use**: When photorealistic atmospheric effects or complex cloud layers are required [S3, unofficial].

## Background
SkyboxRendering is a technique used in voxel-based raymarching engines to provide a dynamic sky background [S3, unofficial]. The technique combines simple gradient blending with procedural noise to create a visually appealing sky without the overhead of texture mapping [S1, S2, unofficial].

## Sources
[S1] jamestkiernan/webgpu-voxel-raymarching, https://github.com/jamestkiernan/webgpu-voxel-raymarching, fetched 2026-10-24 (unofficial)
[S2] SamCZ/RayTracer, https://github.com/SamCZ/RayTracer, fetched 2026-10-24 (unofficial)
[S3] DanielWLiu07/voxel-engine, https://github.com/DanielWLiu07/voxel-engine, fetched 2026-10-26 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
