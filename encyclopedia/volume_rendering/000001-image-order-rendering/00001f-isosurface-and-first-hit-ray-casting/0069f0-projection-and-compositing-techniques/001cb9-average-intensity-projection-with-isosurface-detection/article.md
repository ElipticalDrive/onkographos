# Average Intensity Projection with IsoSurface Detection

Also called: Exact Projection Mean Density

## Overview
Average Intensity Projection with IsoSurface Detection is a volume rendering technique that computes the mean density of all valid voxels along a ray and renders that average value, while also detecting and incorporating exact isosurface crossings for surface detail [S2, unofficial]. It combines volumetric density averaging with precise boundary detection, differing from pure projection methods by preserving exact surface geometry for lighting and from first-hit casting by accumulating statistics across the entire ray [S1, unofficial].

## How it works
**Inputs:** Ray origin `startPos`, ray direction `rayDir`, near/far clip distances `tNear`/`tFar`, isosurface threshold `iso`, number of steps `num_steps` (fixed at 256) [S1, unofficial].
**Outputs:** Fragment color `FragColor` [S1, unofficial].

**Data Structures:**
*   `meanSum`: `float`, accumulator for scalar density values.
*   `validSamples`: `int`, count of valid samples contributing to the mean.
*   `meanPos`: `vec3`, accumulator for sample positions.
*   `color`: `vec4`, accumulator for color values and final output.
*   `cnt`: `int`, auxiliary counter initialized to 1 to avoid division by zero in compensation logic [S1, unofficial].
*   `texVol`: 3D texture containing scalar volume data.
*   `colorMap`: 1D texture for transfer function mapping.

**Steps:**
1.  Initialize `meanSum = 0.0`, `validSamples = 0`, `meanPos = vec3(0.0)`, `color = vec4(0.0)`, and `cnt = 1` [S1, unofficial].
2.  Loop `i` from 0 to `num_steps - 1`:
    a.  Compute current position `curPos` along the ray between `tNear` and `tFar` [G].
    b.  Transform `curPos` to texture coordinates:
        $$tmp = (curPos.x, curPos.y, curPos.z \times 2.3486238532110093)$$
        $$texPos = \frac{1.0 + tmp}{2.0}$$
        $$texPos.y = 1.0 - texPos.y$$
        [S1, unofficial]
    c.  Sample scalar value `iso1 = texture(texVol, texPos).x` [S1, unofficial].
    d.  Advance to `nextPos` and transform to `texPosNext` similarly [S1, unofficial].
    e.  Sample `iso2 = texture(texVol, texPosNext).x` [S1, unofficial].
    f.  Check for isosurface crossing: if `iso1 < iso` and `iso2 > iso`:
        i.  Perform binary search to find exact surface intersection `texIso` between `texPos` and `texPosNext` at threshold `iso` [S1, unofficial].
        ii. Sample value at intersection: `value = vec4(texture(texVol, texIso).x)` [S1, unofficial].
        iii. Add to color accumulator: `color = color + value` [S1, unofficial].
    g.  If no crossing detected:
        i.  Accumulate density and position: `meanSum += iso1`, `meanPos += curPos`, `validSamples += 1` [S2, unofficial].
        ii. Decrement counter: `cnt -= 1` [S1, unofficial].
3.  After the loop, if `validSamples == 0`, output `FragColor = vec4(0.0)` and terminate [S1, unofficial].
4.  Calculate the mean density: `meanValue = meanSum / float(validSamples)` [S2, unofficial].
5.  Calculate the mean position: `meanPos /= float(validSamples)` [S1, unofficial].
6.  Map the mean density to color: `color = texture(colorMap, meanValue)` [S1, unofficial].
7.  Apply compensation factor based on isovalue: `compensate = 1.0 / (iso + 0.5)`; `color *= compensate` [S1, unofficial].
8.  If lighting is enabled:
    a.  Compute surface normal at `meanPos` [G].
    b.  Compute lit color: `litColor = calculateLighting(normal, -rayDir, meanPos, color.rgb)` [S1, unofficial].
    c.  Output `FragColor = vec4(litColor, 1.0)` [S1, unofficial].
9.  If lighting is disabled, output `FragColor = color` [S1, unofficial].

**Parameters:**
*   `num_steps`: Fixed at 256 [S1, unofficial].
*   `iso`: Isosurface threshold passed as a uniform; its fractional part is used for comparison [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The texture coordinate transformation uses a hardcoded Z-axis multiplier `2.3486238532110093`, implying a non-uniform aspect ratio or specific data layout assumption [S1, unofficial].
*   The Y-axis texture coordinate is inverted (`1.0 - texPos.y`) to correct for image orientation [S1, unofficial].
*   Division by zero is avoided by initializing `cnt = 1` and checking `validSamples > 0` before averaging [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def average_intensity_projection_with_isosurface(startPos, rayDir, tNear, tFar, iso, num_steps=256, enable_lighting=True, tex_vol=None, color_map=None):
    mean_sum = 0.0
    valid_samples = 0
    mean_pos = vec3(0.0)
    color = vec4(0.0)
    cnt = 1
    
    for i in range(num_steps):
        t = tNear + (tFar - tNear) * (i / num_steps)
        cur_pos = startPos + rayDir * t
        
        tmp = vec3(cur_pos.x, cur_pos.y, cur_pos.z * 2.3486238532110093)
        tex_pos = (vec3(1.0) + tmp) / 2.0
        tex_pos.y = 1.0 - tex_pos.y
        
        iso1 = texture(tex_vol, tex_pos).x
        
        t_next = tNear + (tFar - tNear) * ((i + 1) / num_steps)
        next_pos = startPos + rayDir * t_next
        
        tmp_next = vec3(next_pos.x, next_pos.y, next_pos.z * 2.3486238532110093)
        tex_pos_next = (vec3(1.0) + tmp_next) / 2.0
        tex_pos_next.y = 1.0 - tex_pos_next.y
        
        iso2 = texture(tex_vol, tex_pos_next).x
        
        if iso1 < iso and iso2 > iso:
            tex_iso = binary_search_iso_surface(tex_pos, tex_pos_next, iso, tex_vol)
            value = vec4(texture(tex_vol, tex_iso).x)
            color = color + value
        else:
            mean_sum += iso1
            mean_pos += cur_pos
            valid_samples += 1
            cnt -= 1
            
    if valid_samples == 0:
        return vec4(0.0)
        
    mean_value = mean_sum / float(valid_samples)
    mean_pos = mean_pos / float(valid_samples)
    
    color = texture(color_map, mean_value)
    
    compensate = 1.0 / (iso + 0.5)
    color = color * compensate
    
    if enable_lighting:
        normal = calculate_normal(mean_pos, tex_vol)
        lit_color = calculate_lighting(normal, -rayDir, mean_pos, color.rgb)
        return vec4(lit_color, 1.0)
    else:
        return color

def binary_search_iso_surface(tex_pos1, tex_pos2, iso, tex_vol, max_iter=10):
    low = tex_pos1
    high = tex_pos2
    for _ in range(max_iter):
        mid = (low + high) / 2.0
        val = texture(tex_vol, mid).x
        if val < iso:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0

def calculate_normal(pos, tex_vol):
    eps = 0.001
    dx = texture(tex_vol, pos + vec3(eps, 0.0, 0.0)).x - texture(tex_vol, pos - vec3(eps, 0.0, 0.0)).x
    dy = texture(tex_vol, pos + vec3(0.0, eps, 0.0)).x - texture(tex_vol, pos - vec3(0.0, eps, 0.0)).x
    dz = texture(tex_vol, pos + vec3(0.0, 0.0, eps)).x - texture(tex_vol, pos - vec3(0.0, 0.0, eps)).x
    return normalize(vec3(dx, dy, dz))

def calculate_lighting(normal, view_dir, pos, base_color):
    ambient = vec3(0.2)
    diffuse = max(dot(normal, normalize(vec3(1.0, 1.0, -1.0))), 0.0) * vec3(0.8)
    return (ambient + diffuse) * base_color
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of steps (fixed at 256) [S1, unofficial]. Binary search for isosurface crossings adds a small constant overhead.
*   **Memory Complexity:** $O(1)$ per ray, excluding texture storage [S1, unofficial].
*   **Strengths:** Provides a statistically representative density value (mean) while preserving exact surface geometry for lighting, reducing the "fuzzy" appearance of pure projection [S2, unofficial].
*   **Limitations:** The hardcoded texture coordinate transformation limits portability to datasets with specific aspect ratios [S1, unofficial]. The compensation factor `1/(iso+0.5)` is empirical and may not generalize across different isovalue ranges [S1, unofficial].
*   **When to use:** When both volumetric density distribution and precise surface boundaries are required, and the data layout matches the assumed aspect ratio [S1, unofficial].

## Background
The method is implemented in the `VisualNifty` project by viljanvr [S2, unofficial] and the `Ray` project by ShashwatC [S1, unofficial]. It is an unofficial implementation of an exact projection technique that combines mean density calculation with isosurface detection [S1, S2, unofficial].

## Sources
[S1] ShashwatC/Ray, https://github.com/ShashwatC/Ray, fetched 2026-10-26 (unofficial)
[S2] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
