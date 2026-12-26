# Average Intensity Projection with IsoSurface Detection

Also called: Exact Projection Mean Density

## Overview
Average Intensity Projection with IsoSurface Detection is a volume rendering technique that computes the mean density of valid voxels along a ray and renders that average value, while also detecting exact isosurface crossings to accumulate surface detail [S2, unofficial][S1, unofficial]. It accumulates volumetric statistics across the entire ray path and applies lighting based on the mean position of valid samples [S2, unofficial].

## How it works
**Inputs:** Ray origin `startPos`, ray direction `rayDir`, near/far clip distances `tNear`/`tFar`, isosurface threshold `iso`, number of steps `num_steps` (fixed at 256) [S1, unofficial].
**Outputs:** Fragment color `FragColor` [S1, unofficial].

**Data Structures:**
*   `meanSum`: `float`, accumulator for scalar density values.
*   `validSamples`: `int`, count of valid samples contributing to the mean.
*   `meanPos`: `vec3`, accumulator for sample positions.
*   `color`: `vec4`, accumulator for color values and final output.
*   `cnt`: `int`, auxiliary counter initialized to 1 [S1, unofficial].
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
    c.  Sample scalar value `iso1 = texture(texVol, texPos)` [S1, unofficial].
    d.  Advance to `nextPos` and transform to `texPosNext` similarly [S1, unofficial].
    e.  Sample `iso2 = texture(texVol, texPosNext)` [S1, unofficial].
    f.  Accumulate for mean density: `meanSum += iso1`, `validSamples += 1`, `meanPos += curPos` [S2, unofficial].
    g.  Check for isosurface crossing: if `iso1 < iso` and `iso2 > iso`:
        i.  Perform binary search to find exact surface intersection `texIso` between `texPos` and `texPosNext` at threshold `iso` [S1, unofficial].
        ii. Sample value at intersection: `value = vec4(texture(texVol, texIso))` [S1, unofficial].
        iii. Add to color accumulator: `color = color + value` [S1, unofficial].
    h.  If no crossing detected: decrement counter `cnt -= 1` [S1, unofficial].
3.  After the loop, if `validSamples == 0`, output `FragColor = vec4(0.0)` and terminate [S1, unofficial].
4.  Calculate the mean density: `meanValue = meanSum / float(validSamples)` [S1, unofficial].
5.  Calculate the mean position: `meanPos /= float(validSamples)` [S1, unofficial].
6.  Map the mean density to color: `color = texture(colorMap, meanValue)` [S1, unofficial].
7.  Apply compensation factor based on isovalue: `compensate = 1.0 / (iso + 0.5)`; `color *= compensate` [S1, unofficial].
8.  If lighting is enabled:
    a.  Compute surface normal at `meanPos` [G].
    b.  Compute lit color using standard Phong shading [G].
    c.  Output `FragColor = vec4(litColor, 1.0)` [S1, unofficial].
9.  If lighting is disabled, output `FragColor = color` [S1, unofficial].

**Parameters:**
*   `num_steps`: Fixed at 256 [S1, unofficial].
*   `iso`: Isosurface threshold passed as a uniform; its fractional part is used for comparison [S1, unofficial].

**Edge Cases and Pitfalls:**
*   The texture coordinate transformation uses a hardcoded Z-axis multiplier `2.3486238532110093`, implying a non-uniform aspect ratio or specific data layout assumption [S1, unofficial].
*   The Y-axis texture coordinate is inverted (`1.0 - texPos.y`) to correct for image orientation [S1, unofficial].
*   Division by zero is avoided by checking `validSamples > 0` before averaging [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vec3:
    def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    def dot(self, o): return self.x*o.x + self.y*o.y + self.z*o.z
    def length(self): return (self.x**2 + self.y**2 + self.z**2)**0.5
    def normalize(self): l = self.length(); return Vec3(self.x/l, self.y/l, self.z/l) if l > 0 else self

class Vec4:
    def __init__(self, x, y, z, w): self.x, self.y, self.z, self.w = x, y, z, w
    def __add__(self, o): return Vec4(self.x+o.x, self.y+o.y, self.z+o.z, self.w+o.w)
    def __mul__(self, s): return Vec4(self.x*s, self.y*s, self.z*s, self.w*s)
    @property
    def rgb(self): return (self.x, self.y, self.z)

def texture(tex, pos):
    # Placeholder for volume texture lookup; returns scalar density
    return 0.5

def color_map_sample(tex, val):
    # Placeholder for 1D transfer function lookup; returns vec4
    return Vec4(val, val, val, 1.0)

def average_intensity_projection_with_isosurface(startPos, rayDir, tNear, tFar, iso, num_steps=256, enable_lighting=True, tex_vol=None, color_map=None):
    mean_sum = 0.0
    valid_samples = 0
    mean_pos = Vec3(0.0, 0.0, 0.0)
    color = Vec4(0.0, 0.0, 0.0, 0.0)
    cnt = 1

    for i in range(num_steps):
        t = tNear + (tFar - tNear) * (i / num_steps)
        cur_pos = Vec3(startPos.x + rayDir.x * t, startPos.y + rayDir.y * t, startPos.z + rayDir.z * t)

        tmp = Vec3(cur_pos.x, cur_pos.y, cur_pos.z * 2.3486238532110093)
        tex_pos = Vec3((1.0 + tmp.x) / 2.0, (1.0 + tmp.y) / 2.0, (1.0 + tmp.z) / 2.0)
        tex_pos.y = 1.0 - tex_pos.y

        iso1 = texture(tex_vol, tex_pos)

        t_next = tNear + (tFar - tNear) * ((i + 1) / num_steps)
        next_pos = Vec3(startPos.x + rayDir.x * t_next, startPos.y + rayDir.y * t_next, startPos.z + rayDir.z * t_next)

        tmp_next = Vec3(next_pos.x, next_pos.y, next_pos.z * 2.3486238532110093)
        tex_pos_next = Vec3((1.0 + tmp_next.x) / 2.0, (1.0 + tmp_next.y) / 2.0, (1.0 + tmp_next.z) / 2.0)
        tex_pos_next.y = 1.0 - tex_pos_next.y

        iso2 = texture(tex_vol, tex_pos_next)

        mean_sum += iso1
        valid_samples += 1
        mean_pos = mean_pos + cur_pos

        if iso1 < iso and iso2 > iso:
            tex_iso = binary_search_iso_surface(tex_pos, tex_pos_next, iso, tex_vol)
            value = Vec4(texture(tex_vol, tex_iso), 0.0, 0.0, 0.0)
            color = color + value
        else:
            cnt -= 1

    if valid_samples == 0:
        return Vec4(0.0, 0.0, 0.0, 1.0)

    mean_value = mean_sum / valid_samples
    mean_pos = mean_pos / valid_samples

    color = color_map_sample(color_map, mean_value)

    compensate = 1.0 / (iso + 0.5)
    color = color * compensate

    if enable_lighting:
        normal = calculate_normal(mean_pos, tex_vol)
        view_dir = Vec3(-rayDir.x, -rayDir.y, -rayDir.z)
        lit_color = calculate_lighting(normal, view_dir, mean_pos, color.rgb)
        return Vec4(lit_color[0], lit_color[1], lit_color[2], 1.0)
    else:
        return color

def binary_search_iso_surface(tex_pos1, tex_pos2, iso, tex_vol, max_iter=10):
    low = tex_pos1
    high = tex_pos2
    for _ in range(max_iter):
        mid = Vec3((low.x + high.x) / 2.0, (low.y + high.y) / 2.0, (low.z + high.z) / 2.0)
        val = texture(tex_vol, mid)
        if val < iso:
            low = mid
        else:
            high = mid
    return Vec3((low.x + high.x) / 2.0, (low.y + high.y) / 2.0, (low.z + high.z) / 2.0)

def calculate_normal(pos, tex_vol):
    eps = 0.001
    dx = texture(tex_vol, Vec3(pos.x + eps, pos.y, pos.z)) - texture(tex_vol, Vec3(pos.x - eps, pos.y, pos.z))
    dy = texture(tex_vol, Vec3(pos.x, pos.y + eps, pos.z)) - texture(tex_vol, Vec3(pos.x, pos.y - eps, pos.z))
    dz = texture(tex_vol, Vec3(pos.x, pos.y, pos.z + eps)) - texture(tex_vol, Vec3(pos.x, pos.y, pos.z - eps))
    return Vec3(dx, dy, dz).normalize()

def calculate_lighting(normal, view_dir, pos, base_color):
    ambient = (0.2, 0.2, 0.2)
    light_dir = Vec3(1.0, 1.0, -1.0).normalize()
    diffuse = max(0.0, normal.dot(light_dir)) * (0.8, 0.8, 0.8)
    return (ambient[0] + diffuse[0], ambient[1] + diffuse[1], ambient[2] + diffuse[2])
```

## Operating characteristics
*   **Time Complexity:** $O(N)$ per ray, where $N$ is the number of steps (fixed at 256) [S1, unofficial]. Binary search for isosurface crossings adds a small constant overhead.
*   **Memory Complexity:** $O(1)$ per ray, excluding texture storage [S1, unofficial].
*   **Strengths:** Provides a statistically representative density value (mean) while preserving exact surface geometry for lighting [S2, unofficial].
*   **Limitations:** The hardcoded texture coordinate transformation limits portability to datasets with specific aspect ratios [S1, unofficial]. The compensation factor `1/(iso+0.5)` is implementation-specific [S1, unofficial].
*   **When to use:** When both volumetric density distribution and precise surface boundaries are required, and the data layout matches the assumed aspect ratio [S2, unofficial].

## Background
The method originates from implementations in open-source volume rendering projects [S1, S2, unofficial]. It combines mean density calculation [S2, unofficial] with isosurface detection [S1, unofficial] to produce shaded volumetric projections.

## Sources
[S1] ShashwatC/Ray, https://github.com/ShashwatC/Ray, fetched 2026-10-26 (unofficial)
[S2] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
