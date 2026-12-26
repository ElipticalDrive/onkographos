# Layered Volume Rendering with Domain Splitting

Also called: Multi-layer Volume Rendering, VDI Compositing

## Overview
This method renders a 3D scalar field by splitting ray traversal into distinct spatial regions (domains) defined by volume bounding boxes, accumulating color and opacity per layer to produce multi-layer compositing buffers [S1, unofficial]. It differs from standard voxel volume rendering by explicitly tracking domain boundaries and writing intermediate layer results to separate image buffers, enabling post-processing or multi-pass compositing of distinct volume segments [S1, unofficial]. It builds on [Voxel Volume Rendering](6488-voxel-volume-rendering.md) by adding domain-aware ray marching and layer storage [S1, unofficial].

## How it works
**Inputs:**
- `viewport_size`: Output image resolution (width, height) [S1, unofficial].
- `ipv`: Inverse projection-view matrix [S1, unofficial].
- `num_layers`: Maximum number of layers/domains to store (typically 8) [S1, unofficial].
- `fixed_step_size`: Boolean flag for step size mode (typically `true`) [S1, unofficial].
- `steps_per_voxel`: Float defining steps per voxel when fixed step size is used (typically 2.0) [S1, unofficial].
- `fwnw`: Float parameter for variable step size calculation (logarithmic spacing factor) [S1, unofficial].
- `nw`: Base step factor used in step calculations [S1, unofficial].
- `volumes`: List of volume objects, each containing an axis-aligned bounding box [S1, unofficial].
- `layered_colors`: 3D image buffer (layer, x, y) for storing RGBA color per layer [S1, unofficial].
- `layered_depths`: 3D image buffer (layer, x, y) for storing depth per layer [S1, unofficial].
- `pixel_x`, `pixel_y`: Current pixel coordinates [G].

**Outputs:**
- `layered_colors`: Populated with accumulated color for each active layer [S1, unofficial].
- `layered_depths`: Populated with the parameter value (`step`) where each layer's color was finalized [S1, unofficial].

**Data Structures:**
- `domain_end_points`: Array of `MAX_NUM_LAYERS` (32) floats, storing the end parameter of each domain along the ray, sorted ascending [S1, unofficial].
- `colors`: Array of `MAX_NUM_LAYERS` `vec4`, storing accumulated color per layer [S1, unofficial].
- `depths`: Array of `MAX_NUM_LAYERS` floats, storing the depth parameter per layer [S1, unofficial].

**Steps:**

1.  **Ray Generation:**
    Calculate the eye ray in world space. Transform NDC coordinates `uv` (ranging from -1 to 1) through the inverse projection-view matrix `ipv` to get `wfront` and `wback` [S1, unofficial]. Normalize by the w-component:
    $$ w_{front} = \frac{ipv \cdot (uv, -1, 1)}{w_{front}.w} $$
    $$ w_{back} = \frac{ipv \cdot (uv, 1, 1)}{w_{back}.w} $$
    [S1, unofficial]

2.  **Domain Intersection:**
    Intersect the ray segment $[w_{front}, w_{back}]$ with the bounding boxes of all volumes [S1, unofficial]. For each volume bounding box, compute near ($n$) and far ($f$) intersection parameters [S1, unofficial]. If $n < f$, store $f$ in `domain_end_points` and update global `tnear` and `tfar` [S1, unofficial].

3.  **Sort Domains:**
    Sort `domain_end_points` in ascending order using bubble sort [S1, unofficial]. Fill unused entries with a large value (100.0) [S1, unofficial].

4.  **Calculate Steps:**
    Determine `numSteps` and `stepWidth` [S1, unofficial].
    If `fixed_step_size` is true:
    $$ stepWidth = \frac{2 \cdot nw}{stepsPerVoxel} $$
    $$ numSteps = \left\lfloor \frac{tfar - tnear}{stepWidth} + 1 \right\rfloor $$
    If `fixed_step_size` is false (variable):
    $$ numSteps = \left\lfloor \frac{\log\left(\frac{tfar \cdot fwnw + nw}{tnear \cdot fwnw + nw}\right)}{\log(1 + fwnw)} \right\rfloor $$
    [S1, unofficial]

5.  **Ray Marching and Accumulation:**
    Initialize `step = tnear`, `wpos = mix(wfront, wback, step)`, and `v = vec4(0)` [S1, unofficial]. Loop `i` from 0 to `numSteps`:
    -   If `domain_idx >= num_domains`, break [S1, unofficial].
    -   Evaluate volume data at `wpos` and accumulate into `v` (implementation specific, e.g., using a block texture cache) [S1, unofficial].
    -   Update `step`:
        -   Fixed: `step += stepWidth`
        -   Variable: `step += nw + step * fwnw`
    -   Check for domain boundary or termination:
        If `step > domain_end_points[domain_idx]` OR `i == numSteps - 1` OR `v.a >= 0.99`:
        -   Increment `domain_idx` if `step > domain_end_points[domain_idx]` [S1, unofficial].
        -   If `floor(v.a * 255.0) > 0` (active fragment):
            -   Store `v` in `colors[layer_idx]` [S1, unofficial].
            -   Store `step` in `depths[layer_idx]` [S1, unofficial].
            -   Increment `layer_idx` [S1, unofficial].
            -   If `v.a >= 0.99`, break (early termination) [S1, unofficial].
        -   Reset `v = vec4(0)` [S1, unofficial].
    [S1, unofficial]

6.  **Clear Remaining Layers:**
    If `tnear >= tfar` or after the loop, clear `colors[i]` and `depths[i]` to 0 for all `i` from `layer_idx` to `numLayers - 1` [S1, unofficial].

7.  **Store Results:**
    Write `colors[i]` and `depths[i]` to `LayeredColors` and `LayeredDepths` at `ivec3(i, gl_GlobalInvocationID.x, gl_GlobalInvocationID.y)` [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mix(a, b, t):
    return [a[i] + t * (b[i] - a[i]) for i in range(len(a))]

def ray_aabb_intersect(origin, direction, bbox_min, bbox_max):
    tmin = 0.0
    tmax = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < bbox_min[i] or origin[i] > bbox_max[i]:
                return None
        else:
            t1 = (bbox_min[i] - origin[i]) / direction[i]
            t2 = (bbox_max[i] - origin[i]) / direction[i]
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
    return tmin, tmax

def sample_volume(pos):
    # Standard volume lookup; returns vec4 (RGBA) [G]
    return [0.5, 0.5, 0.5, 0.1]

def vec4(r, g, b, a):
    return [r, g, b, a]

def max_vec4(a, b):
    return [max(a[i], b[i]) for i in range(4)]

def render_layered_volume(viewport_size, ipv, num_layers, fixed_step_size, steps_per_voxel, fwnw, layered_colors, layered_depths, volumes, pixel_x, pixel_y, nw):
    # 1. Ray Generation
    uv = [2.0 * (pixel_x / viewport_size[0]) - 1.0, 2.0 * (pixel_y / viewport_size[1]) - 1.0]
    front_ndc = [uv[0], uv[1], -1.0, 1.0]
    back_ndc = [uv[0], uv[1], 1.0, 1.0]

    wfront = [ipv[i][0]*front_ndc[0] + ipv[i][1]*front_ndc[1] + ipv[i][2]*front_ndc[2] + ipv[i][3]*front_ndc[3] for i in range(4)]
    wfront = [x / wfront[3] for x in wfront]
    wback = [ipv[i][0]*back_ndc[0] + ipv[i][1]*back_ndc[1] + ipv[i][2]*back_ndc[2] + ipv[i][3]*back_ndc[3] for i in range(4)]
    wback = [x / wback[3] for x in wback]

    # 2. Domain Intersection
    MAX_NUM_LAYERS = 32
    domain_end_points = [100.0] * MAX_NUM_LAYERS
    domain_idx = 0
    tnear = 0.0
    tfar = 0.0

    for vol in volumes:
        n, f = ray_aabb_intersect(wfront[:3], [wback[i] - wfront[i] for i in range(3)], vol.bbox_min, vol.bbox_max)
        if n is not None and n < f:
            domain_end_points[domain_idx] = f
            domain_idx += 1
            tnear = min(tnear, max(0.0, n))
            tfar = max(tfar, f)

    num_domains = min(domain_idx, num_layers)

    # 3. Sort Domains
    for i in range(num_domains - 1):
        for j in range(num_domains - i - 1):
            if domain_end_points[j] > domain_end_points[j + 1]:
                domain_end_points[j], domain_end_points[j + 1] = domain_end_points[j + 1], domain_end_points[j]

    # 4. Calculate Steps
    if fixed_step_size:
        step_width = (2.0 * nw) / steps_per_voxel
        num_steps = int(math.trunc((tfar - tnear) / step_width + 1))
    else:
        if fwnw > 0.00001:
            num_steps = int(math.log((tfar * fwnw + nw) / (tnear * fwnw + nw)) / math.log(1 + fwnw))
        else:
            num_steps = int(math.trunc((tfar - tnear) / nw + 1))

    # 5. Ray Marching
    colors = [vec4(0.0, 0.0, 0.0, 0.0)] * num_layers
    depths = [0.0] * num_layers
    layer_idx = 0
    current_domain_idx = 0

    if tnear < tfar:
        step = tnear
        wpos = mix(wfront, wback, step)
        v = vec4(0.0, 0.0, 0.0, 0.0)

        for i in range(num_steps):
            if current_domain_idx >= num_domains:
                break

            # Accumulate volume data at wpos
            v = max_vec4(v, sample_volume(wpos))

            # Update step
            if fixed_step_size:
                step += step_width
            else:
                step += nw + step * fwnw

            # Check domain boundary or termination
            if step > domain_end_points[current_domain_idx] or i == num_steps - 1 or v[3] >= 0.99:
                if step > domain_end_points[current_domain_idx]:
                    current_domain_idx += 1

                if math.floor(v[3] * 255.0) > 0:
                    colors[layer_idx] = v
                    depths[layer_idx] = step
                    layer_idx += 1

                    if v[3] >= 0.99:
                        break

                v = vec4(0.0, 0.0, 0.0, 0.0)

    # 6. Clear Remaining Layers
    for i in range(layer_idx, num_layers):
        colors[i] = vec4(0.0, 0.0, 0.0, 0.0)
        depths[i] = 0.0

    # 7. Store Results
    for i in range(num_layers):
        layered_colors[i, pixel_x, pixel_y] = colors[i]
        layered_depths[i, pixel_x, pixel_y] = depths[i]
```

**Parameters:**
- `fixedStepSize`: Boolean, typically `true` [S1, unofficial].
- `stepsPerVoxel`: Float, typically `2.0` [S1, unofficial].
- `numLayers`: Integer, typically `8` [S1, unofficial].
- `MAX_NUM_LAYERS`: Constant, `32` [S1, unofficial].
- `fwnw`: Float, used in variable step size. Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
- If `tnear >= tfar`, all layers are cleared to 0 [S1, unofficial].
- Early termination occurs if `v.a >= 0.99`, potentially leaving some domains unprocessed [S1, unofficial].
- Empty fragments (`alpha <= 0`) are not stored to avoid active fragments behind empty ones [S1, unofficial].
- Variable step size falls back to linear if `fwnw <= 0.00001` [S1, unofficial].
- Precision issues may arise in logarithmic step calculation if `fwnw` is very small [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Fixed step size is simpler but may waste samples in empty space. Variable step size maintains constant angular resolution [S1, unofficial].
- **Strengths:** Supports multi-layer compositing, handles multiple volume domains efficiently [S1, unofficial].
- **Limitations:** Limited by `MAX_NUM_LAYERS`, early termination may lose detail, bubble sort is inefficient for large numbers of domains [S1, unofficial].
- **When to use:** When multi-layer output is needed for compositing or when volumes are spatially separated into distinct domains [S1, unofficial].
- **When not to use:** For single-pass rendering without layer separation, or when high precision in variable step size is critical and `fwnw` is not well-defined [S1, unofficial].

## Background
The method originates from the LiV-renderer repository [S1, unofficial].

## Sources
[S1] aryaman-gupta/LiV-renderer, https://github.com/aryaman-gupta/LiV-renderer, fetched 2026-10-27 (unofficial)
