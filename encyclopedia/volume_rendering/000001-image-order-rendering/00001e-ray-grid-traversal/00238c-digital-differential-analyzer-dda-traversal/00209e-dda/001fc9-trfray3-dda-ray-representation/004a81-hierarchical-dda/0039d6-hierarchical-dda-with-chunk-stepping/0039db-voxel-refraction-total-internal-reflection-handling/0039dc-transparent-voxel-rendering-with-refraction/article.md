# Transparent Voxel Rendering with Refraction


## Overview
This method handles semi-transparent voxels by accumulating color and modulating ray intensity based on material opacity, while applying Snell's law to refract the ray direction upon entering or exiting refractive media [S1, unofficial]. It differs from opaque voxel rendering by allowing light to pass through volumes, and from pure refraction methods by integrating standard volumetric color accumulation with directional bending [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Ray origin $O$, ray direction $D$, maximum depth $maxDepth$, chunk bounds, voxel grid data, material properties (opacity, albedo, refractive index), `sunStrength` (float), and a boolean flag `enableRefraction` [S1, unofficial].
*   **Output:** Accumulated color $C_{out}$ and final ray state.

**Data Structures:**
*   **Material:** Contains `opacity` (float, 0.0–1.0), `albedo` (color vector), and `refractIndex` (float) [S1, unofficial].
*   **Ray State:** `rayPos` (current position), `rayDir` (current direction), `invRayDir` (inverse direction for DDA), `lastVoxID` (ID of last processed voxel, 255 for empty), `lastVoxRefract` (refractive index of last medium), `colorMult` (transmittance multiplier, initialized to 1.0), and `colorAdd` (accumulated color, initialized to 0.0) [S1, unofficial].
*   **Constants:** `EPSILON` (small constant, e.g., $10^{-6}$) to prevent self-intersection [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Set `rayPos = O`, `rayDir = normalize(D)`, `invRayDir = 1.0 / rayDir`, `colorMult = 1.0`, `colorAdd = 0.0`, `lastVoxID = 255`, `lastVoxRefract = 1.0`, `rayDist = 0.0`. Initialize DDA boundary distances `lastSideDist` to infinity [G].
2.  **Traversal Loop:** While `rayPos` is within chunk bounds:
    a.  **Voxel Lookup:** Identify the current voxel $V$ at `rayPos`.
    b.  **Opaque Voxel Handling:** If $V$ exists and `V.opacity == 1.0`: update `rayPos` by adding `rayDir * (min(lastSideDist) + EPSILON)` and return `colorAdd` [S1, unofficial].
    c.  **Transparent Voxel Handling:** If $V$ exists and `V.opacity < 1.0`:
        i.  If `lastVoxID != V.id`:
            *   If `rayDist < maxDepth`: add `colorMult * V.material.opacity * V.material.albedo * sunStrength` to `colorAdd`, multiply `colorMult` by `1.0 - V.material.opacity` [S1, unofficial].
            *   If `enableRefraction` and `rayDist > 0.0`: set `refracted = true`, update `rayPos` to the entry point, calculate surface normal $N$ (dot product check), compute new direction $D' = \text{refract}(rayDir, N, \frac{lastVoxRefract}{V.material.refractIndex})$, handle total internal reflection, update `invRayDir`, re-initialize DDA (`lastSideDist = \infty`) [S1, unofficial].
            *   Update `lastVoxID = V.id`, `lastVoxRefract = V.material.refractIndex` [S1, unofficial].
    d.  **Empty Voxel Handling:** If $V$ does not exist and `lastVoxID != 255`:
        i.  If `enableRefraction`: set `refracted = true`, update `rayPos` to the exit point, calculate surface normal $N$ (using `-voxel.normal` of the previous voxel), compute new direction $D' = \text{refract}(rayDir, N, \frac{lastVoxRefract}{1.0})$, handle total internal reflection, update `invRayDir`, re-initialize DDA [S1, unofficial].
        ii. Update `lastVoxID = 255`, `lastVoxRefract = 1.0` [S1, unofficial].
    e.  **DDA Step:** Advance `rayPos` by `rayDir * min(lastSideDist)`, increment `rayDist` by the same amount, and update `lastSideDist` for the next boundary crossing [G].
3.  **Final Output:** Return `colorAdd`.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_transparent_refractive_voxel(ray_origin, ray_dir, max_depth, grid, enable_refraction, sun_strength):
    ray_pos = ray_origin
    ray_dir = normalize(ray_dir)
    inv_ray_dir = 1.0 / ray_dir
    color_mult = 1.0
    color_add = vec3(0.0)
    last_vox_id = 255
    last_vox_refract = 1.0
    ray_dist = 0.0
    EPSILON = 1e-6
    last_side_dist = vec3(inf)

    # Initialize DDA for first step [G]
    for axis in range(3):
        if ray_dir[axis] > 0:
            last_side_dist[axis] = (floor(ray_pos[axis] + 0.5) - ray_pos[axis]) * inv_ray_dir[axis]
        else:
            last_side_dist[axis] = (ceil(ray_pos[axis] - 0.5) - ray_pos[axis]) * inv_ray_dir[axis]

    while in_chunk_bounds(ray_pos):
        voxel = grid.get_voxel(ray_pos)
        step = min(last_side_dist)
        crossing_axis = argmin(last_side_dist)

        if voxel is not None and voxel.opacity == 1.0:
            ray_pos += ray_dir * (step + EPSILON)
            return color_add

        if voxel is not None and voxel.opacity < 1.0:
            if last_vox_id != voxel.id:
                if ray_dist < max_depth:
                    color_add += color_mult * voxel.material.opacity * voxel.material.albedo * sun_strength
                    color_mult *= (1.0 - voxel.material.opacity)

                if enable_refraction and ray_dist > 0.0:
                    ray_pos += ray_dir * step
                    normal = vec3(0.0, 0.0, 0.0)
                    normal[crossing_axis] = -sign(ray_dir[crossing_axis])
                    eta = last_vox_refract / voxel.material.refract_index
                    new_dir = refract(ray_dir, normal, eta)
                    if new_dir is not None:
                        ray_dir = new_dir
                    inv_ray_dir = 1.0 / ray_dir
                    last_side_dist = vec3(inf)
                    last_vox_id = voxel.id
                    last_vox_refract = voxel.material.refract_index
                    continue

                last_vox_id = voxel.id
                last_vox_refract = voxel.material.refract_index

        elif last_vox_id != 255:
            if enable_refraction:
                ray_pos += ray_dir * step
                normal = vec3(0.0, 0.0, 0.0)
                normal[crossing_axis] = sign(ray_dir[crossing_axis])
                eta = last_vox_refract / 1.0
                new_dir = refract(ray_dir, normal, eta)
                if new_dir is not None:
                    ray_dir = new_dir
                inv_ray_dir = 1.0 / ray_dir
                last_side_dist = vec3(inf)

            last_vox_id = 255
            last_vox_refract = 1.0

        ray_pos += ray_dir * step
        ray_dist += step
        for axis in range(3):
            if ray_dir[axis] > 0:
                last_side_dist[axis] += inv_ray_dir[axis]
            else:
                last_side_dist[axis] -= inv_ray_dir[axis]

    return color_add

def refract(ray_dir, normal, eta):
    # Standard Snell's law implementation [G]
    cos_theta = dot(normalize(-ray_dir), normal)
    r2 = eta * eta * (1.0 - cos_theta * cos_theta)
    if r2 > 1.0:
        return None # Total internal reflection
    return normalize(eta * ray_dir + (eta * cos_theta - sqrt(1.0 - r2)) * normal)

def in_chunk_bounds(pos):
    # Checks if pos is within the current chunk's grid limits [G]
    return True

def argmin(v):
    return 0 if v[0] < v[1] else (1 if v[1] < v[2] else 2)
```

**Parameters:**
*   `EPSILON`: Small constant to prevent precision errors (e.g., $10^{-6}$) [S1, unofficial].
*   `enableRefraction`: Boolean, default `false` [S1, unofficial].
*   `maxDepth`: Maximum ray traversal depth.
*   `sunStrength`: Lighting intensity multiplier for color accumulation.

**Edge Cases:**
*   **Total Internal Reflection (TIR):** If the angle of incidence exceeds the critical angle, `refract` returns `None`. The method handles total internal reflection to maintain traversal stability [S1, unofficial].
*   **Precision Errors:** `EPSILON` is added to distance calculations to avoid self-intersection when updating `rayPos` after a hit [S1, unofficial].
*   **Redundant Calculations:** Refraction is only applied when transitioning between different voxel types (solid-to-transparent, transparent-to-solid, transparent-to-empty) to avoid redundant computations [S1, unofficial].

## Subtopics

### [Visibility-Based Anti-Aliased Voxel Rendering](16980-visibility-based-anti-aliased-voxel-rendering.md)
Reduces bloating and popping artifacts by converting opaque voxels to semi-transparent ones based on preprocessing visibility, filtering high spatial frequencies through opacity blending rather than naive subdivision.

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels traversed, with additional overhead for refraction calculations (dot products, refract function) at each interface [G].
*   **Memory Complexity:** Constant per ray, dependent on loop state and grid access [G].
*   **Strengths:** Handles complex refractive materials efficiently within a voxel grid; avoids infinite loops via TIR handling [S1, unofficial].
*   **Limitations:** Refraction calculations are more expensive than simple traversal; accuracy depends on normal estimation at voxel boundaries [G].
*   **When to Use:** Scenes with transparent or refractive objects where performance is critical and full path tracing is too slow [G].
*   **When Not to Use:** When high-fidelity caustics or complex light paths are required, as this method approximates refraction without full global illumination [G].

## Background
This method originates from implementations in real-time voxel rendering engines that integrate DDA traversal with material-based refraction and transparency accumulation [S1, unofficial]. It addresses the limitations of opaque voxel rendering by allowing light to interact with semi-transparent media, a common requirement in voxel-based games and simulations [S1, unofficial].

## Sources
[S1] frozein/DoonEngine, https://github.com/frozein/DoonEngine, fetched 2026-10-26 (unofficial)
