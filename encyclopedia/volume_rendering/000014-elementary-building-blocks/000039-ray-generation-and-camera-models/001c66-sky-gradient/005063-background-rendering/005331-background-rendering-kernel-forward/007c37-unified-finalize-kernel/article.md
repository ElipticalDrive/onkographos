# Unified Finalize Kernel
## Overview
The Unified Finalize Kernel is a CUDA kernel that computes the final pixel color for a ray in a volume rendering pipeline [S1, unofficial]. It serves as the final stage in the rendering loop, combining the result of ray marching (either a single hit or multiple weighted hits) with a background color, applying transfer functions, and handling optional features like point light markers, reprojection data storage, and temporal accumulation [S1, unofficial]. It distinguishes itself from sibling methods by unifying the finalization logic for both single-hit (wavefront tracker) and multi-wavefront (MIS-weighted) tracking modes into a single execution path, while also integrating ray budgeting and reprojection logic [S1, unofficial].

## How it works
The kernel operates on a per-pixel basis, indexed by $(x, y)$ and a corresponding `ray_idx` [S1, unofficial]. It retrieves ray state, computes a background color, processes the ray's hit information according to the active tracking mode, applies transfer functions, handles optional lighting and reprojection, and writes the final color to the framebuffer [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `x`, `y`: Pixel coordinates [S1, unofficial].
- `ray_idx`: Index into global state arrays [S1, unofficial].
- `launchParams`: Contains `backgroundColor`, `enablePointLight`, `enableReprojection`, `enableRayBudgeting`, `rayBudgetMode`, `accumID`, `frameID`, `stbnSampleCount`, `stbnAdaptivity`, `QUANTILE_STBN_HIST_UPDATE_PERIOD`, `kLightMarkerColorR`, `kLightMarkerColorG`, `kLightMarkerColorB` [S1, unofficial].
- `state`: Ray state structure containing `sample` (hit value), `is_light_hit()`, `ray` (origin, direction, range), `t_grid` [S1, unofficial].
- `mw_extras`: Array of `MultiWavefrontExtras` structures indexed by `ray_idx` [S1, unofficial]. Contains `mis_weight_sum`, `mis_weighted_color`, `best_hit_value`, `best_hit_t` [S1, unofficial].
- `grid`: Macrocell grid structure with `bounds` (min, max), `dims` (x, y, z) [S1, unofficial].
- `surface_hit`, `surfaceT`: Boolean and float indicating a surface hit and its distance [S1, unofficial].
- `reprojWorldPos`: Boolean indicating if reprojection position storage is enabled [S1, unofficial].
- `accumBuffer`: Accumulation buffer array [S1, unofficial].
- `framebuffer`: Output framebuffer [S1, unofficial].
- `width`, `height`: Image dimensions [S1, unofficial].
- `mode`: Tracking mode (`SINGLE_HIT` or `MIS_WEIGHTED`) [S1, unofficial].

**Outputs:**
- `framebuffer[x, y]`: Final color (float4) [S1, unofficial].
- `reprojBuffer`: World-space hit position (if enabled) [S1, unofficial].
- `accumBuffer`: Updated accumulation buffer (if enabled) [S1, unofficial].
- Internal state updates for ray budgeting (skip countdowns) [S1, unofficial].

### Data Structures
- `float4`: RGBA color, where `.w` is alpha [S1, unofficial].
- `Ray`: Struct with `origin` (float3), `direction` (float3), `range` (float2, min/max t) [S1, unofficial].
- `MultiWavefrontExtras`: Struct with `mis_weight_sum` (float), `mis_weighted_color` (float3), `best_hit_value` (float), `best_hit_t` (float) [S1, unofficial].
- `GridBounds`: Struct with `min` (float3), `max` (float3) [S1, unofficial].
- `GridDims`: Struct with `x`, `y`, `z` (int) [S1, unofficial].

### Steps
1. **Initialization**: Compute `x`, `y`, and `ray_idx`. Return if out of bounds [S1, unofficial].
2. **Background Color**: Get `launchParams.backgroundColor` [S1, unofficial]. Check for surface hit via `getSurfaceHitForPixel` [S1, unofficial]. If hit, shade surface at hit point [S1, unofficial]. Set `backColor = surface_color` (or shaded surface color) [S1, unofficial].
3. **Mode-Specific Hit Processing**:
   - **SINGLE_HIT Mode**: If `state.sample` is not NaN, compute `hit_color = applyTransferFunction(state.sample)`, set `hit_color.w = 1.0`, and compute `finalColor = over(hit_color, backColor)` [S1, unofficial]. Else if `launchParams.enablePointLight` is true and `state.is_light_hit()` is true, set `finalColor = make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0)` [S1, unofficial]. Else set `finalColor = backColor` [S1, unofficial].
   - **MIS_WEIGHTED Mode**: Retrieve `extras = mw_extras[ray_idx]` [S1, unofficial]. If `extras.mis_weight_sum > 1e-10`, compute `inv_weight = 1.0 / extras.mis_weight_sum`, then `hit_color = make_float4(extras.mis_weighted_color.x * inv_weight, extras.mis_weighted_color.y * inv_weight, extras.mis_weighted_color.z * inv_weight, 1.0)`, and `finalColor = over(hit_color, backColor)` [S1, unofficial]. Else if `!isnan(extras.best_hit_value)`, compute `hit_color = applyTransferFunction(extras.best_hit_value)`, set `hit_color.w = 1.0`, and `finalColor = over(hit_color, backColor)` [S1, unofficial]. Else if `launchParams.enablePointLight` is true and `state.is_light_hit()` is true, set `finalColor = make_float4(kLightMarkerColorR, kLightMarkerColorG, kLightMarkerColorB, 1.0)` [S1, unofficial]. Else set `finalColor = backColor` [S1, unofficial].
4. **Reprojection Position Storage** (if `launchParams.enableReprojection` and `reprojWorldPos` are true): Initialize `validHit = false`, `hitT_world = 0.0` [S1, unofficial].
   - **SINGLE_HIT Mode**: If `!isnan(state.sample)` and `macrocellGrid` exists, compute `wbs = grid.bounds.max - grid.bounds.min`, `w2g = make_float3(float(grid.dims.x)/wbs.x, float(grid.dims.y)/wbs.y, float(grid.dims.z)/wbs.z)`, `gd = state.ray.direction * w2g`, `gdl = length_f3(gd)` [S1, unofficial]. If `gdl > 1e-8`, compute `hitT_world = state.ray.range.x + state.t_grid / gdl`, set `validHit = true` [S1, unofficial].
   - **MIS_WEIGHTED Mode**: If `extras.best_hit_t < 1e19`, set `hitT_world = extras.best_hit_t`, set `validHit = true` [S1, unofficial].
   - If `!validHit` and `surface_hit` is true, set `hitT_world = surfaceT`, set `validHit = true` [S1, unofficial].
   - If `validHit`, compute `hp = state.ray.origin + hitT_world * state.ray.direction` and call `reprojStoreHit(ray_idx, hp)` [S1, unofficial]. Else call `reprojStoreMiss(ray_idx)` [S1, unofficial].
5. **Ray Budgeting and Accumulation**:
   - If `launchParams.enableRayBudgeting` and `rayBudgetMode == 1` and `accumBuffer` exists and `stbnSampleCount > 0`, call `stbnAccumulate(ray_idx, finalColor)`, then `finalColor = stbnGetDisplayColor(ray_idx)` [S1, unofficial].
   - If `launchParams.enableRayBudgeting` and (`rayBudgetMode == 2` or `rayBudgetMode == 3`) and `accumBuffer` exists and `stbnSampleCount > 0`, compute `updateDivergence = (rayBudgetMode != 3) || (stbnAdaptivity > 1e-6 && ((frameID & (QUANTILE_STBN_HIST_UPDATE_PERIOD - 1)) == 0))` [S1, unofficial]. If `updateDivergence`, call `rayBudgetComputeDivergence(finalColor, ray_idx)` [S1, unofficial]. Then call `stbnAccumulate(ray_idx, finalColor)` and `finalColor = stbnGetDisplayColor(ray_idx)` [S1, unofficial].
   - Else (histogram mode or budgeting disabled), compute `divergence = rayBudgetComputeDivergence(finalColor, ray_idx)` [S1, unofficial]. If `launchParams.enableAccumulation` and `accumID > 0` and `accumBuffer` exists, compute `accum_idx = y * width + x`, `accum_color = accumBuffer[accum_idx]`, `weight_new = 1.0 / (accumID + 1)`, `weight_old = accumID / (accumID + 1)` [S1, unofficial]. Update `finalColor` components: `finalColor.c = finalColor.c * weight_new + accum_color.c * weight_old` for `c` in `{x, y, z, w}` [S1, unofficial]. Set `accumBuffer[accum_idx] = finalColor` [S1, unofficial]. Else if `launchParams.enableAccumulation` and `accumBuffer` exists but `accumID` is not `> 0`, set `accumBuffer[accum_idx] = finalColor` directly [S1, unofficial].
   - Call `rayBudgetAssignSkip(ray_idx, divergence)` to assign skip countdown based on divergence percentile [S1, unofficial].
6. **Write Output**: Call `set_pixel(framebuffer, x, y, width, finalColor)` to write the result [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def make_float4(r, g, b, a):
    return type('float4', (), {'x': r, 'y': g, 'z': b, 'w': a})()

def make_float3(x, y, z):
    return type('float3', (), {'x': x, 'y': y, 'z': z})()

def length_f3(v):
    return math.sqrt(v.x**2 + v.y**2 + v.z**2)

def over(c1, c2):
    out = make_float4(0.0, 0.0, 0.0, 0.0)
    out.w = c1.w + c2.w * (1.0 - c1.w)
    if out.w > 0.0:
        out.x = (c1.x * c1.w + c2.x * c2.w * (1.0 - c1.w)) / out.w
        out.y = (c1.y * c1.w + c2.y * c2.w * (1.0 - c1.w)) / out.w
        out.z = (c1.z * c1.w + c2.z * c2.w * (1.0 - c1.w)) / out.w
    else:
        out.x = c1.x
        out.y = c1.y
        out.z = c1.z
    return out

def unified_finalize_kernel(x, y, ray_idx, launchParams, state, mw_extras, grid, surface_hit, surfaceT, reprojWorldPos, accumBuffer, framebuffer, width, height, mode):
    # 1. Initialization
    if x < 0 or x >= width or y < 0 or y >= height:
        return

    # 2. Background Color
    backColor = launchParams.backgroundColor
    # Source does not specify implementation for surface hit check
    if getSurfaceHitForPixel(x, y):
        # Source does not specify implementation for shading
        surface_color = shade_surface_at_hit_point(x, y)
        backColor = surface_color

    # 3. Mode-Specific Hit Processing
    finalColor = make_float4(0.0, 0.0, 0.0, 0.0)
    
    if mode == "SINGLE_HIT":
        if not math.isnan(state.sample):
            # Source does not specify implementation for transfer function
            hit_color = apply_transfer_function(state.sample)
            hit_color.w = 1.0
            finalColor = over(hit_color, backColor)
        elif launchParams.enablePointLight and state.is_light_hit():
            finalColor = make_float4(launchParams.kLightMarkerColorR, launchParams.kLightMarkerColorG, launchParams.kLightMarkerColorB, 1.0)
        else:
            finalColor = backColor
            
    elif mode == "MIS_WEIGHTED":
        extras = mw_extras[ray_idx]
        if extras.mis_weight_sum > 1e-10:
            inv_weight = 1.0 / extras.mis_weight_sum
            hit_color = make_float4(
                extras.mis_weighted_color.x * inv_weight,
                extras.mis_weighted_color.y * inv_weight,
                extras.mis_weighted_color.z * inv_weight,
                1.0
            )
            finalColor = over(hit_color, backColor)
        elif not math.isnan(extras.best_hit_value):
            # Source does not specify implementation for transfer function
            hit_color = apply_transfer_function(extras.best_hit_value)
            hit_color.w = 1.0
            finalColor = over(hit_color, backColor)
        elif launchParams.enablePointLight and state.is_light_hit():
            finalColor = make_float4(launchParams.kLightMarkerColorR, launchParams.kLightMarkerColorG, launchParams.kLightMarkerColorB, 1.0)
        else:
            finalColor = backColor

    # 4. Reprojection Position Storage
    if launchParams.enableReprojection and reprojWorldPos:
        validHit = False
        hitT_world = 0.0
        
        if mode == "SINGLE_HIT":
            if not math.isnan(state.sample) and grid is not None:
                wbs = make_float3(grid.bounds.max.x - grid.bounds.min.x, grid.bounds.max.y - grid.bounds.min.y, grid.bounds.max.z - grid.bounds.min.z)
                w2g = make_float3(float(grid.dims.x) / wbs.x, float(grid.dims.y) / wbs.y, float(grid.dims.z) / wbs.z)
                gd = make_float3(state.ray.direction.x * w2g.x, state.ray.direction.y * w2g.y, state.ray.direction.z * w2g.z)
                gdl = length_f3(gd)
                if gdl > 1e-8:
                    hitT_world = state.ray.range.x + state.t_grid / gdl
                    validHit = True
        elif mode == "MIS_WEIGHTED":
            if extras.best_hit_t < 1e19:
                hitT_world = extras.best_hit_t
                validHit = True
                
        if not validHit and surface_hit:
            hitT_world = surfaceT
            validHit = True
            
        if validHit:
            hp = make_float3(state.ray.origin.x + hitT_world * state.ray.direction.x, state.ray.origin.y + hitT_world * state.ray.direction.y, state.ray.origin.z + hitT_world * state.ray.direction.z)
            # Source does not specify implementation for reprojection storage
            reproj_store_hit(ray_idx, hp)
        else:
            # Source does not specify implementation for reprojection miss
            reproj_store_miss(ray_idx)

    # 5. Ray Budgeting and Accumulation
    divergence = 0.0
    
    if launchParams.enableRayBudgeting and launchParams.rayBudgetMode == 1 and accumBuffer is not None and launchParams.stbnSampleCount > 0:
        # Source does not specify implementation for STBN accumulation
        stbn_accumulate(ray_idx, finalColor)
        # Source does not specify implementation for STBN display color retrieval
        finalColor = stbn_get_display_color(ray_idx)
        
    elif launchParams.enableRayBudgeting and (launchParams.rayBudgetMode == 2 or launchParams.rayBudgetMode == 3) and accumBuffer is not None and launchParams.stbnSampleCount > 0:
        update_divergence = (launchParams.rayBudgetMode != 3) or (launchParams.stbnAdaptivity > 1e-6 and ((launchParams.frameID & (launchParams.QUANTILE_STBN_HIST_UPDATE_PERIOD - 1)) == 0))
        if update_divergence:
            # Source does not specify implementation for divergence computation
            divergence = ray_budget_compute_divergence(finalColor, ray_idx)
        # Source does not specify implementation for STBN accumulation
        stbn_accumulate(ray_idx, finalColor)
        # Source does not specify implementation for STBN display color retrieval
        finalColor = stbn_get_display_color(ray_idx)
        
    else:
        # Source does not specify implementation for divergence computation
        divergence = ray_budget_compute_divergence(finalColor, ray_idx)
        
        if launchParams.enableAccumulation and launchParams.accumID > 0 and accumBuffer is not None:
            accum_idx = y * width + x
            accum_color = accumBuffer[accum_idx]
            weight_new = 1.0 / (launchParams.accumID + 1)
            weight_old = launchParams.accumID / (launchParams.accumID + 1)
            
            finalColor.x = finalColor.x * weight_new + accum_color.x * weight_old
            finalColor.y = finalColor.y * weight_new + accum_color.y * weight_old
            finalColor.z = finalColor.z * weight_new + accum_color.z * weight_old
            finalColor.w = finalColor.w * weight_new + accum_color.w * weight_old
            
            accumBuffer[accum_idx] = finalColor
        elif launchParams.enableAccumulation and accumBuffer is not None:
            accum_idx = y * width + x
            accumBuffer[accum_idx] = finalColor
            
    # Source does not specify implementation for skip assignment
    ray_budget_assign_skip(ray_idx, divergence)

    # 6. Write Output
    # Source does not specify implementation for pixel writing
    set_pixel(framebuffer, x, y, width, finalColor)
```

### Parameters and Typical Values
- `kLightMarkerColorR`, `kLightMarkerColorG`, `kLightMarkerColorB`: Constants for point light marker color [S1, unofficial].
- `1e-10`: Threshold for `mis_weight_sum` validity [S1, unofficial].
- `1e-8`: Threshold for `gdl` to avoid division by zero [S1, unofficial].
- `1e19`: Threshold for `best_hit_t` validity [S1, unofficial].
- `QUANTILE_STBN_HIST_UPDATE_PERIOD`: Constant for histogram update frequency [S1, unofficial].

### Edge Cases and Pitfalls
- **Division by Zero**: `gdl` must be checked against `1e-8` before division. `mis_weight_sum` must be checked against `1e-10` [S1, unofficial].
- **NaN Handling**: `state.sample` and `extras.best_hit_value` must be checked for NaN [S1, unofficial].
- **Boundary Conditions**: Pixel coordinates must be checked against image dimensions [S1, unofficial].
- **Precision**: Floating-point comparisons should use appropriate epsilon values [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] alpers-git/VIZ-INR, https://github.com/alpers-git/VIZ-INR, fetched 2026-10-31 (unofficial)
