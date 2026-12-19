# Primary Ray Integrator

Also called: Composite Ray Marcher, renderRay

## Overview
The Primary Ray Integrator is a single-function ray integrator that resolves a complete ray by compositing terrain, water, or sky, with cloud volume composited in front and aerial perspective applied [S1, unofficial]. It handles secondary rays by disabling water and cloud passes when the recursion depth exceeds zero [S1, unofficial]. It distinguishes itself from pure volume renderers by explicitly managing the compositing order of distinct geometric layers against volumetric layers within a single traversal pass [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs**:
    *   `ox, oy, oz`: Ray origin coordinates [S1, unofficial].
    *   `dx, dy, dz`: Ray direction vector components [S1, unofficial].
    *   `tMax`: Maximum ray distance for traversal [S1, unofficial].
    *   `depth`: Recursion depth counter. Secondary rays pass `depth` 1 to disable water and cloud passes [S1, unofficial].
    *   `ctx`: RenderContext containing scratch buffers, theme, and camera state [S1, unofficial].
*   **Outputs**:
    *   `result`: The final computed color (Rgb) stored in `RenderScratch` [S1, unofficial].

**Data Structures**
*   **RenderScratch**: A struct initialized to zero on creation, containing:
    *   `result` (Rgb): The output color [S1, unofficial].
    *   `secondary` (Rgb): Buffer for secondary ray results [S1, unofficial].
    *   `surface` (SurfaceShade): Struct holding surface shading data [S1, unofficial].

**Steps**
1.  **Water Plane Intersection**: If `depth` equals zero, test for intersection with the water plane [S1, unofficial]. Compute the limit as the minimum of the water hit distance and `tMax`, or `tMax` if no water hit is detected [S1, unofficial].
2.  **Terrain/Water/Sky Trace**: Trace a ray from the origin along the direction up to the computed limit [S1, unofficial]. Determine the hit kind (`KIND_TERRAIN`, `KIND_WATER`, or `KIND_SKY`) and the distance [S1, unofficial].
3.  **Terrain Hit Handling**: If the hit kind is `KIND_TERRAIN`, compute the hit position $\mathbf{p} = \mathbf{o} + \mathbf{d} \cdot t_{\text{terrain}}$ [S1, unofficial]. Call `shadeTerrain` with the dither angle [S1, unofficial]. Copy the resulting surface color to `result` [S1, unofficial].
4.  **Water Hit Handling**: If the hit kind is `KIND_WATER`, compute the hit position [S1, unofficial]. Call `shadeWater` with `ctx.waterShade` [S1, unofficial]. Copy the resulting surface color to `result` [S1, unofficial].
5.  **Sky Hit Handling**: If no terrain or water hit occurs, call `skyRadiance` with the direction to fill `result` [S1, unofficial].
6.  **Aerial Perspective Application**: If a sky hit occurred, apply sky haze using the vertical component `dy` of the direction vector [S1, unofficial]. Else, compute the hit Y coordinate $y = o_y + d_y \cdot \text{distance}$ [S1, unofficial] and apply aerial perspective using the `distance`, computed `Y`, and direction vector [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def renderRay(ox, oy, oz, dx, dy, dz, tMax, depth, ctx):
    # Initialize scratch buffers to zero
    result = (0.0, 0.0, 0.0)
    secondary = (0.0, 0.0, 0.0)
    surface = {} # SurfaceShade struct placeholder

    # Step 1: Water plane intersection if primary ray
    limit = tMax
    if depth == 0:
        # Test water plane intersection [S1, unofficial]
        water_hit_dist = intersect_water_plane(ox, oy, oz, dx, dy, dz)
        if water_hit_dist is not None and water_hit_dist < tMax:
            limit = water_hit_dist

    # Step 2: Trace ray to determine hit kind
    # Trace ray from origin along direction up to limit [S1, unofficial]
    hit_kind, distance = trace_ray(ox, oy, oz, dx, dy, dz, limit)

    # Step 3, 4, 5: Handle hits
    if hit_kind == KIND_TERRAIN:
        hit_pos = (ox + dx * distance, oy + dy * distance, oz + dz * distance)
        # Call shadeTerrain with dither angle [S1, unofficial]
        shadeTerrain(hit_pos, ctx.theme.terrain.ditherAngle, surface)
        result = surface.color
    elif hit_kind == KIND_WATER:
        hit_pos = (ox + dx * distance, oy + dy * distance, oz + dz * distance)
        # Call shadeWater with ctx.waterShade [S1, unofficial]
        shadeWater(hit_pos, ctx.waterShade, surface)
        result = surface.color
    else:
        # Call skyRadiance with direction to fill result [S1, unofficial]
        result = skyRadiance((dx, dy, dz))

    # Step 6: Apply atmospheric effects
    if hit_kind == KIND_SKY:
        # Apply sky haze using vertical component dy [S1, unofficial]
        apply_sky_haze(result, dy)
    else:
        # Compute hit Y coordinate [S1, unofficial]
        hit_y = oy + dy * distance
        # Apply aerial perspective using distance, Y, and direction [S1, unofficial]
        apply_aerial_perspective(result, distance, hit_y, (dx, dy, dz))

    return result

# Helper stubs for undefined source operations
def intersect_water_plane(ox, oy, oz, dx, dy, dz):
    # Test water plane intersection [S1, unofficial]
    return None
def trace_ray(ox, oy, oz, dx, dy, dz, limit):
    # Trace ray from origin along direction up to limit [S1, unofficial]
    return KIND_SKY, 0.0
def shadeTerrain(hit_pos, dither_angle, surface):
    # Compute surface color from hit position and dither angle [S1, unofficial]
    surface.color = (0.0, 0.0, 0.0)
def shadeWater(hit_pos, water_shade_ctx, surface):
    # Compute surface color from hit position and water shade context [S1, unofficial]
    surface.color = (0.0, 0.0, 0.0)
def skyRadiance(direction):
    # Compute sky color from direction [S1, unofficial]
    return (0.0, 0.0, 0.0)
def apply_sky_haze(result, dy):
    # Apply sky haze using vertical component dy [S1, unofficial]
    pass
def apply_aerial_perspective(result, distance, hit_y, direction):
    # Apply aerial perspective using distance, Y, and direction [S1, unofficial]
    pass
KIND_TERRAIN = 0
KIND_WATER = 1
KIND_SKY = 2
```

**Parameters**
*   `ctx`: RenderContext. Contains scratch buffers, theme configuration, and camera state [S1, unofficial].
*   `depth`: Integer. Controls recursion. Set to 0 for primary rays, 1 for secondary rays [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Infinite Recursion**: Secondary rays (water reflections/refractions) may call back into the primary integrator [S1, unofficial]. This is handled by checking `depth > 0` [S1, unofficial]. When `depth` is greater than zero, water and cloud passes are disabled to prevent infinite loops [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The Primary Ray Integrator is a single-function ray integrator that resolves a complete ray by compositing terrain, water, or sky, with cloud volume composited in front and aerial perspective applied [S1, unofficial]. It handles secondary rays by disabling water and cloud passes when the recursion depth exceeds zero [S1, unofficial]. It distinguishes itself from pure volume renderers by explicitly managing the compositing order of distinct geometric layers against volumetric layers within a single traversal pass [S1, unofficial].

## Sources
[S1] mingderwang/theme1, https://github.com/mingderwang/theme1, fetched 2026-10-27 (unofficial)
