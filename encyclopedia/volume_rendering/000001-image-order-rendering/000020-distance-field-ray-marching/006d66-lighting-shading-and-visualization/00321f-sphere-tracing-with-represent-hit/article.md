# Sphere Tracing with Represent Hit

Also called: RayMarch, Sphere Tracing with Surface/Represent Passes, SphereTracingFPass, SphereTracingKPass, Surface/Represent Ray Marching

## Overview
Sphere Tracing with Represent Hit is a deferred rendering technique for Signed Distance Fields (SDFs) that tracks both the primary surface hit and a 'represent' hit (a proxy for the surface at the pixel radius) to handle transparency and aliasing at object edges [S1, unofficial]. It differs from standard sphere tracing by evaluating visibility and occlusion from two potential hit points, selecting the ray with greater visual impact (higher alpha) to trace, and writing results to two separate render targets [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin, ray direction, clipping planes (near and far), SDF map texture, `SphereTracingSteps` (loop limit), `RadiusPixel` (pixel radius threshold), and `DisableAntiAliasing` flag [S1, unofficial].
*   **Outputs:** Two hit structures: `surfaceHit` (written to render target index 0) and `representHit` (written to render target index 1) [S1, unofficial].

**Data Structures:**
*   `Hit`: Contains `DistanceToWorld` (float), `TraceDistance` (float), `MaterialId` (int), `Position` (float3), and `Alpha` (float) [S1, unofficial].
*   `MapSample`: Returns a `float2` containing `distance` (x) and `materialId` (y) [S1, unofficial].

**Parameters:**
*   `epsilon`: Adaptive step threshold, calculated as `0.0015 * t` [S1, unofficial].
*   `SphereTracingSteps`: Maximum iterations [S1, unofficial].
*   `RadiusPixel`: Threshold for determining represent hit validity [S1, unofficial].

**Algorithm Steps:**
1.  Initialize `surfaceHit` and `representHit` with near plane clipping distance (`ClippingPlanes.x`) and far plane (`ClippingPlanes.y`) [S1, unofficial]. Set `surfaceHit.MaterialId = -1`, `representHit.MaterialId = -1`, `representHit.DistanceToWorld = 1000000`, `representHit.Alpha = 0` [S1, unofficial].
2.  Initialize ray distance `t = ClippingPlanes.x` [S1, unofficial]. Sample the SDF map at `r.Origin + t * r.Direction` to get `currentMap` (float2: distance, material ID) [S1, unofficial]. Initialize loop counter `i = 0` [S1, unofficial].
3.  Loop `i` from 0 to `SphereTracingSteps - 1`:
    a. Calculate adaptive epsilon: `epsilon = 0.0015 * t` [S1, unofficial].
    b. Check for surface hit: If `currentMap.x <= epsilon`, set `surfaceHit` properties (`DistanceToWorld`, `TraceDistance`, `MaterialId`, `Position`) based on current ray position and break loop [S1, unofficial].
    c. Sample next point: `nextMap = Map(r.Origin + (t + currentMap.x) * r.Direction)` [S1, unofficial].
    d. Check if inside pixel radius: If `currentMap.x < (t * RadiusPixel)`, evaluate represent logic [S1, unofficial].
        i. If `nextMap.x > currentMap.x` (moving away from surface) and `representFound == false`, set `representFound = true` [S1, unofficial].
        ii. If `currentMap.x < representHit.DistanceToWorld` and (`representHit.MaterialId == -1` or `representHit.MaterialId == currentMap.y`), update `representHit` with `currentMap` data [S1, unofficial].
    e. Advance ray: `t += currentMap.x`, `currentMap = nextMap` [S1, unofficial].
    f. Check far clipping: If `t > ClippingPlanes.y`, set `surfaceHit.TraceDistance = ClippingPlanes.y`, `surfaceHit.MaterialId = -1`, and break [S1, unofficial].
4.  After loop, if `representHit.MaterialId >= 0`, calculate `representHit.Alpha = 1.0 - representHit.DistanceToWorld / (representHit.TraceDistance * RadiusPixel)` and update `representHit.Position` [S1, unofficial].
5.  If loop finished without hit (`i == SphereTracingSteps`), use latest `currentMap` data for `surfaceHit` (fallback hit) [S1, unofficial].
6.  Check if material ID is negative; if so, set `representHit.Alpha` to 0 [S1, unofficial].
7.  Perform ray marching: If `DisableAntiAliasing` is true, call `RayMarchNoAA(r, surfaceHit, representHit)`; else call `RayMarch(r, surfaceHit, representHit)` [S1, unofficial].
8.  Evaluate hits: Call `EvaluateHit(id.xy, r, surfaceHit, surface)` and `EvaluateHit(id.xy, r, representHit, represent)` [S1, unofficial].
9.  Write final data: Call `WriteSphereTracingData(id.xy, 0, surface)` and `WriteSphereTracingData(id.xy, 1, represent)` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class float3:
    x: float
    y: float
    z: float
    def __init__(self, x: float, y: float, z: float):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return float3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __mul__(self, scalar): return float3(self.x * scalar, self.y * scalar, self.z * scalar)

class Hit:
    DistanceToWorld: float
    TraceDistance: float
    MaterialId: int
    Position: float3
    Alpha: float

def SphereTracingWithRepresentHit(r_origin, r_direction, clipping_planes, map_func, sphere_tracing_steps, radius_pixel, disable_anti_aliasing):
    # Initialize hits per source [S1, unofficial]
    surface_hit = Hit()
    surface_hit.DistanceToWorld = clipping_planes[0]
    surface_hit.TraceDistance = clipping_planes[1]
    surface_hit.MaterialId = -1
    surface_hit.Position = float3(0, 0, 0)
    surface_hit.Alpha = 0.0

    represent_hit = Hit()
    represent_hit.DistanceToWorld = clipping_planes[0]
    represent_hit.TraceDistance = clipping_planes[1]
    represent_hit.MaterialId = -1
    represent_hit.Position = float3(0, 0, 0)
    represent_hit.DistanceToWorld = 1000000.0  # Override per source [S1, unofficial]
    represent_hit.Alpha = 0.0

    t = clipping_planes[0]
    current_map = map_func(float3(r_origin[0] + t * r_direction[0], r_origin[1] + t * r_direction[1], r_origin[2] + t * r_direction[2]))
    represent_found = False
    i = 0

    while i < sphere_tracing_steps:
        epsilon = 0.0015 * t

        # Check for surface hit [S1, unofficial]
        if current_map[0] <= epsilon:
            surface_hit.DistanceToWorld = t
            surface_hit.TraceDistance = t
            surface_hit.MaterialId = current_map[1]
            surface_hit.Position = float3(r_origin[0] + t * r_direction[0], r_origin[1] + t * r_direction[1], r_origin[2] + t * r_direction[2])
            break

        # Sample next point [S1, unofficial]
        next_t = t + current_map[0]
        next_map = map_func(float3(r_origin[0] + next_t * r_direction[0], r_origin[1] + next_t * r_direction[1], r_origin[2] + next_t * r_direction[2]))

        # Check represent hit logic [S1, unofficial]
        if current_map[0] < (t * radius_pixel):
            if next_map[0] > current_map[0] and not represent_found:
                represent_found = True
            if current_map[0] < represent_hit.DistanceToWorld:
                if represent_hit.MaterialId == -1 or represent_hit.MaterialId == current_map[1]:
                    represent_hit.DistanceToWorld = t
                    represent_hit.TraceDistance = t
                    represent_hit.MaterialId = current_map[1]
                    represent_hit.Position = float3(r_origin[0] + t * r_direction[0], r_origin[1] + t * r_direction[1], r_origin[2] + t * r_direction[2])

        # Advance ray [S1, unofficial]
        t += current_map[0]
        current_map = next_map
        i += 1

        # Check far clipping [S1, unofficial]
        if t > clipping_planes[1]:
            surface_hit.TraceDistance = clipping_planes[1]
            surface_hit.MaterialId = -1
            break

        # Guard against negative t causing inf in downstream math [G]
        if t < clipping_planes[0]:
            break

    # Post-loop processing [S1, unofficial]
    if represent_hit.MaterialId >= 0:
        represent_hit.Alpha = 1.0 - represent_hit.DistanceToWorld / (represent_hit.TraceDistance * radius_pixel)
        represent_hit.Position = float3(r_origin[0] + represent_hit.DistanceToWorld * r_direction[0], r_origin[1] + represent_hit.DistanceToWorld * r_direction[1], r_origin[2] + represent_hit.DistanceToWorld * r_direction[2])

    if i == sphere_tracing_steps:
        # Fallback hit [S1, unofficial]
        surface_hit.DistanceToWorld = t
        surface_hit.TraceDistance = t
        surface_hit.MaterialId = current_map[1]
        surface_hit.Position = float3(r_origin[0] + t * r_direction[0], r_origin[1] + t * r_direction[1], r_origin[2] + t * r_direction[2])

    if surface_hit.MaterialId < 0:
        represent_hit.Alpha = 0.0

    # Deferred shading and lighting evaluation steps not detailed in source [G]
    # RayMarchNoAA(r, surface_hit, represent_hit) or RayMarch(r, surface_hit, represent_hit)
    # EvaluateHit(id.xy, r, surface_hit, surface)
    # EvaluateHit(id.xy, r, represent_hit, represent)
    # WriteSphereTracingData(id.xy, 0, surface)
    # WriteSphereTracingData(id.xy, 1, represent)
```

**Edge Cases and Pitfalls:**
*   **Boundaries:** Far clipping checks `t > ClippingPlanes.y` to terminate the loop and prevent out-of-bounds texture sampling [S1, unofficial].
*   **Degenerate Input:** Negative SDF values cause backward stepping; a guard breaks the loop if `t` drops below the near clipping plane to prevent infinite loops and `inf` results in downstream alpha calculations [G].

## Subtopics

## Operating characteristics
*   **Time Complexity:** O(N) where N is `SphereTracingSteps` [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Handles transparency and aliasing at object edges effectively by using the represent hit. Deferred rendering allows for efficient lighting calculations [S1, unofficial].
*   **Limitations:** Requires two render targets.
*   **When to use:** When rendering SDFs with transparency or aliasing artifacts at edges [S1, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] SphereTracing, https://github.com/nicoell/SphereTracing, fetched 2026-10-26 (unofficial)
