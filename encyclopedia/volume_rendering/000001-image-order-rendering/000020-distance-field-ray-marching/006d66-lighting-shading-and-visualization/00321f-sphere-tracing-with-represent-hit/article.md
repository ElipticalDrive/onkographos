# Sphere Tracing with Represent Hit

Also called: RayMarch, Sphere Tracing with Surface/Represent Passes, SphereTracingFPass, SphereTracingKPass, Surface/Represent Ray Marching

## Overview
Sphere Tracing with Represent Hit is a deferred rendering technique for Signed Distance Fields (SDFs) that tracks two potential hit points—the primary surface hit and a 'represent' hit (a proxy for the surface at the pixel radius)—to handle transparency and aliasing at object edges [S1, unofficial]. It differs from standard sphere tracing by evaluating visibility and occlusion from two distinct ray origins, selecting the ray with greater visual impact (higher alpha) to trace, and writing results to two separate render targets [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Ray origin (`r.Origin`), ray direction (`r.Direction`), clipping planes (`ClippingPlanes.x` near, `ClippingPlanes.y` far), SDF map texture, `SphereTracingSteps` (loop limit), `RadiusPixel` (pixel radius threshold), `DisableAntiAliasing` flag [S1, unofficial].
*   **Outputs:** Two hit structures: `surfaceHit` (written to render target index 0) and `representHit` (written to render target index 1) [S1, unofficial].

**Data Structures:**
*   `Hit`: Contains `DistanceToWorld` (float), `TraceDistance` (float), `MaterialId` (int), `Position` (float3), `Alpha` (float) [S1, unofficial].
*   `MapSample`: Returns `float2` containing `distance` (x) and `materialId` (y) [S1, unofficial].

**Parameters:**
*   `epsilon`: Adaptive step threshold, calculated as `0.0015 * t` [S1, unofficial].
*   `SphereTracingSteps`: Maximum iterations [S1, unofficial].
*   `RadiusPixel`: Threshold for determining represent hit validity [S1, unofficial].

**Algorithm Steps:**
1.  Initialize `surfaceHit` and `representHit` with near plane clipping distance (`ClippingPlanes.x`) and far plane (`ClippingPlanes.y`). Set `surfaceHit.MaterialId = -1`, `representHit.MaterialId = -1`, `representHit.DistanceToWorld = 1000000`, `representHit.Alpha = 0` [S1, unofficial].
2.  Initialize ray distance `t = ClippingPlanes.x`. Sample the SDF map at `r.Origin + t * r.Direction` to get `currentMap` (float2: distance, material ID). Initialize loop counter `i = 0` [S1, unofficial].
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
class Hit:
    DistanceToWorld: float
    TraceDistance: float
    MaterialId: int
    Position: float3
    Alpha: float

def SphereTracingWithRepresentHit(r, ClippingPlanes, Map, SphereTracingSteps, RadiusPixel, DisableAntiAliasing):
    # Initialize hits
    surfaceHit = Hit()
    surfaceHit.DistanceToWorld = ClippingPlanes.x
    surfaceHit.TraceDistance = ClippingPlanes.y
    surfaceHit.MaterialId = -1
    surfaceHit.Position = float3(0, 0, 0)
    surfaceHit.Alpha = 0.0
    
    representHit = Hit()
    representHit.DistanceToWorld = ClippingPlanes.x
    representHit.TraceDistance = ClippingPlanes.y
    representHit.MaterialId = -1
    representHit.Position = float3(0, 0, 0)
    representHit.Alpha = 0.0
    
    t = ClippingPlanes.x
    currentMap = Map(r.Origin + t * r.Direction)
    representFound = False
    i = 0
    
    while i < SphereTracingSteps:
        epsilon = 0.0015 * t
        
        # Check for surface hit
        if currentMap.x <= epsilon:
            surfaceHit.DistanceToWorld = t
            surfaceHit.TraceDistance = t
            surfaceHit.MaterialId = currentMap.y
            surfaceHit.Position = r.Origin + t * r.Direction
            break
            
        # Guard against negative distance to prevent infinite loop [G]
        step = currentMap.x
        if step < 0.001: step = 0.001
        
        # Sample next point
        nextMap = Map(r.Origin + (t + step) * r.Direction)
        
        # Check represent hit logic
        if currentMap.x < (t * RadiusPixel):
            if nextMap.x > currentMap.x and not representFound:
                representFound = True
            if currentMap.x < representHit.DistanceToWorld:
                if representHit.MaterialId == -1 or representHit.MaterialId == currentMap.y:
                    representHit.DistanceToWorld = t
                    representHit.TraceDistance = t
                    representHit.MaterialId = currentMap.y
                    representHit.Position = r.Origin + t * r.Direction
                    
        # Advance ray
        t += step
        currentMap = nextMap
        i += 1
        
        # Check far clipping
        if t > ClippingPlanes.y:
            surfaceHit.TraceDistance = ClippingPlanes.y
            surfaceHit.MaterialId = -1
            break
            
    # Post-loop processing
    if representHit.MaterialId >= 0:
        representHit.Alpha = 1.0 - representHit.DistanceToWorld / (representHit.TraceDistance * RadiusPixel)
        representHit.Position = r.Origin + representHit.DistanceToWorld * r.Direction
        
    if i == SphereTracingSteps:
        # Fallback hit
        surfaceHit.DistanceToWorld = t
        surfaceHit.TraceDistance = t
        surfaceHit.MaterialId = currentMap.y
        surfaceHit.Position = r.Origin + t * r.Direction
        
    if surfaceHit.MaterialId < 0:
        representHit.Alpha = 0.0
        
    # Deferred shading and lighting evaluation steps not detailed in source [G]
    # RayMarchNoAA(r, surfaceHit, representHit) or RayMarch(r, surfaceHit, representHit)
    # EvaluateHit(id.xy, r, surfaceHit, surface)
    # EvaluateHit(id.xy, r, representHit, represent)
    # WriteSphereTracingData(id.xy, 0, surface)
    # WriteSphereTracingData(id.xy, 1, represent)
```

**Edge Cases and Pitfalls:**
*   **Precision:** The adaptive epsilon `0.0015 * t` scales with distance, which may cause early termination in distant scenes or jitter in close-up views [S1, unofficial].
*   **Boundaries:** Far clipping checks `t > ClippingPlanes.y` to terminate the loop and prevent out-of-bounds texture sampling [S1, unofficial].
*   **Degenerate Input:** Negative SDF values cause backward stepping; clamped to a minimum positive step to prevent infinite loops [G].

## Subtopics

### RayMarch
The core marching function called after hit detection. It handles the actual shading and lighting evaluation for the detected hits. [Link](1728-fbm-sphere-tracing-with-bvh-acceleration.md)

### RayMarchNoAA
A variant of RayMarch that disables anti-aliasing, used when `DisableAntiAliasing` is true. [Link](1728-fbm-sphere-tracing-with-bvh-acceleration.md)

### EvaluateHit
Function that processes the hit data for lighting calculations. [Link](2055-lighting-and-shading-models.md)

### WriteSphereTracingData
Function that writes the final hit data to the render targets. [Link](4968-volumetric-and-atmospheric-rendering.md)

## Operating characteristics
*   **Time Complexity:** O(N) where N is `SphereTracingSteps`. Each step involves a texture lookup and basic arithmetic [S1, unofficial].
*   **Memory Complexity:** O(1) per pixel, storing only the hit structures and loop variables [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Performance scales linearly with resolution and `SphereTracingSteps` [S1, unofficial].
*   **Strengths:** Handles transparency and aliasing at object edges effectively by using the represent hit. Deferred rendering allows for efficient lighting calculations [S1, unofficial].
*   **Limitations:** Requires two render targets. Adaptive epsilon may cause precision issues [S1, unofficial].
*   **When to use:** When rendering SDFs with transparency or aliasing artifacts at edges [S1, unofficial].
*   **When not to use:** When memory bandwidth is a critical bottleneck due to dual render targets [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] SphereTracing, https://github.com/nicoell/SphereTracing, fetched 2026-10-26 (unofficial)
