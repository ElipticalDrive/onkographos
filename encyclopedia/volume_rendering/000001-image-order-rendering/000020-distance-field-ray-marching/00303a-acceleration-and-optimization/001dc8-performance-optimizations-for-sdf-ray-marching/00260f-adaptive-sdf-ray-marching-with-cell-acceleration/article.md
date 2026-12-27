# Adaptive SDF Ray Marching with Cell Acceleration


## Overview
This method renders signed distance field (SDF) scenes by marching a ray through the field using an acceleration structure to skip empty space, adaptive step sizing, and sign-change detection for surface refinement [S1, unofficial]. It differs from standard sphere tracing by integrating a spatial acceleration structure that provides lower bounds on distance, allowing larger steps in empty regions while maintaining precision near surfaces [S1, unofficial].

## How it works
**Inputs:** Ray origin $r_o$, ray direction $r_d$, scene bounds ($boundsEnter$, $boundsExit$), acceleration structure data, maximum distance $MAX\_DIST$, maximum steps $MAX\_STEPS$ [S1, unofficial].
**Outputs:** Hit distance $dist$, termination code [S1, unofficial].

**Data Structures:**
*   **Acceleration Cell:** Contains `accelStart`, `accelCount`, and `cellExit` (distance to cell boundary) [S1, unofficial].
*   **Shape Data:** Metadata for SDF primitives (scale, rotation, etc.) accessed via texture lookups if needed for exact evaluation [S1, unofficial].

**Parameters:**
*   $SPHERE\_TRACE\_SAFETY$: Multiplier for sphere tracing step size to prevent overshooting [S1, unofficial].
*   $ACCEL\_EXACT\_REFINE\_DIST$: Threshold for $d_{Lower}$ to trigger exact SDF evaluation instead of using the lower bound [S1, unofficial].
*   $ACCEL\_MIN\_CELL\_EXIT\_REFINE$: Minimum cell exit distance to trigger refinement [S1, unofficial].
*   $over\_relax$: Over-relaxation factor for step size calculation [G].

**Steps:**
1.  Compute ray origin $r_o$ and direction $r_d$ [S1, unofficial].
2.  Intersect scene bounds to get $boundsEnter$ and $boundsExit$ [S1, unofficial].
3.  Initialize $marchDist = \max(0.0, boundsEnter)$, $marchEnd = \min(MAX\_DIST, boundsExit)$ [S1, unofficial].
4.  Loop $i$ from 0 to $MAX\_STEPS$: if $i \ge marchLimit$, break [S1, unofficial].
5.  Evaluate $hitPos = r_o + r_d \cdot marchDist$ [S1, unofficial].
6.  Query acceleration cell: `getAccelCellData(hitPos, cell, accelStart, accelCount, forceFullScan)` [S1, unofficial].
7.  Determine $d_{Scene}$: If cell found and not `forceFullScan`, compute $cellExit$ [S1, unofficial]. If $accelCount > 0$, get $d_{Lower} = sceneSDFDistanceLowerBoundForAccelRange(accelStart, accelCount, hitPos)$ [S1, unofficial]. If $d_{Lower} \le ACCEL\_EXACT\_REFINE\_DIST$ or $cellExit \le ACCEL\_MIN\_CELL\_EXIT\_REFINE$, set $d_{Scene} = sceneSDFDistanceExact(hitPos)$ [S1, unofficial]. Else, set $d_{Scene} = d_{Lower}$ [S1, unofficial]. Else if $accelCount == 0$, set $d_{Scene} = cellExit$ [S1, unofficial]. If no cell, set $d_{Scene} = sceneSDFDistanceExact(hitPos)$ [S1, unofficial].
8.  Compute $hitEps = getAdaptiveHitEpsilon(marchDist)$ [S1, unofficial].
9.  If $|d_{Scene}| < hitEps$, hit detected, set $dist = marchDist$, $terminationCode = 1$, break [S1, unofficial].
10. If $havePrev$ and $prevDist > 0.0$ and $d_{Scene} < 0.0$, refine surface crossing: call `refineSurfaceCrossing(ro, rd, prevT, marchDist)`, set $dist$, $terminationCode = 2$, break [S1, unofficial].
11. Compute $stepDist = \max(|d_{Scene}| \cdot SPHERE\_TRACE\_SAFETY \cdot over\_relax, hitEps \cdot 0.33)$ [S1, unofficial]. If in cell, $stepDist = \min(stepDist, cellExit + hitEps \cdot 0.5)$ [S1, unofficial].
12. Update $havePrev = true$, $prevDist = d_{Scene}$, $prevT = marchDist$, $marchDist += stepDist$ [S1, unofficial]. If $marchDist > marchEnd$, break [S1, unofficial].

**Pseudocode:**
```python
import math

def adaptive_sdf_ray_marching(ro, rd, bounds_enter, bounds_exit, max_dist, max_steps, accel_structure):
    march_dist = max(0.0, bounds_enter)
    march_end = min(max_dist, bounds_exit)
    have_prev = False
    prev_dist = 0.0
    prev_t = 0.0
    SPHERE_TRACE_SAFETY = 1.0  # [G] Standard sphere tracing multiplier
    ACCEL_EXACT_REFINE_DIST = 1e-4  # [G] Typical threshold
    ACCEL_MIN_CELL_EXIT_REFINE = 1e-4  # [G] Typical threshold
    over_relax = 1.0  # [G] Over-relaxation factor

    for i in range(max_steps):
        if i >= max_steps:
            break

        hit_pos = [ro[0] + rd[0] * march_dist, ro[1] + rd[1] * march_dist, ro[2] + rd[2] * march_dist]

        cell, accel_start, accel_count, force_full_scan = get_accel_cell_data(hit_pos, accel_structure)

        if cell is not None and not force_full_scan:
            cell_exit = compute_cell_exit(cell, hit_pos, rd)
            if accel_count > 0:
                d_lower = scene_sdf_distance_lower_bound_for_accel_range(accel_start, accel_count, hit_pos)
                if d_lower <= ACCEL_EXACT_REFINE_DIST or cell_exit <= ACCEL_MIN_CELL_EXIT_REFINE:
                    d_scene = scene_sdf_distance_exact(hit_pos)
                else:
                    d_scene = d_lower
            else:
                d_scene = cell_exit
        else:
            d_scene = scene_sdf_distance_exact(hit_pos)

        hit_eps = get_adaptive_hit_epsilon(march_dist)

        if abs(d_scene) < hit_eps:
            return march_dist, 1

        if have_prev and prev_dist > 0.0 and d_scene < 0.0:
            dist, _ = refine_surface_crossing(ro, rd, prev_t, march_dist)
            return dist, 2

        step_dist = max(abs(d_scene) * SPHERE_TRACE_SAFETY * over_relax, hit_eps * 0.33)
        if cell is not None:
            step_dist = min(step_dist, cell_exit + hit_eps * 0.5)

        have_prev = True
        prev_dist = d_scene
        prev_t = march_dist
        march_dist += step_dist

        if march_dist > march_end:
            break

    return march_dist, 0

def get_accel_cell_data(hit_pos, accel_structure):
    # [G] Standard acceleration structure query; returns cell data or None
    return None, 0, 0, False

def compute_cell_exit(cell, hit_pos, rd):
    # [G] Ray-AABB exit distance calculation
    t_min = -1e9
    t_max = 1e9
    for i in range(3):
        if abs(rd[i]) < 1e-8:
            if hit_pos[i] < cell.min[i] or hit_pos[i] > cell.max[i]:
                return 1e9
        else:
            t1 = (cell.min[i] - hit_pos[i]) / rd[i]
            t2 = (cell.max[i] - hit_pos[i]) / rd[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    return t_max if t_max > t_min else 1e9

def scene_sdf_distance_lower_bound_for_accel_range(start, count, hit_pos):
    # [G] Conservative lower bound from acceleration structure
    return max(0.0, scene_sdf_distance_exact(hit_pos) * 0.5)

def scene_sdf_distance_exact(hit_pos):
    # [G] Standard scene SDF evaluation (example: unit sphere at origin)
    return math.sqrt(hit_pos[0]**2 + hit_pos[1]**2 + hit_pos[2]**2) - 1.0

def get_adaptive_hit_epsilon(march_dist):
    # [G] Scale epsilon with distance or use fixed value
    return max(1e-4, march_dist * 1e-4)

def refine_surface_crossing(ro, rd, prev_t, curr_t):
    # [G] Bisection refinement between previous and current t
    for _ in range(16):
        mid = (prev_t + curr_t) / 2.0
        mid_pos = [ro[0] + rd[0] * mid, ro[1] + rd[1] * mid, ro[2] + rd[2] * mid]
        d_mid = scene_sdf_distance_exact(mid_pos)
        if d_mid < 0.0:
            curr_t = mid
        else:
            prev_t = mid
    return curr_t, 0
```

**Edge Cases and Pitfalls:**
*   **Surface Crossing:** Detection relies on sign change between previous and current $d_{Scene}$ [S1, unofficial]. If $prevDist > 0$ and $d_{Scene} < 0$, `refineSurfaceCrossing` is called to interpolate the exact hit position, preventing missed thin geometry [S1, unofficial].
*   **Precision:** Using lower bounds from acceleration structures can lead to overshooting if not refined [S1, unofficial]. The $ACCEL\_EXACT\_REFINE\_DIST$ threshold ensures exact evaluation when close to surfaces [S1, unofficial].
*   **Cell Boundaries:** Step size is clamped by cell exit distance to ensure the ray does not skip over potential intersections within a cell [S1, unofficial].

## Subtopics

### [SDF Raymarching & Rendering](4753-sdf-raymarching-rendering.md)
SDF Raymarching & Rendering is a fragment shader technique that renders signed distance field (SDF) scenes by marching a ray through the field to find surface intersections and computing lighting at the hit point. It samples the SDF volume via a procedural function or texture, compares the sampled distance against a threshold to determine surface intersection, and applies procedural coloring and shading. This method builds on [Adaptive SDF Ray Marching with Cell Acceleration](3714-adaptive-sdf-ray-marching-with-cell-acceleration.md) by performing the final surface refinement, shading, and texturing after the acceleration structure has narrowed the search space.

## Operating characteristics
*   **Time Complexity:** Depends on the acceleration structure query cost and the number of steps [S1, unofficial]. In empty space, steps are large due to lower bounds [S1, unofficial]. Near surfaces, steps are small due to adaptive epsilon and exact evaluation [S1, unofficial].
*   **Memory Complexity:** Requires storage for the acceleration structure and scene bounds [S1, unofficial].
*   **Strengths:** Efficiently skips empty space, handles complex SDF scenes, precise surface detection [S1, unofficial].
*   **Limitations:** Requires an acceleration structure, potential for missed thin geometry if sign change detection is not robust [S1, unofficial].
*   **When to Use:** Rendering complex SDF scenes where empty space is significant [S1, unofficial].
*   **When Not to Use:** Not given in the sources.

## Background
This method is derived from techniques described in [S1, unofficial], which combines sphere tracing with acceleration structures for efficient SDF rendering [S1, unofficial]. It addresses the performance bottleneck of standard sphere tracing in large, sparse scenes [S1, unofficial].

## Sources
[S1] TeoGrajqevci/RayMarching_tool, https://github.com/TeoGrajqevci/RayMarching_tool, fetched 2026-10-26 (unofficial)
