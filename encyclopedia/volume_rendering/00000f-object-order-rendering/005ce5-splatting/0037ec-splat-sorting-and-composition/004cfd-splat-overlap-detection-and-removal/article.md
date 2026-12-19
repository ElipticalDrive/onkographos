# Splat Overlap Detection and Removal

Also called: Splat Overlap Detection, Splat Removal

## Overview
Splat Overlap Detection and Removal is a post-processing optimization technique for textured splat-based point clouds that reduces primitive count by identifying and removing redundant overlapping splats [S1]. It addresses the performance bottleneck of rendering high-density splat clouds on mobile devices by minimizing visual holes while preserving sharp details [S1]. Unlike fusion methods that merge geometry into larger ellipses, this method focuses strictly on detecting geometric intersections and eliminating fully covered splats [S1].

## How it works
The method operates on a pair of splats, $i$ and $j$, to determine if splat $j$ is redundant due to overlap with splat $i$ [S1]. The process involves a coarse geometric filter followed by a precise footprint sampling test [S1].

**Inputs:**
*   Splat $i$ (the potential occluder): center $\mathbf{s}_0^i$, major axis vector $\mathbf{u}_0^i$, normal $\mathbf{n}_i$ [S1].
*   Splat $j$ (the potential occludee): center $\mathbf{s}_0^j$, major axis vector $\mathbf{u}_0^j$, normal $\mathbf{n}_j$ [S1].

**Outputs:**
*   A decision to remove splat $j$ from the model if it is deemed fully redundant [S1].

**Data Structures:**
*   Splat representation: Each splat is defined by its 3D center position, a 3D normal vector, and a 2D major axis vector (defining the ellipse orientation and scale in the splat's local plane) [S1].
*   Footprint points: A set of 9 2D points in the coordinate system of splat $i$ [S1].

**Steps:**
1.  **Coarse Distance and Orientation Filter:**
    Calculate the Euclidean distance between the centers of splats $i$ and $j$: $d = \| \mathbf{s}_0^i - \mathbf{s}_0^j \|$ [S1].
    Calculate the sum of the lengths of their major axes: $L = \| \mathbf{u}_0^i \| + \| \mathbf{u}_0^j \|$ [S1].
    Check if the distance is sufficiently small relative to the radii:
    $$ d < 0.8 \cdot L $$
    Additionally, check if the normal vectors form a small angle [S1]. If either condition fails, the splats are not considered overlapping candidates, and the process stops for this pair [S1].

2.  **Contour Sampling:**
    If the coarse filter passes, sample eight uniformly distributed points from the contour (boundary) of splat $j$ [S1]. Let these points be $\mathbf{p}_1, \dots, \mathbf{p}_8$. Include the center of splat $j$, $\mathbf{s}_0^j$, as the ninth point $\mathbf{p}_9$ [S1].

3.  **Projection:**
    Project these nine 3D points onto the 2D plane of splat $i$ [S1].

4.  **Footprint Detection:**
    For each projected point $\mathbf{q}_k$, determine if it lies inside the ellipse defined by splat $i$ [S1]. A point $(x, y)$ is inside the ellipse if it satisfies the standard ellipse inequality in its local frame [G]. Count the number of points that satisfy this condition [G]. Let $N_{\text{footprints}}$ be this count [S1].

5.  **Overlap Decision:**
    *   If $N_{\text{footprints}} < 2$: The overlap is considered negligible or likely to create holes if removed [S1].
    *   If $2 \le N_{\text{footprints}} < 7$: The overlap is relevant, but not total [S1].
    *   If $N_{\text{footprints}} \ge 7$: Splat $j$ is considered fully covered by splat $i$ [S1]. Remove splat $j$ from the model [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def vec_sub(v1, v2):
    return [a - b for a, b in zip(v1, v2)]

def vec_add(v1, v2):
    return [a + b for a, b in zip(v1, v2)]

def vec_scale(v, s):
    return [a * s for a in v]

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))

def norm(v):
    return math.sqrt(sum(a**2 for a in v))

def is_splat_redundant(splat_i, splat_j):
    # 1. Coarse distance and orientation filter [S1]
    dist_centers = norm(vec_sub(splat_i.center, splat_j.center))
    len_u_i = norm(splat_i.major_axis)
    len_u_j = norm(splat_j.major_axis)
    if dist_centers >= 0.8 * (len_u_i + len_u_j):
        return False
    # Check if normal vectors form a small angle [S1]
    if dot(splat_i.normal, splat_j.normal) < 0.9: # [G] Threshold for "small angle"
        return False

    # 2. Sample contour of splat_j [S1]
    contour_points_3d = []
    for k in range(8):
        angle = 2 * math.pi * k / 8
        r = norm(splat_j.major_axis)
        local_pt = [r * math.cos(angle), r * math.sin(angle), 0.0]
        # Transform local 2D point to 3D world using splat basis [G]
        world_pt = vec_add(splat_j.center, vec_add(vec_scale(splat_j.major_axis, local_pt[0]), vec_scale(splat_j.minor_axis, local_pt[1])))
        contour_points_3d.append(world_pt)
    contour_points_3d.append(splat_j.center)

    # 3. Project to splat_i plane [S1]
    projected_points_2d = []
    for p in contour_points_3d:
        # Project 3D point to 2D local coordinates of splat_i [G]
        offset = vec_sub(p, splat_i.center)
        local_x = dot(offset, splat_i.major_axis)
        local_y = dot(offset, splat_i.minor_axis)
        projected_points_2d.append((local_x, local_y))

    # 4. Check footprint inside ellipse_i [S1]
    footprint_count = 0
    a = norm(splat_i.major_axis)
    b = a * 0.5 # [G] Assumed aspect ratio; sources do not specify
    for q in projected_points_2d:
        if (q[0]/a)**2 + (q[1]/b)**2 <= 1.0:
            footprint_count += 1

    # 5. Decision [S1]
    if footprint_count >= 7:
        return True
    return False
```

**Parameters:**
*   Distance threshold factor: 0.8 [S1].
*   Minimum footprints for relevance: 2 [S1].
*   Minimum footprints for removal: 7 [S1].

**Edge Cases:**
*   **Small Overlaps:** The method explicitly avoids correcting small overlaps (fewer than 2 footprints) to prevent the creation of visual holes in the rendered point cloud [S1].
*   **Degenerate Splats:** If a splat has zero area or undefined normal, the distance/angle checks may fail or produce undefined behavior. Standard robustness checks for normal normalization are required [G].

## Subtopics

### [Splat Decimation and Fusion](13387-splat-decimation-and-fusion.md)
A more aggressive post-processing method that not only removes overlapping splats but also merges remaining splats into larger ellipses. It uses the overlap detection as a basis but focuses on reducing primitive count further by fusing geometry, whereas this method focuses on simple removal. Choose this when maximum performance on mobile devices is required and texture fidelity can be slightly relaxed through merging.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G]. The footprint test involves 9 point-in-ellipse checks, which is constant time per pair [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** Significantly reduces rendering time on mobile devices by lowering the number of splats processed during the back-to-front compositing pass [S1].
*   **Strengths:** Preserves sharp details better than simple decimation; minimizes visual holes compared to aggressive merging [S1].
*   **Limitations:** Requires careful threshold tuning to avoid removing valid detail or creating holes [S1].

## Background
The method is described in the work on textured splat-based point clouds for rendering in handheld devices [S1]. It was developed to address the performance limitations of high-density splat models on mobile hardware, where the high number of overlapping splats caused poor frame rates [S1]. The approach builds on merging operators from progressive splatting [S1] but adapts them for a two-stage simplification process (detection/removal followed by fusion) to balance computational cost and visual fidelity [S1].

## Sources
[S1] Textured splat-based point clouds for rendering in handheld devices, https://doi.org/10.1145/2775292.2782779, fetched 2026-11-03
