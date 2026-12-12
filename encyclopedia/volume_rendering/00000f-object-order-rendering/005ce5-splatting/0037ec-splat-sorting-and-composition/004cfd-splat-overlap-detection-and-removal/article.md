# Splat Overlap Detection and Removal

Also called: Splat Overlap Detection, Splat Removal

## Overview
Splat Overlap Detection and Removal identifies and eliminates redundant overlapping primitives in textured splat-based point cloud models [S1]. It addresses the performance bottleneck of rendering high-density splat clouds on mobile devices by reducing the primitive count while minimizing visual artifacts such as holes [S1]. It differs from simple decimation by using a geometric footprint test to determine relevance, ensuring that only significant overlaps are removed to preserve sharp details [S1].

## How it works
The method operates on a set of textured splats, where each splat $k$ is defined by its center $\mathbf{s}_k$, major axis vector $\mathbf{u}_k$, and normal vector $\mathbf{n}_k$ [S1]. The algorithm iterates through pairs of splats to detect overlaps and removes redundant ones based on a footprint sampling criterion [S1].

**Inputs:** A list of splats $S = \{s_1, s_2, \dots, s_N\}$ [S1].
**Outputs:** A reduced list of splats $S'$ with overlapping primitives removed [S1].

**Data Structures:**
Each splat $s_i$ contains:
- $\mathbf{s}_i$: 3D center position [S1].
- $\mathbf{u}_i$: 3D major axis vector (direction and length) [S1].
- $\mathbf{n}_i$: 3D normal vector [S1].
- Minor axis length: Not given in the sources.

**Steps:**
1. **Candidate Selection:** For each pair of splats $(i, j)$, check if they are potential merging candidates [S1]. A candidate pair must satisfy two conditions:
   - The distance between centers is small relative to their major axes:
     $$ \|\mathbf{s}_i - \mathbf{s}_j\| < 0.8 \cdot (\|\mathbf{u}_i\| + \|\mathbf{u}_j\|) $$
   - The normal vectors form a small angle [S1].
2. **Footprint Sampling:** If a pair is a candidate, sample eight uniformly distributed points from the contour of splat $j$ [S1]. Include the center $\mathbf{s}_j$ to form a set of nine 2D points [S1].
3. **Projection:** Project these nine points onto the 2D plane of splat $i$ [S1].
4. **Ellipse Test:** Determine if a projected point lies inside the ellipse of splat $i$ [S1].
5. **Overlap Decision:** Count the number of "footprints" (points inside ellipse $i$) [S1].
   - If fewer than two footprints are detected, the overlap is considered negligible and ignored to avoid creating holes [S1].
   - If seven or more footprints are detected, splat $j$ is marked for removal [S1].
   - If two to six footprints are detected, the overlap is relevant for correction but does not trigger direct removal [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(dot(a, a))

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])

def sample_contour(splat, num_points):
    # Returns num_points uniformly distributed on the splat contour.
    # Minor axis length is not given in sources, so a circular contour is used [G].
    u = splat['u']
    n = splat['n']
    length = norm(u)
    v = cross(n, u)
    v_len = norm(v)
    if v_len == 0:
        v = (1, 0, 0) if abs(n[0]) < 0.9 else (0, 1, 0)
        v = cross(n, v)
        v_len = norm(v)
    v_hat = [x / v_len for x in v]
    u_hat = [x / length for x in u]
    points = []
    for k in range(num_points):
        theta = 2.0 * math.pi * k / num_points
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        pt = [u_hat[i]*length*cos_t + v_hat[i]*length*sin_t for i in range(3)]
        points.append(pt)
    return points

def remove_overlaps(splats):
    to_remove = set()
    for i in range(len(splats)):
        for j in range(len(splats)):
            if i == j or j in to_remove:
                continue
            
            s_i = splats[i]
            s_j = splats[j]
            
            # Condition 1: Distance check
            dist_centers = norm([s_i['center'][k] - s_j['center'][k] for k in range(3)])
            sum_major_axes = norm(s_i['u']) + norm(s_j['u'])
            
            if dist_centers >= 0.8 * sum_major_axes:
                continue
            
            # Condition 2: Normal angle check [G]
            if dot(s_i['n'], s_j['n']) < 0.9:
                continue
            
            # Sample 8 contour points + center
            contour_points = sample_contour(s_j, 8)
            test_points = contour_points + [s_j['center']]
            
            # Project to splat i's plane
            footprints = 0
            n_i = s_i['n']
            center_i = s_i['center']
            u_i = s_i['u']
            u_len = norm(u_i)
            u_hat = [x / u_len for x in u_i]
            v_hat = cross(n_i, u_hat)
            v_hat_len = norm(v_hat)
            if v_hat_len > 0:
                v_hat = [x / v_hat_len for x in v_hat]
            else:
                v_hat = [0.0, 0.0, 0.0]
            
            for p in test_points:
                # Project p onto plane of s_i
                vec = [p[k] - center_i[k] for k in range(3)]
                proj_dist = dot(vec, n_i)
                p_proj = [p[k] - proj_dist * n_i[k] for k in range(3)]
                
                # Vector from center to projected point
                vec_proj = [p_proj[k] - center_i[k] for k in range(3)]
                
                # Local coordinates
                local_u = dot(vec_proj, u_hat)
                local_v = dot(vec_proj, v_hat)
                
                # Ellipse equation: (x/a)^2 + (y/b)^2 <= 1
                a = u_len
                b = u_len # Minor axis length not given in sources [G]
                if (local_u / a)**2 + (local_v / b)**2 <= 1.0:
                    footprints += 1
            
            # Decision
            if footprints >= 7:
                to_remove.add(j)
    
    return [s for idx, s in enumerate(splats) if idx not in to_remove]
```

## Subtopics

### [Splat Decimation and Fusion](13387-splat-decimation-and-fusion.md)
Extends overlap detection by merging overlapping splats into larger ellipses rather than just removing them, balancing computational cost with visual fidelity.

## Operating characteristics
- **Time Complexity:** $O(N^2)$ for naive pairwise comparison, where $N$ is the number of splats [G].
- **Memory Complexity:** $O(N)$ to store splat data and the removal mask [G].
- **Strengths:** Effectively reduces rendering load on mobile devices by eliminating redundant geometry [S1]. Preserves sharp details by ignoring small overlaps [S1].
- **Limitations:** May introduce holes if the threshold for removal is too aggressive or if the "two footprint" minimum is not met for significant overlaps [S1]. Requires careful tuning of the 0.8 distance factor and footprint thresholds [S1].

## Background
The method is part of a pipeline for textured splat-based point clouds intended for rendering in handheld devices [S1]. It addresses the high number of overlapping splats that cause performance issues on mobile hardware [S1]. The approach is partially based on merging operators from progressive splatting [Wu et al. 2005], but focuses on detection and removal to minimize new holes [S1].

## Sources
[S1] Textured splat-based point clouds for rendering in handheld devices, https://doi.org/10.1145/2775292.2782779, fetched 2026-11-03
