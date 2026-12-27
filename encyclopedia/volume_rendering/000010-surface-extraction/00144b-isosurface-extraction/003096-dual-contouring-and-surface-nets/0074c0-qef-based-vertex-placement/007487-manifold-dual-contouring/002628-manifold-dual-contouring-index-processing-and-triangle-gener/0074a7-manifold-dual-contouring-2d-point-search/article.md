# Manifold Dual Contouring - 2D Point Search

Also called: 2D Point Search

## Overview
The 2D Point Search is a procedure within Manifold Dual Contouring that computes auxiliary points on grid faces to approximate local surface normals more accurately than the implicit function's gradient [S1]. It solves the problem where the gradient only fits the infinitesimal region and may not represent the surface geometry within the grid cell, potentially leading to incorrect 3D point identification [S1]. By capturing actual local geometry on the face, it provides suitable local flat planes for the Quadric Error Function [S1]. It differs from its siblings, Edge Contouring and Face Contouring, by specifically targeting the refinement of normals on grid faces using a line-binary search strategy [S1].

## How it works
**Inputs:** Two 1D points $p_1$ and $p_2$ located on the same grid face $f$ [S1]. The occupancy function $O(\mathbf{x})$ returning inside/outside labels [S1]. The unit normal $\mathbf{n}$ of grid face $f$ [G].
**Outputs:** A single 2D point $p_{2D}$ on the grid face $f$ [S1].
**Parameters:** Line search samples: 4 uniform samples to locate the initial interval [S1]. Binary search iterations: 11 iterations within the located interval [S1]. Total occupancy evaluations per 2D point: 45, calculated as $(4 + 11) \times 3$ evaluations for rays $r$, $r_1$, and $r_2$ [S1].

**Algorithm Steps:**
1. Define line $l$ as the segment connecting $p_1$ and $p_2$, and $m$ as their midpoint [S1].
2. Define ray $r$ originating from $m$ with direction orthogonal to $l$, chosen towards the side where a grid vertex has a different inside/outside label compared to $m$'s label [S1].
3. Detect the closest surface-crossing point $q$ along $r$ using a line-binary search. If $q$ coincides with $m$, set $p_{2D} = m$ and terminate [S1].
4. Starting at $q$, shoot two rays $r_1$ and $r_2$ in opposite directions parallel to line $l$. Ray $r_1$ is directed towards $p_1$ from $m$, and ray $r_2$ is directed towards $p_2$ from $m$ [S1].
5. Find the closest intersection point of each ray with the surface $S$, denoting these as $q_1$ and $q_2$, respectively, using line-binary search [S1].
6. Determine $p_{2D}$ as the intersection of lines $l_1 = p_1q_1$ and $l_2 = p_2q_2$. If $l_1$ and $l_2$ are identical, $p_{2D}$ is the middle point $m$; otherwise, it is the unique intersection point $u$ [S1].

**Line-Binary Search:** Standard binary search cannot be used directly because it finds any crossing, but the algorithm requires the closest point from the ray's origin [S1]. The method combines uniform sampling and binary search: first, sample points along the ray at uniform intervals to locate an initial interval where the endpoints have distinct inside/outside labels [S1]. Once found, iteratively halve the search space within that interval, ensuring endpoints retain distinct labels, for 11 iterations [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

def sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def add(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])

def scale(a, s):
    return (a[0]*s, a[1]*s, a[2]*s)

def norm(a):
    return math.sqrt(dot(a, a))

def normalize(a):
    n = norm(a)
    if n < 1e-8:
        return (0.0, 0.0, 0.0)
    return (a[0]/n, a[1]/n, a[2]/n)

def line_binary_search(origin, direction, occupancy, num_samples=4, num_iters=11, step_size=1.0):
    # Uniform sampling to find bracketing interval
    prev_t = 0.0
    prev_label = occupancy(origin)
    for i in range(1, num_samples + 1):
        curr_t = i * step_size
        curr_point = add(origin, scale(direction, curr_t))
        curr_label = occupancy(curr_point)
        if prev_label != curr_label:
            t_low, t_high = prev_t, curr_t
            break
        prev_t = curr_t
        prev_label = curr_label
    else:
        return origin

    # Binary search within interval
    for _ in range(num_iters):
        mid_t = (t_low + t_high) / 2.0
        mid_point = add(origin, scale(direction, mid_t))
        mid_label = occupancy(mid_point)
        if prev_label != mid_label:
            t_high = mid_t
        else:
            t_low = mid_t
            prev_label = mid_label
    return add(origin, scale(direction, (t_low + t_high) / 2.0))

def intersect_lines(p1, q1, p2, q2):
    # Intersect lines p1q1 and p2q2 in 3D (coplanar assumption)
    d1 = normalize(sub(q1, p1))
    d2 = normalize(sub(q2, p2))
    n = cross(d1, d2)
    # Project to 2D plane based on dominant normal component
    if abs(n[0]) >= abs(n[1]) and abs(n[0]) >= abs(n[2]):
        p1_2d, d1_2d = (p1[1], p1[2]), (d1[1], d1[2])
        p2_2d, d2_2d = (p2[1], p2[2]), (d2[1], d2[2])
    elif abs(n[1]) >= abs(n[0]) and abs(n[1]) >= abs(n[2]):
        p1_2d, d1_2d = (p1[0], p1[2]), (d1[0], d1[2])
        p2_2d, d2_2d = (p2[0], p2[2]), (d2[0], d2[2])
    else:
        p1_2d, d1_2d = (p1[0], p1[1]), (d1[0], d1[1])
        p2_2d, d2_2d = (p2[0], p2[1]), (d2[0], d2[1])

    denom = d1_2d[0]*d2_2d[1] - d1_2d[1]*d2_2d[0]
    if abs(denom) < 1e-8:
        return None # Parallel or coincident
    t = ((p2_2d[0]-p1_2d[0])*d2_2d[1] - (p2_2d[1]-p1_2d[1])*d2_2d[0]) / denom
    return add(p1, scale(d1, t))

def compute_2d_point(p1, p2, occupancy, face_normal):
    m = scale(add(p1, p2), 0.5)
    l_dir = normalize(sub(p2, p1))
    # Orthogonal direction in the face plane
    orth_dir = normalize(cross(face_normal, l_dir))
    # Choose direction towards side with different label than m
    m_label = occupancy(m)
    dir_r = orth_dir if occupancy(add(m, orth_dir)) != m_label else scale(orth_dir, -1.0)

    # 3. Find closest crossing q along ray r
    q = line_binary_search(m, dir_r, occupancy)
    if norm(sub(q, m)) < 1e-6:
        return m

    # 4. Define rays r1 and r2 parallel to l
    dir_r1 = normalize(sub(p1, m))
    dir_r2 = normalize(sub(p2, m))

    # 5. Find intersections q1 and q2
    q1 = line_binary_search(q, dir_r1, occupancy)
    q2 = line_binary_search(q, dir_r2, occupancy)

    # 6. Determine p2D as intersection of lines l1 (p1-q1) and l2 (p2-q2)
    u = intersect_lines(p1, q1, p2, q2)
    if u is None:
        return m
    return u
```

**Pitfalls:**
*   Standard binary search fails because it finds any crossing, not the closest one from the origin [S1]. The line-binary search combination is required [S1].

## Operating characteristics
*   **Time Complexity:** The algorithm performs a fixed number of occupancy function evaluations [S1]. For each 2D point, it performs 45 evaluations (4 line search samples + 11 binary search iterations) $\times$ 3 rays [S1].
*   **Measured Performance:** At a resolution of $128^3$, processing approximately 33,000 surface-intersecting faces in parallel on a 12GB VRAM GPU takes 1.3 seconds total [S1]. A single occupancy evaluation takes approximately 0.03 seconds [S1].
*   **Scalability:** The method is highly parallelizable on GPU, as all surface-crossing faces can be processed simultaneously [S1].
*   **Strengths:** Captures actual local geometry within grid faces, providing better normal approximations than gradients [S1].
*   **Limitations:** Requires multiple occupancy evaluations per point (45), which can be costly if the occupancy function is expensive [S1].

## Background
The 2D Point Search is part of the Occupancy-Based Dual Contouring method introduced in "Occupancy-Based Dual Contouring" [S1]. It addresses limitations in using implicit function gradients for normal estimation in dual contouring schemes [S1].

## Sources
[S1] Occupancy-Based Dual Contouring, https://arxiv.org/abs/2409.13418v1, fetched 2026-10-26
