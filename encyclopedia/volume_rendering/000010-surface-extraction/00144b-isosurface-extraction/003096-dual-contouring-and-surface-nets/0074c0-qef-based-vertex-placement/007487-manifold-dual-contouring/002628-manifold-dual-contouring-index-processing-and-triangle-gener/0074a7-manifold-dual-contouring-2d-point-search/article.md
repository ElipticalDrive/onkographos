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

**Line-Binary Search:** Standard binary search cannot be used directly because it finds any crossing, but the algorithm requires the closest point from the ray's origin [S1]. The method combines uniform sampling and binary search: first, sample points along the ray at uniform intervals (4 samples) to locate an initial interval where the endpoints have distinct inside/outside labels [S1]. Once found, iteratively halve the search space within that interval, ensuring endpoints retain distinct labels, for 11 iterations [S1].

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

def line_binary_search(origin, direction, occupancy, num_samples=4, num_iters=11):
    # Uniform sampling to find bracketing interval
    step = 1.0
    prev_t = 0.0
    prev_label = occupancy(origin)
    for i in range(1, num_samples + 1):
        curr_t = i * step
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

def intersect_lines_2d(p1, q1, p2, q2):
    # Intersect lines p1q1 and p2q2 in 2D (coplanar assumption)
    d1 = sub(q1, p1)
    d2 = sub(q2, p2)
    cp = cross(d1, d2)
    # Choose projection plane based on dominant normal component
    if abs(cp[0]) >= abs(cp[1]) and abs(cp[0]) >= abs(cp[2]):
        p1_2d, q1_2d = (p1[1], p1[2]), (q1[1], q1[2])
        p2_2d, q2_2d = (p2[1], p2[2]), (q2[1], q2[2])
        axis = 0
    elif abs(cp[1]) >= abs(cp[0]) and abs(cp[1]) >= abs(cp[2]):
        p1_2d, q1_2d = (p1[0], p1[2]), (q1[0], q1[2])
        p2_2d, q2_2d = (p2[0], p2[2]), (q2[0], q2[2])
        axis = 1
    else:
        p1_2d, q1_2d = (p1[0], p1[1]), (q1[0], q1[1])
        p2_2d, q2_2d = (p2[0], p2[1]), (q2[0], q2[1])
        axis = 2

    x1, y1 = p1_2d
    x2, y2 = q1_2d
    x3, y3 = p2_2d
    x4, y4 = q2_2d
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-8:
        return None # Parallel or coincident
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    ix = x1 + t * (x2 - x1)
    iy = y1 + t * (y2 - y1)
    if axis == 0:
        return (0.0, ix, iy)
    elif axis == 1:
        return (ix, 0.0, iy)
    else:
        return (ix, iy, 0.0)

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
    u = intersect_lines_2d(p1, q1, p2, q2)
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
