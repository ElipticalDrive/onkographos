# Ray-AABB Intersection

Also called: AABB Ray Intersection, Min-Max Method, Slab Method, Slab Method for Ray-AABB Intersection

## Overview
The Ray-AABB Intersection method determines whether a ray intersects an Axis-Aligned Bounding Box (AABB) and computes the entry and exit distances along the ray [S9, unofficial]. It solves the problem of efficiently culling primitives or volume cells that do not lie in the ray's path [S7]. It is distinguished from [Ray-Cube Intersection](2466-ray-cube-intersection.md) by its generalization to non-uniform dimensions and from [Ray-AABB Intersection and Grid Traversal Setup](14352-ray-aabb-intersection-and-grid-traversal-setup.md) by its focus on simple intersection testing rather than voxel traversal setup [G].

## How it works
**Inputs:**
* Ray origin $\mathbf{o} = (o_x, o_y, o_z)$ [S4, unofficial].
* Ray direction $\mathbf{d} = (d_x, d_y, d_z)$ [S4, unofficial].
* AABB minimum bounds $\mathbf{b}_{min} = (x_{min}, y_{min}, z_{min})$ [S10, unofficial].
* AABB maximum bounds $\mathbf{b}_{max} = (x_{max}, y_{max}, z_{max})$ [S10, unofficial].

**Outputs:**
* Entry distance $t_{in}$ (or $t_{min}$) [S14].
* Exit distance $t_{out}$ (or $t_{max}$) [S14].
* Boolean hit status [S14].

**Data Structures:**
* The AABB is typically stored as two 3D vectors or a 6-element array `[xmin, ymin, zmin, xmax, ymax, zmax]` [S2, S13, unofficial].
* In batched implementations (e.g., neural rendering), inputs are tensors: `rays_o` of shape `[N, 3]`, `rays_d` of shape `[N, 3]`, and `aabbs` of shape `[M, 6]` [S2, S13, unofficial].

**Steps:**

1.  **Slab Intersections:** For each axis $i \in \{x, y, z\}$, calculate the intersection parameters with the minimum and maximum planes [S1, S8, S9, unofficial].
    $$ t_{i,1} = \frac{b_{min,i} - o_i}{d_i}, \quad t_{i,2} = \frac{b_{max,i} - o_i}{d_i} $$
    These values represent the distances along the ray where it crosses the two planes defining the slab for axis $i$ [S1, S8, unofficial].

2.  **Ordering:** For each axis, standardize the interval such that $t_{i,1} \le t_{i,2}$ [G]. If $t_{i,1} > t_{i,2}$, swap the values. This handles rays traveling in negative directions where the "min" plane intersection occurs at a larger $t$ value than the "max" plane intersection [G].

3.  **Global Interval:** The ray intersects the AABB if the intersection intervals of all three slabs overlap [S1, unofficial].
    *   The global entry distance $t_{in}$ is the maximum of the per-axis entry distances:
        $$ t_{in} = \max_{i \in \{x,y,z\}} (t_{i,1}) $$
    *   The global exit distance $t_{out}$ is the minimum of the per-axis exit distances:
        $$ t_{out} = \min_{i \in \{x,y,z\}} (t_{i,2}) $$

4.  **Intersection Test:** The ray intersects the AABB if $t_{in} < t_{out}$ [S1, unofficial]. If $t_{in} \ge t_{out}$, the ray misses the box [S1, S8, unofficial]. Additionally, if $t_{out} < 0$, the entire box is behind the ray origin, which is a miss for forward-facing rays [S8, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_aabb_intersect(origin, direction, b_min, b_max):
    t_in = -float('inf')
    t_out = float('inf')
    for i in range(3):
        if direction[i] == 0.0:
            if origin[i] < b_min[i] or origin[i] > b_max[i]:
                return False, -float('inf'), float('inf')
            continue
        t1 = (b_min[i] - origin[i]) / direction[i]
        t2 = (b_max[i] - origin[i]) / direction[i]
        if t1 > t2:
            t1, t2 = t2, t1
        t_in = max(t_in, t1)
        t_out = min(t_out, t2)
        if t_in > t_out:
            return False, -float('inf'), float('inf')
    if t_in > t_out:
        return False, -float('inf'), float('inf')
    return True, t_in, t_out
```

**Parameters:**
* `epsilon`: A small value (e.g., $10^{-6}$) sometimes added to the direction to prevent division by zero in batched tensor implementations, though explicit infinity handling is more robust [S4, S10, unofficial].
* `min_dist`: A minimum allowed value for $t_{in}$ (default 0.0), ensuring rays start at least this distance from the origin to handle cases where the ray origin is inside the box [S10, unofficial].
* `min_t_range`: A minimum step size for valid intersection (default $10^{-3}$) to prevent degenerate intersections [S10, unofficial].

**Edge Cases and Pitfalls:**
* **Zero Direction Component:** If $d_i = 0$, the ray is parallel to the slabs perpendicular to axis $i$ [S9, unofficial]. The inverse direction becomes infinity. The min/max operations handle this correctly for axis-aligned boxes, but care must be taken with ray origins exactly on the box boundary [S9, unofficial]. The algorithm must explicitly check if the origin lies within the slab bounds; otherwise, it returns a miss [S9, unofficial].
* **Ray Inside Box:** If the ray origin is inside the box, $t_{in}$ may be negative [S10, unofficial]. This is handled by clamping $t_{in}$ to `min_dist` (typically 0) [S10, unofficial].
* **Box Behind Ray:** If $t_{out} < 0$, the entire box is behind the ray origin [S8, unofficial]. This is a valid "no intersection" case for forward-facing rays [S8, unofficial].
* **Precision:** Floating-point precision issues can cause $t_{in}$ to be slightly greater than $t_{out}$ for grazing rays [G]. A small epsilon tolerance is sometimes used in the comparison $t_{in} \le t_{out} + \epsilon$ [G].

## Subtopics

### [Ray-AABB Intersection (PyTorch)](14346-ray-aabb-intersection-pytorch.md)
A pure PyTorch implementation of ray-axis-aligned bounding box (AABB) intersection that computes near and far clipping distances for rays against a scene box. It is functionally identical to the CUDA-accelerated version but executes slower. It serves as a training-compatible intersection primitive in neural rendering pipelines where GPU kernel compilation is unavailable or dynamic shapes require eager execution.

## Operating characteristics
* **Time Complexity:** $O(1)$ per ray-AABB pair [G].
* **Memory Complexity:** $O(1)$ auxiliary space [G].
* **Performance:** The method is highly efficient and branch-minimized, making it suitable for GPU acceleration. Batched implementations process rays and AABBs in parallel using GPU kernels [S2, S13, unofficial].
* **Strengths:** Simple to implement, numerically stable, and extremely fast [G].
* **Limitations:** Only applicable to axis-aligned boxes [G].
* **When to use:** When testing rays against axis-aligned bounding volumes, such as in BVH traversal, voxel grid traversal, or frustum culling [G].
* **When not to use:** For oriented bounding boxes (OBBs) or other primitive types [G].

## Background
The slab method is a standard algorithm for ray-AABB intersection, widely used in computer graphics for ray tracing and volume rendering [S1, unofficial]. It relies on the geometric definition of an AABB as the intersection of three slabs, where each slab is defined by two parallel planes perpendicular to one of the coordinate axes [G]. The method minimizes branch-heavy computations [S7]. It is implemented in various libraries and engines, including CUDA kernels for neural rendering [S2, S13, unofficial] and Taichi-based solvers [S3, unofficial].

## Sources
[S1] RAYTHEIA: A high-performance ray-tracing algorithm for three-dimensional direction-dependent equations in astronomical simulations, https://arxiv.org/pdf/2605.09882, fetched 2026-10-24 (unofficial)
[S2] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
[S3] ashawkey/stable-dreamfusion, https://github.com/ashawkey/stable-dreamfusion, fetched 2026-10-26 (unofficial)
[S4] autonomousvision/sdfstudio, https://github.com/autonomousvision/sdfstudio, fetched 2026-10-26 (unofficial)
[S5] swr06/VolumetricDisplay, https://github.com/swr06/VolumetricDisplay, fetched 2026-10-26 (unofficial)
[S6] rordenlab/MRIcroWeb, https://github.com/rordenlab/MRIcroWeb, fetched 2026-10-26 (unofficial)
[S7] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S8] GameDevTecnico/cubos, https://github.com/GameDevTecnico/cubos, fetched 2026-10-27 (unofficial)
[S9] jarusified/WebGL-Volume-rendering, https://github.com/jarusified/WebGL-Volume-rendering, fetched 2026-10-27 (unofficial)
[S10] gsgen3d/gsgen, https://github.com/gsgen3d/gsgen, fetched 2026-10-27 (unofficial)
[S11] nath54/NaxelEditor, https://github.com/nath54/NaxelEditor, fetched 2026-10-27 (unofficial)
[S12] facebookresearch/NSVF, https://github.com/facebookresearch/NSVF, fetched 2026-10-27 (unofficial)
[S13] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S14] Decoupling Data Layouts from Bounding Volume Hierarchies, https://arxiv.org/pdf/2511.15028, fetched 2026-10-29
