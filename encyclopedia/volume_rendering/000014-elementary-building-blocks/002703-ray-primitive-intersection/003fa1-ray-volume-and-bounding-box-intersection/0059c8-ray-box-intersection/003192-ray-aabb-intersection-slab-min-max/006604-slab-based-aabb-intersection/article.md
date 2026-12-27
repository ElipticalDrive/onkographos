# Slab-based AABB Intersection

Also called: Slab method, Min-Max method, Ray-Box Intersection via Slabs

## Overview
[G] The slab-based AABB intersection method determines whether a ray intersects an Axis-Aligned Bounding Box (AABB) by computing the entry and exit distances along the ray. [G] It solves the problem of efficiently culling primitives or volumes that do not lie within the ray's path by treating the AABB as the intersection of three orthogonal slabs (pairs of parallel planes). It is distinguished from its siblings, such as [Ray-Cube Intersection](2466-ray-cube-intersection.md) and [Ray-AABB Intersection and Grid Traversal Setup](14352-ray-aabb-intersection-and-grid-traversal-setup.md), by its general applicability to any axis-aligned box and its reliance on the min-max interval logic rather than grid traversal steps or specific cube symmetries [G].

## Shared principles
[G] The method relies on the geometric definition of an AABB as the intersection of three slabs, where each slab is defined by two parallel planes perpendicular to one of the coordinate axes. For a ray defined by origin $\mathbf{o} = (o_x, o_y, o_z)$ and direction $\mathbf{d} = (d_x, d_y, d_z)$, and an AABB defined by bounds $\mathbf{b}_{min} = (x_{min}, y_{min}, z_{min})$ and $\mathbf{b}_{max} = (x_{max}, y_{max}, z_{max})$, the intersection is computed as follows:

1. **Reciprocal Direction:** To avoid expensive division operations, the inverse direction components are precomputed:
   $$ r_i = \frac{1}{d_i}, \quad i \in \{x, y, z\} $$
   [G] If $d_i = 0$, the ray is parallel to the slabs perpendicular to axis $i$. In this case, $r_i$ is set to $\pm \infty$ (or a sufficiently large value) to ensure the subsequent min/max operations correctly ignore the unconstrained axis, provided the ray origin is within the slab bounds [G].

2. **Slab Intersections:** For each axis $i$, the intersection parameters with the minimum and maximum planes are calculated:
   $$ t_{i,1} = (b_{min,i} - o_i) \cdot r_i $$
   $$ t_{i,2} = (b_{max,i} - o_i) \cdot r_i $$
   [G] These values represent the distances along the ray where it crosses the two planes defining the slab for axis $i$.

3. **Ordering:** For each axis, the interval is standardized such that $t_{i,1} \le t_{i,2}$. [G] If $t_{i,1} > t_{i,2}$, the values are swapped. This handles rays traveling in negative directions where the "min" plane intersection occurs at a larger $t$ value than the "max" plane intersection [G].

4. **Global Interval:** [G] The ray intersects the AABB if the intersection intervals of all three slabs overlap. The global entry distance $t_{in}$ (or $t_{min}$) is the maximum of the per-axis entry distances:
   $$ t_{in} = \max_{i \in \{x,y,z\}} (t_{i,1}) $$
   The global exit distance $t_{out}$ (or $t_{max}$) is the minimum of the per-axis exit distances:
   $$ t_{out} = \min_{i \in \{x,y,z\}} (t_{i,2}) $$

5. **Intersection Test:** [G] The ray intersects the AABB if $t_{in} \le t_{out}$. [G] If $t_{in} > t_{out}$, the ray misses the box. Additional checks may be required depending on the application, such as ensuring $t_{out} \ge 0$ for forward-facing rays or clamping $t_{in}$ to $0$ if the ray origin is inside the box [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_aabb_intersect(o, d, bmin, bmax, epsilon=1e-6):
    inv_d = [1.0 / (d[i] + epsilon) for i in range(3)]
    t_min = -float('inf')
    t_max = float('inf')
    for i in range(3):
        t1 = (bmin[i] - o[i]) * inv_d[i]
        t2 = (bmax[i] - o[i]) * inv_d[i]
        if t1 > t2:
            t1, t2 = t2, t1
        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
        if t_min > t_max:
            return False, -float('inf'), float('inf')
    if t_min > t_max:
        return False, -float('inf'), float('inf')
    return True, t_min, t_max
```

## Subtopics

### [Ray-Cube Intersection](2466-ray-cube-intersection.md)
Calculates entry/exit points and identifies specific faces for cube map sampling. Unlike general AABB intersection which only returns a boolean and interval, this method identifies the specific exit face for texture coordinate generation or precise boundary clamping [G]. Choose it when sampling texture coordinates on a cube's surface or setting up in-brick traversal.

### [Ray-AABB Intersection](11086-ray-aabb-intersection.md)
General applicability to any axis-aligned box using min-max interval logic. Distinguished by its reliance on the min-max interval logic rather than grid traversal steps or specific cube symmetries [G]. Choose it for efficient culling of arbitrary axis-aligned primitives or volumes.

### [Ray-AABB Intersection and Grid Traversal Setup](14352-ray-aabb-intersection-and-grid-traversal-setup.md)
Prepares parameters for voxel grid traversal (DDA) after intersection. Differs from simple intersection tests by outputting the specific parameters required to step through the grid cells efficiently, rather than just a boolean hit/miss result [G]. Choose it when initializing a DDA traversal for a voxel grid.

## Background
[G] The method is foundational for more complex traversal algorithms, such as those used in BVH traversal or voxel grid traversal, where determining the initial entry and exit points is a prerequisite.

## Sources
