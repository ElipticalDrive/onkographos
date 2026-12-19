# Ray-Grid Boundary Intersection for First Voxel Index

Also called: Exact Ray-Grid Entry Point Calculation

## Overview
This method computes the initial voxel index for ray traversal by finding the exact point where a ray enters a uniform axis-aligned grid and converting that point to grid coordinates [S1, unofficial]. It differs from its siblings, such as [Integer-based Amanatides and Woo Voxel Traversal](4246-integer-based-amanatides-and-woo-voxel-traversal.md) and [3D Bresenham Voxel Tracing](3949-3d-bresenham-voxel-tracing.md), by explicitly solving for the entry intersection using parametric line equations rather than relying on incremental stepping or integer arithmetic approximations [G]. This approach is chosen when an exact geometric entry point is required before initiating a traversal algorithm, particularly for handling arbitrary ray orientations without special-casing vertical or horizontal components early in the pipeline [G].

## How it works
**Inputs:**
*   Ray origin vector $\mathbf{u} = (u.x, u.y)$ [S1, unofficial].
*   Ray direction vector $\mathbf{v} = (v.x, v.y)$ [S1, unofficial].
*   Grid boundary definitions as parametric lines $r_2(t_2) = \mathbf{u}_2 + t_2\mathbf{v}_2$ [S1, unofficial].
*   Cell size (physical length of one voxel along an axis), typically $1$ [S1, unofficial].

**Outputs:**
*   The voxel index $(i, j)$ corresponding to the first voxel intersected by the ray [S1, unofficial].

**Data Structures:**
*   Ray represented as $r(t) = \mathbf{u} + t\mathbf{v}$ [S1, unofficial].
*   Grid boundaries represented as parametric lines $r_2(t_2) = \mathbf{u}_2 + t_2\mathbf{v}_2$ [S1, unofficial].

**Steps:**
1.  Define the ray as $r(t) = \mathbf{u} + t\mathbf{v}$, where $\mathbf{u}$ is the origin and $\mathbf{v}$ is the direction [S1, unofficial].
2.  Define each grid boundary as a parametric line $r_2(t_2) = \mathbf{u}_2 + t_2\mathbf{v}_2$, where $\mathbf{u}_2$ is a point on the boundary and $\mathbf{v}_2$ is the direction vector of the boundary line [S1, unofficial].
3.  Equate the ray and boundary equations: $\mathbf{u} + t\mathbf{v} = \mathbf{u}_2 + t_2\mathbf{v}_2$ [S1, unofficial].
4.  Solve the resulting system of linear equations for the scalar parameters $t$ and $t_2$. For a 2D projection, the solution for $t$ is derived as:
    $$ t = \frac{u.x \cdot v2.y - u.y \cdot v2.x - u2.x \cdot v2.y + u2.y \cdot v2.x}{v.y \cdot v2.x - v.x \cdot v2.y} $$
    where $\mathbf{u}, \mathbf{v}$ are the ray origin/direction, and $\mathbf{u}_2, \mathbf{v}_2$ are the boundary origin/direction [S1, unofficial].
5.  Evaluate $t$ for all grid boundaries defining the entry surface of the grid [S1, unofficial].
6.  Select the smallest positive $t$ (denoted $t_{Min}$) among all calculated boundary intersections. Intersections with $t < 0$ are behind the ray origin and must be discarded [S1, unofficial].
7.  Calculate the entry point $\mathbf{p} = r(t_{Min})$ [S1, unofficial].
8.  Compute the voxel index by flooring the coordinates of $\mathbf{p}$ divided by the cell size [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_first_voxel_index(ray_origin, ray_direction, grid_boundaries, cell_size=1.0):
    """
    ray_origin: tuple (ux, uy)
    ray_direction: tuple (vx, vy)
    grid_boundaries: list of tuples (u2x, u2y, v2x, v2y)
                     representing parametric lines r2(t2) = u2 + t2*v2
    cell_size: float, physical length of one voxel
    """
    ux, uy = ray_origin
    vx, vy = ray_direction
    
    t_min = float('inf')
    entry_point = None
    
    for boundary in grid_boundaries:
        u2x, u2y, v2x, v2y = boundary
        
        # Denominator of the intersection formula
        denom = vy * v2x - vx * v2y
        
        # Avoid division by zero; if denom is 0, lines are parallel
        if abs(denom) < 1e-9:
            continue
            
        # Numerator of the intersection formula
        num = (ux * v2y - uy * v2x - u2x * v2y + u2y * v2x)
        
        t = num / denom
        
        # Discard intersections behind or at the ray origin
        if t <= 0:
            continue
            
        if t < t_min:
            t_min = t
            # Calculate entry point p = u + t*v
            entry_point = (ux + t * vx, uy + t * vy)
            
    if entry_point is None:
        return None # Ray does not intersect grid
        
    # Compute voxel index by flooring coordinates divided by cell size
    ix = math.floor(entry_point[0] / cell_size)
    iy = math.floor(entry_point[1] / cell_size)
    
    return (ix, iy)
```

**Parameters:**
*   `cell_size`: Physical length of one voxel along an axis. Typical value is $1$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Vertical/Parallel Rays:** If the ray direction component is zero (e.g., $v.x = 0$), the simplified slope-intercept form fails. The general parametric formula must be used to avoid division by zero or incorrect slopes [S1, unofficial].
*   **Negative t:** Intersections with $t < 0$ are behind the ray origin and must be strictly discarded [S1, unofficial].
*   **Precision:** Floating-point precision issues may arise when $t$ is very close to zero or when boundaries are nearly parallel to the ray [G].

## Operating characteristics
*   **Time Complexity:** $O(B)$ where $B$ is the number of grid boundaries checked [G]. For a 3D axis-aligned bounding box, this is a constant number of boundaries (typically 6 faces) [G].
*   **Memory Complexity:** $O(1)$ auxiliary space [G].
*   **Strengths:** Provides an exact geometric entry point without iterative approximation [G]. Handles arbitrary ray directions robustly via the parametric form [G].
*   **Limitations:** The source derivation is explicitly 2D [S1, unofficial]. Extending to 3D requires careful definition of boundaries as planes rather than lines, and the specific formula provided is for 2D intersection [S1, unofficial]. Using it directly in 3D without modification may yield incorrect results for non-aligned boundaries [G].
*   **When to use:** When an exact entry point is needed for initialization, or when implementing a custom traversal that starts from a precise geometric intersection rather than a coarse grid cell [G].

## Background
This method originates from a discussion on Game Development Stack Exchange regarding the determination of the first voxel a ray intersects [S1, unofficial]. It was proposed by user "datta" in January 2021 [S1, unofficial]. The approach is based on solving the parametric equations of the ray and the grid boundary lines to find the intersection parameter $t$ [S1, unofficial]. It serves as a foundational step for more complex voxel traversal algorithms by providing the starting coordinates [G].

## Sources
[S1] Determining first voxel ray intersects, https://gamedev.stackexchange.com/questions/188192, fetched 2026-10-25 (unofficial)
