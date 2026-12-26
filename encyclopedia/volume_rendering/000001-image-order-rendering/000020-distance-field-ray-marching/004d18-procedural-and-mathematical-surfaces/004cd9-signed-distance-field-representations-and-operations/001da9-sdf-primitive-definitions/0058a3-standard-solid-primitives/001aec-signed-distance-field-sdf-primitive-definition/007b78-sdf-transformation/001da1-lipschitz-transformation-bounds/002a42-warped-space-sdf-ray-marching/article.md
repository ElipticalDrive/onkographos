# Warped-Space SDF Ray Marching
Also called: Road-space SDF, Sheared SDF

## Overview
Warped-Space SDF Ray Marching is a rendering technique that defines scene geometry in a sheared coordinate space ("road space") to simplify building placement and distance field computation [S1, unofficial]. It differs from standard Euclidean ray marching by applying a safety factor to the computed distances to compensate for the non-Euclidean metric introduced by the spatial transformation, preventing the ray from tunneling through walls [S1, unofficial].

## How it works
**Inputs:**
- Ray query point $p$ in world space [S1, unofficial].
- Scene definition: a set of buildings, each defined by a center $c$, half-extents $h$, and a material ID in road space [S1, unofficial].
- Road geometry function $roadX(z)$ [S1, unofficial].
- Safety factor $\alpha = 0.8$ [S1, unofficial].
- Longitudinal cell size $BLOCK\_DEPTH$ [S1, unofficial].
- Grid dimensions: $NROWS$ lateral rows and 2 sides [S1, unofficial].
- Ground plane height $y_{ground}$ [S1, unofficial].

**Outputs:**
- Distance to the nearest surface and the corresponding material ID [S1, unofficial].

**Data Structures:**
- Buildings are stored in a spatial grid indexed by longitudinal cell $z$, lateral row, and side [S1, unofficial].
- The exact storage layout or spatial indexing scheme is not given in the sources.

**Steps:**
1. **Transform to Road Space:** For a given world point $p$, compute its road space coordinate $q$ by subtracting $roadX(p_z)$ from $p_x$: $q = (p_x - roadX(p_z), p_y, p_z)$ [S1, unofficial].
2. **Cell Identification:** Determine the longitudinal cell index: $baseC_z = \lfloor q_z / BLOCK\_DEPTH \rfloor$ [S1, unofficial].
3. **Neighbor Iteration:** Iterate over 2 sides, $NROWS$ rows, and 3 $z$-neighbors ($dz \in \{-1, 0, 1\}$) [S1, unofficial].
4. **Distance Computation:** For each present building, compute the signed distance to the axis-aligned box: $d_{box} = sdBox(q - b.center, b.halfExt)$ [S1, unofficial].
5. **Take Minimum:** Track the minimum distance found across all buildings as $best$ [S1, unofficial].
6. **Apply Safety Factor:** Multiply $best$ by $0.8$ [S1, unofficial].
7. **Ground Comparison:** Compare $best$ with the ground plane distance; return the smaller distance and corresponding material ID [S1, unofficial].

**Formulas:**
- Coordinate transformation: $q = (p_x - roadX(p_z), p_y, p_z)$ [S1, unofficial].
- Warped distance: $d_{warped} = d_{box}(q - b.center, b.halfExt) \times 0.8$ [S1, unofficial].

**Parameters:**
- $\alpha = 0.8$: Safety factor. Chosen because $|roadX'| \le \sim 0.52$, so the compression factor peaks at $\sim 1.13$. Since $0.8 < 1/1.13$, this ensures a valid Lipschitz lower bound, preventing tunneling [S1, unofficial].
- $BLOCK\_DEPTH$: Longitudinal cell size. Not given in the sources.
- $NROWS$: Number of lateral rows in the grid. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Tunneling:** Because the warped space is not Euclidean, the box distance is compressed by $|\nabla q_x| = \sqrt{1 + roadX'(z)^2}$ [S1, unofficial]. Without the $0.8$ factor, the marcher could step too far and pass through walls [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
from math import floor, inf

def sd_box(v, half_ext):
    """Standard AABB signed distance function."""
    dx = abs(v[0]) - half_ext[0]
    dy = abs(v[1]) - half_ext[1]
    dz = abs(v[2]) - half_ext[2]
    return max(dx, max(dy, dz))

def query_warped_sdf(p, roadX_func, buildings_grid, BLOCK_DEPTH, NROWS, y_ground, alpha=0.8):
    """
    Single distance query in warped space.
    p: tuple/list of 3 floats (x, y, z) in world space.
    roadX_func: callable returning lateral offset for a given z.
    buildings_grid: dict mapping (side, row, cell_z) -> list of building dicts.
    BLOCK_DEPTH: float, longitudinal cell size.
    NROWS: int, number of lateral rows.
    y_ground: float, ground plane height.
    alpha: float, safety factor (default 0.8).
    Returns: (distance, material_id)
    """
    # 1. Transform world point to road space
    p_z = p[2]
    road_offset = roadX_func(p_z)
    q = (p[0] - road_offset, p[1], p_z)

    # 2. Determine longitudinal cell index
    base_cz = int(floor(q[2] / BLOCK_DEPTH))

    best_dist = inf
    best_mat_id = -1

    # 3. Iterate over 2 sides, NROWS rows, and 3 z-neighbors
    for side in [-1, 1]:
        for row in range(NROWS):
            for dz in [-1, 0, 1]:
                cell_z = base_cz + dz
                cell_buildings = buildings_grid.get((side, row, cell_z), [])

                for b in cell_buildings:
                    # 4. Compute box distance in road space
                    v = (q[0] - b.center[0], q[1] - b.center[1], q[2] - b.center[2])
                    d_box = sd_box(v, b.halfExt)

                    # 5. Take minimum distance
                    if d_box < best_dist:
                        best_dist = d_box
                        best_mat_id = b.material_id

    # 6. Apply safety factor
    best_dist *= alpha

    # 7. Compare with ground plane distance
    d_ground = abs(q[1] - y_ground)  # SDF for horizontal plane [G]

    if d_ground < best_dist:
        return d_ground, 0
    return best_dist, best_mat_id
```

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Simplifies building placement and SDF computation by aligning geometry with the coordinate axes in road space [S1, unofficial].

## Background
The technique is described in the context of a WebGL raymarcher implementation, specifically for rendering urban environments efficiently [S1, unofficial]. It leverages the concept of Lipschitz transformation bounds to ensure valid distance queries in non-Euclidean spaces [S1, unofficial].

## Sources
[S1] PIGJET/neon-raymarcher, https://github.com/PIGJET/neon-raymarcher, fetched 2026-10-27 (unofficial)
