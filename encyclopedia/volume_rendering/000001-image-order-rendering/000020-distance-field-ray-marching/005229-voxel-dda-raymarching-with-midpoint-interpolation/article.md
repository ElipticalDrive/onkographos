# Voxel DDA Raymarching with Midpoint Interpolation

Also called: DDA ray marching, sphere tracing (referenced as alternative), triangular prism method

## Overview
Voxel DDA Raymarching with Midpoint Interpolation is a ray-terrain intersection technique for smooth heightfields represented by voxel corner volumes [S1, unofficial]. It computes surface heights at voxel midpoints from adjacent corner values and linearly interpolates the ray's intersection point along the traversal edge [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- Voxel grid of corner heights $H_{corner}$ [S1, unofficial].
- Voxel size $V_{size}$ [G].
- Entry UV coordinates on the voxel face where the ray enters [S1, unofficial].

**Outputs:**
- Intersection UV coordinate $u_{intersect}$ [S1, unofficial].
- Intersection height $y_{intersect}$ [S1, unofficial].
- Boolean flag indicating hit or miss [G].

**Data Structures:**
- `midpoints`: A vector or struct containing height values at the midpoints of voxel edges [S1, unofficial]. Specifically, `midpoints.y` represents the height at the midpoint of the edge being traversed [S1, unofficial].
- `entry_uv`: The UV coordinate where the ray enters the current voxel face [S1, unofficial].
- `parallel_uv`: The UV coordinate parallel to the ray's primary traversal direction along the voxel face [S1, unofficial].
- `perpendicular_uv`: The UV coordinate perpendicular to the ray's primary traversal direction, used for logic switching in the upper half of the voxel [S1, unofficial].

**Algorithm Steps:**

1. **Compute Midpoint Height:**
   For the edge being traversed, calculate the height at the midpoint using the two adjacent corner volumes:
   $$ h_{mid} = (h_{corner1} + h_{corner2}) \times 0.5 $$
   [S1, unofficial]

2. **Determine Traversal Logic Branch:**
   Check the Z-component of the entry UV coordinate ($entry\_uv.z$) to determine the traversal logic branch [S1, unofficial].
   - If $entry\_uv.z < 0.5$: Use "normal" logic (lower half) [S1, unofficial].
   - If $entry\_uv.z \ge 0.5$: Use "perpendicular" logic (upper half) [S1, unofficial].

3. **Calculate Intersection Percentage:**
   Determine how far along the voxel edge the ray intersects the surface by comparing the ray's Y-coordinate ($ray\_y$) against the side value ($h_{side}$) and the midpoint value ($h_{mid}$):
   $$ p = \frac{ray\_y - h_{side}}{h_{mid} - h_{side}} $$
   [S1, unofficial]
   Here, $h_{side}$ is the height of the corner at the start of the edge segment being considered [S1, unofficial].

4. **Compute Final Intersection UV:**
   Interpolate between the base UV and the target UV using the calculated percentage $p$:
   $$ u_{intersect} = base\_uv + p \times (uv_{target} - base\_uv) $$
   [S1, unofficial]
   For the lower half ($entry\_uv.z < 0.5$), $base\_uv = entry\_uv$ and $uv_{target} = parallel\_uv$. For the upper half ($entry\_uv.z \ge 0.5$), $base\_uv = parallel\_uv$ and $uv_{target} = perpendicular\_uv$ [S1, unofficial].

5. **Ray Height Comparison:**
   Compare the ray's Y-coordinate at the current step against the intersection height [S1, unofficial].
   - If $ray\_y > h_{intersect}$: The ray is above the surface and marching continues [S1, unofficial].
   - If $ray\_y \le h_{intersect}$: The ray has hit or passed below the surface, and the algorithm returns the color at $u_{intersect}$ and breaks [S1, unofficial].

6. **Logic Switching (Upper Half):**
   If the traversal logic branch is "perpendicular" ($entry\_uv.z \ge 0.5$):
   - Switch from using `parallel_uv` to `perpendicular_uv` for the interpolation direction [S1, unofficial].
   - Adjust the starting point reference to `parallel_uv` to ensure consistent reading direction regardless of ray entry angle [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class UV:
    def __init__(self, x, y, z, parallel, perpendicular):
        self.x, self.y, self.z = x, y, z
        self.parallel_uv = parallel
        self.perpendicular_uv = perpendicular

def voxel_dda_midpoint_interpolation(ray_origin, ray_direction, voxel_grid, voxel_size, entry_uv):
    """
    Performs midpoint interpolation within a single voxel to find terrain intersection.
    """
    # [G] Standard DDA initialization to find first voxel intersection
    t = 0.0
    
    while True:
        # 1. Compute Midpoint Height from two adjacent corner volumes
        # [G] Corner indices are derived from entry_uv and traversal direction
        corner1_height = voxel_grid[0, 0, 0]
        corner2_height = voxel_grid[1, 0, 0]
        midpoint_height = (corner1_height + corner2_height) * 0.5
        
        # 2. Determine Traversal Logic Branch based on Z position
        is_upper_half = entry_uv.z >= 0.5
        
        # 3. Calculate Intersection Percentage
        side_height = corner1_height
        ray_y = ray_origin.y + ray_direction.y * t
        denom = midpoint_height - side_height
        percentage = 0.0 if abs(denom) < 1e-6 else (ray_y - side_height) / denom
        percentage = max(0.0, min(1.0, percentage))
        
        # 4. Compute Final Intersection UV
        if is_upper_half:
            # Switch to perpendicular UV logic and adjust starting point
            uv_target = entry_uv.perpendicular_uv
            base_uv = entry_uv.parallel_uv
        else:
            # Normal logic
            uv_target = entry_uv.parallel_uv
            base_uv = entry_uv
            
        intersect_uv = base_uv + percentage * (uv_target - base_uv)
        
        # 5. Ray Height Comparison
        intersect_height = side_height + percentage * (midpoint_height - side_height)
        if ray_y > intersect_height:
            # [G] Standard DDA advance to next voxel boundary
            # Sources do not specify the exact voxel stepping logic beyond the midpoint interpolation step.
            break
        else:
            return intersect_uv, intersect_height, True
```

**Parameters:**
- `entry_uv`: The UV coordinate where the ray enters the voxel face [S1, unofficial].
- `parallel_uv`: The UV coordinate parallel to the ray's traversal direction along the voxel face [S1, unofficial].
- `perpendicular_uv`: The UV coordinate perpendicular to the ray's traversal direction, used when switching logic for the upper voxel half [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Ray Entry Direction Ambiguity:** The algorithm must consistently read from the same starting point to the same ending point regardless of whether the ray enters from above, below, or the side [S1, unofficial]. Failure to fix the start/end reference causes incorrect interpolation [S1, unofficial].
- **Boundary Threshold at 0.5:** The `entry_uvz < 0.5` check splits the voxel traversal logic [S1, unofficial]. Crossing this threshold requires switching from parallel UV to perpendicular UV and adjusting the entry point reference, otherwise the intersection math breaks [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to Use:** Not given in the sources.
- **When Not to Use:** Not given in the sources.

## Background
The method is described in an unofficial video tutorial on smooth terrain rendering using voxel DDA raymarching [S1, unofficial]. It references sphere tracing as an alternative approach but focuses on a DDA-based traversal with midpoint interpolation for terrain heightfields [S1, unofficial].

## Sources
[S1] Smooth terrain with voxel DDA raymarching, https://www.youtube.com/watch?v=CxoC0E7inUg, fetched 2026-10-25 (unofficial)
