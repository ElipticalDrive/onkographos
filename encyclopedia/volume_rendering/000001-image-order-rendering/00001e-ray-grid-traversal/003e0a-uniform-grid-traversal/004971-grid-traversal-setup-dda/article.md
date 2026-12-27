# Grid Traversal Setup (DDA)

Also called: DDA Ray Casting for Voxel Grids, Digital Differential Analyzer ray casting, Ray marching grid setup, Voxel Traversal Algorithm, Voxel traversal initialization

## Overview

Grid Traversal Setup (DDA) initializes the parameters required to traverse a uniform voxel grid along a ray by determining the next neighboring voxel the ray intersects, leveraging the orthogonality of the grid [S1, unofficial]. It computes the step directions, initial voxel indices, and distances to the next voxel boundaries for each axis [S3, unofficial]. Unlike [Robust Grid Traversal](9923-robust-grid-traversal.md) which focuses on numerical stability for edge cases, or [Computational Space Traversal](10339-computational-space-traversal.md) which maps traversal to integer arithmetic, this method operates in continuous ray parameter space ($t$) using floating-point arithmetic [G]. It serves as the foundational setup phase consumed by the iterative traversal loop [G].

## How it works

**Inputs:**
*   `ray.origin`: Ray origin $(O_x, O_y, O_z)$.
*   `ray.dir`: Ray direction $(D_x, D_y, D_z)$.
*   `tmin`: Near plane distance.
*   `tmax`: Far plane distance.
*   `aabb.min`: Axis-aligned bounding box minimum $(B_{min,x}, B_{min,y}, B_{min,z})$.
*   `aabb.max`: Axis-aligned bounding box maximum $(B_{max,x}, B_{max,y}, B_{max,z})$.
*   `resolution`: Grid dimensions $(R_x, R_y, R_z)$.
*   `eps`: Small epsilon for numerical stability. Typical value: $10^{-6}$ [G].

**Outputs:**
*   `current_index`: Initial voxel index $(i_x, i_y, i_z)$ containing the ray start point.
*   `step_index`: Direction of traversal per axis $(s_x, s_y, s_z)$, values in $\{-1, 0, 1\}$.
*   `tdist`: Distance along the ray to the next voxel boundary for each axis $(t_x, t_y, t_z)$.
*   `delta`: Distance along the ray to traverse one voxel unit for each axis $(\Delta_x, \Delta_y, \Delta_z)$.

**Data Structures:**
*   `current_index`: `int3` (3 integers).
*   `step_index`: `int3` (3 integers).
*   `tdist`: `float3` (3 floats).
*   `delta`: `float3` (3 floats).

**Steps:**

1.  **Compute Voxel Size:**
    Calculate the physical size of a single voxel. [S2, S3, unofficial]
    $$ V = \frac{B_{max} - B_{min}}{R} $$
    Where division is component-wise.
    $$ V_x = \frac{B_{max,x} - B_{min,x}}{R_x}, \quad V_y = \frac{B_{max,y} - B_{min,y}}{R_y}, \quad V_z = \frac{B_{max,z} - B_{min,z}}{R_z} $$

2.  **Compute Ray Start and End Points:**
    Calculate the world-space positions at the traversal bounds, applying epsilon to avoid boundary precision issues. [S2, S3, unofficial]
    $$ P_{start} = O + D \cdot (t_{min} + \epsilon) $$
    $$ P_{end} = O + D \cdot (t_{max} - \epsilon) $$

3.  **Compute Inverse Direction:**
    Calculate the inverse of the ray direction components. [S3, S5, unofficial]
    $$ I_x = \begin{cases} 0.0 & \text{if } D_x = 0 \\ 1.0 / D_x & \text{otherwise} \end{cases} $$
    $$ I_y = \begin{cases} 0.0 & \text{if } D_y = 0 \\ 1.0 / D_y & \text{otherwise} \end{cases} $$
    $$ I_z = \begin{cases} 0.0 & \text{if } D_z = 0 \\ 1.0 / D_z & \text{otherwise} \end{cases} $$
    Handle zero components to prevent division by zero. [S3, S5, unofficial]

4.  **Compute Step Direction (`step_index`):**
    Determine the sign of the traversal for each axis. [S2, S3, unofficial]
    $$ s_x = \begin{cases} 1 & \text{if } D_x > 0 \\ 0 & \text{if } D_x = 0 \\ -1 & \text{if } D_x < 0 \end{cases} $$
    $$ s_y = \begin{cases} 1 & \text{if } D_y > 0 \\ 0 & \text{if } D_y = 0 \\ -1 & \text{if } D_y < 0 \end{cases} $$
    $$ s_z = \begin{cases} 1 & \text{if } D_z > 0 \\ 0 & \text{if } D_z = 0 \\ -1 & \text{if } D_z < 0 \end{cases} $$

5.  **Compute Initial Voxel Index (`current_index`):**
    Map the start point $P_{start}$ to voxel coordinates. [S2, S3, unofficial]
    $$ C_{start} = \frac{P_{start} - B_{min}}{V} $$
    $$ i_x = \text{clamp}(\lfloor C_{start,x} \rfloor, 0, R_x - 1) $$
    $$ i_y = \text{clamp}(\lfloor C_{start,y} \rfloor, 0, R_y - 1) $$
    $$ i_z = \text{clamp}(\lfloor C_{start,z} \rfloor, 0, R_z - 1) $$

6.  **Compute Distance to Next Boundary (`tdist`):**
    Calculate the distance along the ray from $P_{start}$ to the first voxel boundary in each axis. [S3, unofficial] First, calculate the world position of the current voxel boundary in the direction of travel. [S3, unofficial]
    $$ B_{curr,x} = B_{min,x} + i_x \cdot V_x $$
    $$ B_{curr,y} = B_{min,y} + i_y \cdot V_y $$
    $$ B_{curr,z} = B_{min,z} + i_z \cdot V_z $$
    Calculate the distance to the *next* boundary. [S3, unofficial] If moving in positive direction, the next boundary is $B_{curr} + V$. [S3, unofficial] If moving in negative direction, the next boundary is $B_{curr}$. [S3, unofficial]
    $$ T_{bound,x} = \begin{cases} B_{curr,x} + V_x & \text{if } D_x > 0 \\ B_{curr,x} & \text{if } D_x \le 0 \end{cases} $$
    $$ T_{bound,y} = \begin{cases} B_{curr,y} + V_y & \text{if } D_y > 0 \\ B_{curr,y} & \text{if } D_y \le 0 \end{cases} $$
    $$ T_{bound,z} = \begin{cases} B_{curr,z} + V_z & \text{if } D_z > 0 \\ B_{curr,z} & \text{if } D_z \le 0 \end{cases} $$
    Convert to ray parameter $t$:
    $$ t_{bound,x} = I_x \cdot (T_{bound,x} - P_{start,x}) $$
    $$ t_{bound,y} = I_y \cdot (T_{bound,y} - P_{start,y}) $$
    $$ t_{bound,z} = I_z \cdot (T_{bound,z} - P_{start,z}) $$
    Handle zero direction components by capping at $t_{max}$:
    $$ t_x = \begin{cases} t_{max} & \text{if } D_x = 0 \\ t_{bound,x} & \text{otherwise} \end{cases} $$
    $$ t_y = \begin{cases} t_{max} & \text{if } D_y = 0 \\ t_{bound,y} & \text{otherwise} \end{cases} $$
    $$ t_z = \begin{cases} t_{max} & \text{if } D_z = 0 \\ t_{bound,z} & \text{otherwise} \end{cases} $$

7.  **Compute Step Distance (`delta`):**
    Calculate the distance along the ray to traverse one full voxel unit. [S2, S3, unofficial]
    $$ \Delta_x = \begin{cases} 0.0 & \text{if } D_x = 0 \\ V_x \cdot I_x & \text{otherwise} \end{cases} $$
    $$ \Delta_y = \begin{cases} 0.0 & \text{if } D_y = 0 \\ V_y \cdot I_y & \text{otherwise} \end{cases} $$
    $$ \Delta_z = \begin{cases} 0.0 & \text{if } D_z = 0 \\ V_z \cdot I_z & \text{otherwise} \end{cases} $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def grid_traversal_setup_dda(ray_origin, ray_dir, tmin, tmax, aabb_min, aabb_max, resolution, eps=1e-6):
    # Helper definitions for self-contained execution
    class Vec3:
        def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
        def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
        def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
        def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
        def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
    class Vec3i:
        def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
        def __add__(self, o): return Vec3i(self.x+o.x, self.y+o.y, self.z+o.z)
        def __mul__(self, s): return Vec3i(self.x*s, self.y*s, self.z*s)
    def clamp(v, lo, hi): return max(lo, min(hi, v))
    def floor(v): return int(v) if v >= 0 else int(v) - (1 if v != int(v) else 0)

    # 1. Compute Voxel Size
    voxel_size = Vec3(
        (aabb_max.x - aabb_min.x) / resolution.x,
        (aabb_max.y - aabb_min.y) / resolution.y,
        (aabb_max.z - aabb_min.z) / resolution.z
    )
    
    # 2. Compute Ray Start and End Points
    ray_start = Vec3(
        ray_origin.x + ray_dir.x * (tmin + eps),
        ray_origin.y + ray_dir.y * (tmin + eps),
        ray_origin.z + ray_dir.z * (tmin + eps)
    )
    
    # 3. Compute Inverse Direction
    inv_dir = Vec3(
        0.0 if ray_dir.x == 0.0 else 1.0 / ray_dir.x,
        0.0 if ray_dir.y == 0.0 else 1.0 / ray_dir.y,
        0.0 if ray_dir.z == 0.0 else 1.0 / ray_dir.z
    )
    
    # 4. Compute Step Direction
    step_index = Vec3i(
        1 if ray_dir.x > 0.0 else (0 if ray_dir.x == 0.0 else -1),
        1 if ray_dir.y > 0.0 else (0 if ray_dir.y == 0.0 else -1),
        1 if ray_dir.z > 0.0 else (0 if ray_dir.z == 0.0 else -1)
    )
    
    # 5. Compute Initial Voxel Index
    start_voxel_float = Vec3(
        (ray_start.x - aabb_min.x) / voxel_size.x,
        (ray_start.y - aabb_min.y) / voxel_size.y,
        (ray_start.z - aabb_min.z) / voxel_size.z
    )
    current_index = Vec3i(
        clamp(floor(start_voxel_float.x), 0, resolution.x - 1),
        clamp(floor(start_voxel_float.y), 0, resolution.y - 1),
        clamp(floor(start_voxel_float.z), 0, resolution.z - 1)
    )
    
    # 6. Compute Distance to Next Boundary
    bound_pos = Vec3(
        aabb_min.x + current_index.x * voxel_size.x + (voxel_size.x if ray_dir.x > 0.0 else 0.0),
        aabb_min.y + current_index.y * voxel_size.y + (voxel_size.y if ray_dir.y > 0.0 else 0.0),
        aabb_min.z + current_index.z * voxel_size.z + (voxel_size.z if ray_dir.z > 0.0 else 0.0)
    )
    
    t_bound = Vec3(
        inv_dir.x * (bound_pos.x - ray_start.x),
        inv_dir.y * (bound_pos.y - ray_start.y),
        inv_dir.z * (bound_pos.z - ray_start.z)
    )
    
    tdist = Vec3(
        tmax if ray_dir.x == 0.0 else t_bound.x,
        tmax if ray_dir.y == 0.0 else t_bound.y,
        tmax if ray_dir.z == 0.0 else t_bound.z
    )
    
    # 7. Compute Step Distance
    delta = Vec3(
        0.0 if ray_dir.x == 0.0 else voxel_size.x * inv_dir.x,
        0.0 if ray_dir.y == 0.0 else voxel_size.y * inv_dir.y,
        0.0 if ray_dir.z == 0.0 else voxel_size.z * inv_dir.z
    )
    
    return current_index, step_index, tdist, delta
```

**Edge Cases and Pitfalls:**
*   Zero ray direction components cause division by zero in `inv_dir`. Handled by checking `ray.dir.x == 0.0` and capping `tdist` to `tmax` or setting step to 0 [S3, S4, unofficial].
*   Ray starting exactly on a grid boundary is handled correctly by the fractional distance logic [S4, unofficial].
*   Indices are clamped to `[0, resolution-1]` to prevent out-of-bounds access [S2, S3, unofficial].

## Subtopics

### [Binary Grid Ray Traversal Initialization](12500-binary-grid-ray-traversal-initialization.md)
Binary Grid Ray Traversal Initialization calculates the initial distance to the next voxel boundary (`tdist`) and the distance step between adjacent voxels (`delta`) for a ray traversing a binary grid. It handles rays parallel to axes by clamping distances to `tmax` and setting steps to 0.

### [3D Grid Traversal (DDA)](18053-3d-grid-traversal-dda.md)
This method traverses a uniform voxel grid along a ray to identify intersected cells, serving as the core lookup mechanism for grid-based acceleration structures in volume rendering and ray tracing. It builds on [Grid Traversal Setup (DDA)](12499-grid-traversal-setup-dda.md) by consuming the precomputed step parameters to iterate through the grid [G].

### [Ray Traversal Template Generation](18318-ray-traversal-template-generation.md)
Precomputes a 3D ray traversal pattern (DDA-like) for light rays to avoid per-ray floating-point division during rendering. It sets up a fixed-size lookup table of integer voxel offsets, allowing the renderer to step through a uniform grid using only integer arithmetic and addition, significantly reducing the computational cost of ray traversal.

### Single Grid Traversal Step
Increments the current voxel index along the axis with the smallest `tdist` and updates `tdist` by adding `delta` for that axis, with indices clamped to grid bounds [S2, unofficial].

### Medium Marching
Traverses a homogeneous voxel medium (single material row) from an internal origin to the first exit interface (empty or different material) [S5, unofficial]. It initializes `invDir`, `cell`, `step`, `tDelta`, `tMax` similarly to 3D-DDA but starting from `floor(rayOrigin)` [S5, unofficial]. It loops to advance the ray along the smallest `tMax`, checking if the cell is still within bounds, filled, and has the same material row as the medium [S5, unofficial]. Exact-zero direction components are handled by clamping `abs(rayDir)` components below `1e-6` to `1e-6` [S5, unofficial].

## Operating characteristics

*   **Time Complexity:** $O(1)$ per ray for setup. [G] The traversal itself is $O(N)$ where $N$ is the number of voxels intersected [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per ray (storing `tdist`, `delta`, `step_index`, `current_index`) [G].
*   **Measured Performance and Scaling:** Not given in the sources. [G]
*   **Strengths:** Simple to implement; efficient for uniform grids; leverages hardware floating-point units [G].
*   **Limitations:** Floating-point precision errors can cause missed voxels or infinite loops if not handled with epsilon; division by zero requires explicit checks for axis-aligned rays [G].
*   **When to use:** Uniform voxel grids where ray directions are arbitrary and precision requirements are moderate [G].
*   **When not to use:** Non-uniform grids (use [Computational Space Traversal](10339-computational-space-traversal.md) or [GrUG Traversal](24263-grug-traversal.md)); extremely high precision requirements (use [Robust Grid Traversal](9923-robust-grid-traversal.md)) [G].

## Background

The Digital Differential Analyzer (DDA) ray casting algorithm for voxel grids was developed in the early 2000s for real-time voxel rendering. [S1, unofficial] It was independently invented by multiple developers, including "higherspeed" and "Dmytry" on GameDev.net in August 2004, who noted its simplicity and orthogonality-based efficiency [S1, unofficial]. The method relies on the fact that a ray intersects voxel boundaries in a predictable sequence along each axis, allowing the next voxel to be determined by comparing the distances to the next boundary in each dimension. [S1, unofficial]

## Sources

[S1] Voxel Traversal Math | GameDev.net, https://gamedev.net/forums/topic/263736/, fetched 2026-10-26 (unofficial)
[S2] taylor2nerf/taylor-nerf, https://github.com/taylor2nerf/taylor-nerf, fetched 2026-10-26 (unofficial)
[S3] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
[S4] GitHub - Shubhayu15/PYVOXEL-Procedural-World: A Python-based procedural ..., https://github.com/Shubhayu15/PYVOXEL-Procedural-World, fetched 2026-10-29 (unofficial)
[S5] HollaFoil/Voxmat, https://github.com/HollaFoil/Voxmat, fetched 2026-10-28 (unofficial)
