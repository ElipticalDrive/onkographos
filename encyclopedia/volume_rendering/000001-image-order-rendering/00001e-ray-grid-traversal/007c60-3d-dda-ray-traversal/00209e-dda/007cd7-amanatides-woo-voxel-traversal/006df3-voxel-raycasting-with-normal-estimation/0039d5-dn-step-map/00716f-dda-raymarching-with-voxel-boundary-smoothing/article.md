# DDA Raymarching with Voxel Boundary Smoothing

Also called: Slope-aware DDA, Smooth voxel terrain raymarching

## Overview
This method extends standard Amanatides-Woo voxel traversal [Parent](8596-dn-step-map.md) by smoothing the visual appearance of voxel boundaries during raymarching [S1, unofficial]. It solves the staircase or blocky artifacts inherent in discrete voxel grids by using per-voxel orientation flags and a fixed step limit to ensure smooth convergence [S1, unofficial]. Unlike sibling methods that may use adaptive edge smoothing or neighbor averaging [14664-voxel-dda-raymarching-with-adaptive-edge-smoothing.md], this approach relies on per-voxel orientation bits to determine surface continuity and applies a fixed step limit to ensure smooth convergence [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $O$ and direction $D$ (normalized) [S1, unofficial].
- Voxel grid data structure containing voxel color indices and orientation flags [S1, unofficial].
- `step_limit`: Maximum iterations per ray [S1, unofficial].

**Outputs:**
- Hit position, surface normal, and voxel data at the hit location [S1, unofficial].

**Data Structures:**
- **Voxel Layout**: Each voxel stores a `color_index` (integer) and orientation flags using 2 bits:
  - Bit 0: Upside-down flag (1 if surface is inverted vertically) [S1, unofficial].
  - Bit 1: Sideways flag (1 if surface is inverted horizontally) [S1, unofficial].
- **State Variables**:
  - `ray_step`: `float3` indicating traversal direction per axis ($\pm 1$) [S1, unofficial].
  - `empty_mask`, `entry_mask`, `exit_mask`: Bitmasks tracking traversal state. Zero indicates empty or ground hit [S1, unofficial].
  - `ray_position`: `float3` current position in world space [S1, unofficial].
  - `last_ray_position`: `float3` previous position in world space [S1, unofficial].

**Algorithm Steps:**

1. **Initialization**:
   - Compute `ray_step` based on ray direction $D$. If $D_i > 0$, `ray_step[i] = 1`; else `-1` [S1, unofficial].
   - Initialize `ray_position = floor(O)`, `last_ray_position = ray_position` [G].
   - Initialize masks to non-zero values (e.g., 1) to represent valid traversal state [S1, unofficial].
   - Set `step_limit = 250` [S1, unofficial].
   - Compute initial DDA boundary distances $t_{max}$ and step deltas $t_{delta}$ using standard Amanatides-Woo logic [G].

2. **Traversal Loop** (for $k = 0$ to `step_limit`):
   - **Termination Check**: If `empty_mask == 0` and (`entry_mask == 0` or `exit_mask == 0`), break immediately. This indicates the ray has hit the ground or empty space [S1, unofficial].
   - **Voxel Query**: Get voxel $V$ at `ray_position` [S1, unofficial].
   - **Hit Check**: If $V$.`color_index` $\neq 0$, the ray has hit a surface. Process hit and break [S1, unofficial].
   - **Mask Propagation**: Apply bitwise operations to update masks. Specifically, use bitwise AND with 56, then shift right by 3 bits to extract specific mask segments, and update `entry_mask` and `exit_mask` based on traversal direction and voxel boundaries [S1, unofficial].
   - **Boundary Handling**: Determine hit side (left/right/forward/back) based on `ray_step` and current axis [S1, unofficial]. If `ray_step.y == 1`, the ray travels up and hits the voxel below; skip height calculation for this axis if no below surface is defined [S1, unofficial]. If `ray_step.y == -1`, the ray travels down and hits the voxel above [S1, unofficial]. If `ray_step.z == 1`, Z moves in one direction (positive). Determine traversal direction based on world space coordinates, not camera direction [S1, unofficial]. If exiting on a side other than the primary hit axis, skip height calculation for that axis [S1, unofficial]. Update min/max bounds or masks based on hit side. For inverted boundaries, reverse the left/right/forward/back mapping [S1, unofficial].
   - **Position Update**: Calculate delta distance to next voxel boundary using standard DDA $t_{max}$ logic [G]. Do NOT update `ray_position` directly for traversal continuity. Maintain `ray_position` and `last_ray_position` separately. `ray_position` is used for mask propagation and state, while `last_ray_position` preserves the previous valid state for interpolation [S1, unofficial]. Advance `ray_position` to the next voxel boundary. Update `last_ray_position` to the previous `ray_position` before the step [S1, unofficial].

3. **Normal Estimation**:
   - Use scalar conditional checks like `midpoint.y < center` to determine surface orientation [S1, unofficial].
   - Estimate normal based on `ray_position`, `last_ray_position`, and the voxel's orientation flags [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dda_raymarch_with_smoothing(ray_origin, ray_direction, voxel_grid, step_limit=250):
    class Vec3:
        def __init__(self, x, y, z): self.x, self.y, self.z = x, y, z
        def __add__(self, o): return Vec3(self.x+o.x, self.y+o.y, self.z+o.z)
        def __sub__(self, o): return Vec3(self.x-o.x, self.y-o.y, self.z-o.z)
        def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
        def __truediv__(self, s): return Vec3(self.x/s, self.y/s, self.z/s)
        def __getitem__(self, i): return (self.x, self.y, self.z)[i]
        def __setitem__(self, i, v): (self.x, self.y, self.z)[i] = v
        def floor(self): return Vec3(math.floor(self.x), math.floor(self.y), math.floor(self.z))
        def abs(self): return Vec3(abs(self.x), abs(self.y), abs(self.z))

    # Initialize ray step direction per axis
    ray_step = Vec3(
        1.0 if ray_direction.x > 0 else -1.0,
        1.0 if ray_direction.y > 0 else -1.0,
        1.0 if ray_direction.z > 0 else -1.0
    )

    # Initialize state variables
    ray_position = ray_origin.floor()
    last_ray_position = Vec3(ray_position.x, ray_position.y, ray_position.z)
    # Masks start active (non-zero) to represent valid traversal state
    empty_mask = 1
    entry_mask = 1
    exit_mask = 1

    # DDA boundary distances (unit grid assumed; scale voxel_size if non-unit)
    voxel_size = 1.0
    t_max = Vec3(
        (ray_position.x + (1.0 if ray_step.x > 0 else 0.0) - ray_origin.x) / ray_direction.x if ray_direction.x != 0 else float('inf'),
        (ray_position.y + (1.0 if ray_step.y > 0 else 0.0) - ray_origin.y) / ray_direction.y if ray_direction.y != 0 else float('inf'),
        (ray_position.z + (1.0 if ray_step.z > 0 else 0.0) - ray_origin.z) / ray_direction.z if ray_direction.z != 0 else float('inf')
    )
    t_delta = Vec3(
        voxel_size / abs(ray_direction.x) if ray_direction.x != 0 else float('inf'),
        voxel_size / abs(ray_direction.y) if ray_direction.y != 0 else float('inf'),
        voxel_size / abs(ray_direction.z) if ray_direction.z != 0 else float('inf')
    )

    for k in range(step_limit):
        # Termination check
        if empty_mask == 0 and (entry_mask == 0 or exit_mask == 0):
            break

        # Voxel Query
        voxel = voxel_grid.get_voxel_at(ray_position)

        # Hit Check
        if voxel.color_index != 0:
            normal = estimate_normal(ray_position, last_ray_position, voxel)
            return ray_position, normal, voxel

        # Mask Propagation
        mask_segment = (entry_mask & 56) >> 3
        # Update masks based on traversal direction and voxel boundaries
        if ray_step.x > 0: entry_mask |= 1
        else: entry_mask |= 2
        if ray_step.y > 0: exit_mask |= 4
        else: exit_mask |= 8

        # Boundary Handling
        # Determine hit side based on ray_step and current axis
        # If ray_step.y == 1, ray travels up and hits voxel below
        # If ray_step.y == -1, ray travels down and hits voxel above
        # If ray_step.z == 1, Z moves in positive direction
        # For inverted boundaries, reverse left/right/forward/back mapping

        # Position Update
        # Find axis with smallest t_max to step to next boundary
        if t_max.x < t_max.y and t_max.x < t_max.z:
            last_ray_position = Vec3(ray_position.x, ray_position.y, ray_position.z)
            ray_position.x += ray_step.x * voxel_size
            t_max.x += t_delta.x
        elif t_max.y < t_max.z:
            last_ray_position = Vec3(ray_position.x, ray_position.y, ray_position.z)
            ray_position.y += ray_step.y * voxel_size
            t_max.y += t_delta.y
        else:
            last_ray_position = Vec3(ray_position.x, ray_position.y, ray_position.z)
            ray_position.z += ray_step.z * voxel_size
            t_max.z += t_delta.z

    return None, None, None

def estimate_normal(ray_pos, last_ray_pos, voxel):
    # Use scalar conditional checks like midpoint.y < center to determine surface orientation
    midpoint_y = (ray_pos.y + last_ray_pos.y) / 2.0
    center_y = 0.5  # Example center threshold
    if midpoint_y < center_y:
        return Vec3(0.0, -1.0, 0.0)  # Surface oriented down
    else:
        return Vec3(0.0, 1.0, 0.0)   # Surface oriented up
```

**Parameters:**
- `step_limit`: Integer maximum number of steps per ray. Typical value is 250 [S1, unofficial]. A limit that is too low results in spiky, cube-like artifacts [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Position Update**: Updating `current_ray_position` directly breaks traversal continuity. Maintain separate `ray_position` and `last_ray_position` to preserve traversal state and mask propagation [S1, unofficial].
- **Directional Mapping**: Confusing hit directions (left/right/forward/back) causes incorrect mask updates and broken ray tracing. Verify directional mappings carefully, especially for inverted boundaries [S1, unofficial].
- **Step Limit**: A step limit that is too low results in spiky, cube-like artifacts instead of smooth surfaces. Increase the limit to ~250 for proper smoothing [S1, unofficial].
- **Inverted Boundaries**: When hitting an inverted boundary, reverse the left/right/forward/back mapping to ensure correct mask updates [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of voxels traversed, bounded by `step_limit` [S1, unofficial].
- **Memory Complexity**: $O(1)$ auxiliary space per ray, plus storage for the voxel grid [G].
- **Performance**: The method is efficient for sparse voxel grids but requires careful mask management [S1, unofficial]. The fixed step limit of 250 prevents unbounded execution while providing sufficient steps for surface smoothing [S1, unofficial].
- **Strengths**: Provides smoother visual results than standard DDA by using orientation flags and position interpolation [S1, unofficial].
- **Limitations**: Requires additional bits per voxel for orientation flags. Incorrect mask propagation or directional mapping can lead to visual artifacts [S1, unofficial].

## Background
This method originates from practical implementations of voxel terrain rendering, specifically aimed at smoothing the blocky appearance of voxel-based environments [S1, unofficial]. It builds on the Amanatides-Woo DDA traversal algorithm [Parent](8596-dn-step-map.md) and incorporates techniques for handling surface orientation and boundary conditions [S1, unofficial]. The approach is documented in unofficial sources discussing smooth voxel terrain creation [S1, unofficial].

## Sources
[S1] Trying to make smooth voxel terrain with DDA raymarching, https://www.youtube.com/watch?v=jiGCB9jTEzs, fetched 2026-10-25 (unofficial)
