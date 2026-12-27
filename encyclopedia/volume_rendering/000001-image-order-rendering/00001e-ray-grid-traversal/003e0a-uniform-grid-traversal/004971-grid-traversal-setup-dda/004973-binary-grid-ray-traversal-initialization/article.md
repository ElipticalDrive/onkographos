# Binary Grid Ray Traversal Initialization

Also called: tdist and delta calculation, traversal setup

## Overview
Binary Grid Ray Traversal Initialization calculates the initial distance to the next voxel boundary (`tdist`) and the distance step between adjacent voxels (`delta`) for a ray traversing a binary grid [S1, unofficial]. It handles rays parallel to grid axes by clamping distances to `tmax` and setting traversal steps to zero [S1, unofficial].

## How it works
**Inputs:**
- `ray_start`: Ray origin $(O_x, O_y, O_z)$ [G].
- `ray.inv_dir`: Inverse ray direction $(1/D_x, 1/D_y, 1/D_z)$, precomputed as $0.0$ for parallel axes [G].
- `voxel_size`: Uniform voxel dimension $V$ (scalar) [G].
- `aabb.min`: Minimum corner of the grid bounding box $(B_{min,x}, B_{min,y}, B_{min,z})$ [G].
- `current_index`: Current voxel index $(i, j, k)$ [G].
- `index_delta`: Step direction in index space $(\Delta i, \Delta j, \Delta k)$, typically $\pm 1$ or $0$ [G].
- `tmin`: Near clipping plane distance [G].
- `tmax`: Far clipping plane distance (infinity or scene bound) [G].

**Outputs:**
- `tdist`: Distance to the next voxel boundary along the ray for each axis [S1, unofficial].
- `delta`: Distance traveled to cross one voxel along the ray for each axis [S1, unofficial].
- `step_index`: Integer step direction for index update [S1, unofficial].

**Data Structures:**
- Vectors are 3-component floats [G].
- `tdist`, `delta`, `step_float`, `ray.inv_dir`, `ray_start`, `aabb.min` are 3D vectors [G].
- `step_index` is a 3D integer vector [G].

**Steps:**

1.  **Calculate Start Index:**
    Compute the index of the next voxel to enter:
    $$ \text{start\_index} = \text{current\_index} + \text{index\_delta} $$ [S1, unofficial].

2.  **Calculate Distance to Next Voxel Start ($tmax\_xyz$):**
    Compute the distance from the ray origin to the start of the next voxel in each dimension [S1, unofficial]. This represents the parameter $t$ where the ray enters the next voxel slab along each axis independently [G].
    $$ tmax\_xyz = ((\text{aabb.min} + (\text{start\_index} \times \text{voxel\_size}) - \text{ray\_start}) \times \text{ray.inv\_dir}) + tmin $$ [S1, unofficial].
    *Note: Multiplication and addition are component-wise.*

3.  **Initialize `tdist`:**
    For each axis $d \in \{x, y, z\}$:
    - If the ray direction component is $0.0$ (ray parallel to axis):
      $$ \text{tdist}_d = tmax $$
    - Else:
      $$ \text{tdist}_d = tmax\_xyz_d $$ [S1, unofficial].

4.  **Initialize `step_float`:**
    Determine the direction of traversal along each axis [G].
    For each axis $d \in \{x, y, z\}$:
    - If the ray direction component is $0.0$:
      $$ \text{step\_float}_d = 0.0 $$
    - Else if direction $> 0$:
      $$ \text{step\_float}_d = 1.0 $$
    - Else:
      $$ \text{step\_float}_d = -1.0 $$ [S1, unofficial].

5.  **Convert to Integer Step:**
    $$ \text{step\_index} = \lfloor \text{step\_float} \rfloor $$ [S1, unofficial].
    *Note: Since `step_float` is $\{-1, 0, 1\}$, truncation yields integer steps.*

6.  **Calculate `delta_temp`:**
    Compute the distance along the ray to cross one voxel in each dimension [S1, unofficial].
    $$ \text{delta\_temp} = \text{voxel\_size} \times \text{ray.inv\_dir} \times \text{step\_float} $$ [S1, unofficial].
    *Note: Multiplication is component-wise.*

7.  **Initialize `delta`:**
    For each axis $d \in \{x, y, z\}$:
    - If the ray direction component is $0.0$:
      $$ \text{delta}_d = tmax $$
    - Else:
      $$ \text{delta}_d = \text{delta\_temp}_d $$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def binary_grid_ray_traversal_initialization(ray_start, ray_inv_dir, voxel_size, aabb_min, current_index, index_delta, tmin, tmax):
    # Step 1: Calculate start index (component-wise addition)
    start_index = [current_index[i] + index_delta[i] for i in range(3)]

    # Step 2: Calculate tmax_xyz
    # Component-wise: (aabb_min + start_index * voxel_size - ray_start) * ray_inv_dir + tmin
    tmax_xyz = [((aabb_min[i] + start_index[i] * voxel_size - ray_start[i]) * ray_inv_dir[i]) + tmin for i in range(3)]

    # Step 3: Initialize tdist
    tdist = [0.0, 0.0, 0.0]
    for i in range(3):
        if ray_inv_dir[i] == 0.0:
            tdist[i] = tmax
        else:
            tdist[i] = tmax_xyz[i]

    # Step 4: Initialize step_float
    step_float = [0.0, 0.0, 0.0]
    for i in range(3):
        if ray_inv_dir[i] == 0.0:
            step_float[i] = 0.0
        elif ray_inv_dir[i] > 0.0:
            step_float[i] = 1.0
        else:
            step_float[i] = -1.0

    # Step 5: Convert step_float to integer step_index
    step_index = [int(step_float[i]) for i in range(3)]

    # Step 6: Calculate delta_temp
    delta_temp = [voxel_size * ray_inv_dir[i] * step_float[i] for i in range(3)]

    # Step 7: Initialize delta
    delta = [0.0, 0.0, 0.0]
    for i in range(3):
        if ray_inv_dir[i] == 0.0:
            delta[i] = tmax
        else:
            delta[i] = delta_temp[i]

    return tdist, delta, step_index
```

**Edge Cases and Pitfalls:**
- **Parallel Rays:** The implementation checks `inv_dir == 0.0` to detect parallel rays, assuming the inverse direction was precomputed as $0.0$ rather than infinity [G].
- **Boundary Overflow:** The initialization does not validate `start_index` against grid dimensions; boundary checks are deferred to the subsequent traversal step [G].

## Subtopics

### [Binary Grid Ray Traversal (Single Voxel Step)](12504-binary-grid-ray-traversal-single-voxel-step.md)
Advances the ray through a single voxel by determining the exit axis, updating the voxel index, and checking for grid boundary overflow. It differs from initialization by performing the actual index update and boundary check rather than setting up parameters [G]. Choose when discrete occupancy is needed and only presence/absence matters [G].

### [Anisotropic Grid Resolution for Ray Traversal](19826-anisotropic-grid-resolution-for-ray-traversal.md)
Optimizes traversal cost by aligning voxel dimensions with the primary direction of ray travel, reducing steps through empty space. It differs from initialization by modifying the grid's geometric definition rather than the traversal algorithm's step logic. Choose when grid resolution is non-uniform to minimize walk cost [G].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] YihangChen-ee/CNC, https://github.com/YihangChen-ee/CNC, fetched 2026-10-27 (unofficial)
