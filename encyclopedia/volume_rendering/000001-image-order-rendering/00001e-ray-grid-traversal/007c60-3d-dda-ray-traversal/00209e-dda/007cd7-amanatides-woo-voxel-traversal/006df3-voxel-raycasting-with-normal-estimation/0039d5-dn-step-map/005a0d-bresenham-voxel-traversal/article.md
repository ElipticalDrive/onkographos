# Bresenham Voxel Traversal

Also called: Bresenham-like Voxel Traversal, MarchRayVoxelBresenham, Ray-Voxel Grid Intersection (Bresenham)

## Overview
Bresenham Voxel Traversal is a discrete voxel traversal algorithm that uses an integral error-accumulation method to step through voxels along the dominant axis of a ray [S1, unofficial]. It generates a full sequence of visited voxel coordinates rather than just the first hit, and differs from floating-point DDA variants by relying on integer-like error accumulation for axis increments [S1, unofficial].

## How it works
**Inputs:** Ray origin $O$, ray direction $D$, voxel grid bounding box, and a ray-cube intersection function `RayCubeSlabsIntersection` that returns the entry parameter $t_{entry}$ and exit parameter $t_{exit}$ [S1, unofficial].
**Outputs:** A list of 3D integer coordinates $(i, j, k)$ representing the sequence of visited voxels [S1, unofficial].

**Data Structures:**
- `vec3`: A 3D vector type with components $x, y, z$.
- `vector<vec3>`: A dynamic array of 3D vectors for the output [S1, unofficial].

**Parameters:**
- `EPSILON`: A small positive constant used to offset the start point when the ray originates outside the grid [S1, unofficial].

**Steps:**

1.  **Ray-Grid Intersection:**
    Compute $t_{entry}$ and $t_{exit}$ using `RayCubeSlabsIntersection` [S1, unofficial].
    If $t_{entry} < \text{EPSILON}$, push $(-1, -1, -1)$ to the output list and return [S1, unofficial].

2.  **Determine Start and End Points:**
    Calculate the start and end points of the ray segment within the grid [S1, unofficial].
    - If the ray origin $O$ is outside the grid, $\text{start} = O + (t_{entry} + \text{EPSILON}) \cdot D$ [S1, unofficial].
    - If the ray origin $O$ is inside the grid, $\text{start} = O$ [S1, unofficial].
    - Compute $\text{end} = O + t_{exit} \cdot D$ [S1, unofficial].

3.  **Calculate Deltas and Increments:**
    Calculate deltas $\Delta x, \Delta y, \Delta z$ as the difference in world coordinates between the end and start points [S1, unofficial].
    - $\Delta x = \text{end}.x - \text{start}.x$
    - $\Delta y = \text{end}.y - \text{start}.y$
    - $\Delta z = \text{end}.z - \text{start}.z$
    
    Compute absolute lengths $L_x = \lfloor |\Delta x| \rfloor$, $L_y = \lfloor |\Delta y| \rfloor$, $L_z = \lfloor |\Delta z| \rfloor$ [G].
    Determine direction signs $s_x, s_y, s_z \in \{-1, 0, 1\}$ based on the signs of $\Delta x, \Delta y, \Delta z$ [G].
    Multiply absolute deltas by 2:
    - $dx2 = 2 L_x$
    - $dy2 = 2 L_y$
    - $dz2 = 2 L_z$

4.  **Determine Dominant Axis:**
    Identify the axis with the maximum absolute delta [S1, unofficial].
    - If $|\Delta x| \ge |\Delta y|$ and $|\Delta x| \ge |\Delta z|$, X is dominant.
    - If $|\Delta y| \ge |\Delta x|$ and $|\Delta y| \ge |\Delta z|$, Y is dominant.
    - If $|\Delta z| \ge |\Delta x|$ and $|\Delta z| \ge |\Delta y|$, Z is dominant.

5.  **Traverse Voxels:**
    Initialize the current voxel position $(i, j, k)$ to $(\lfloor \text{start}.x \rfloor, \lfloor \text{start}.y \rfloor, \lfloor \text{start}.z \rfloor)$, clamped to the grid bounds [G].
    
    **Case 1: X is dominant**
    - Initialize error terms:
      - $err\_1 = dy2 - L_x$
      - $err\_2 = dz2 - L_x$
    - Loop $ii$ from $0$ to $L_x - 1$:
      - Push current point $(i, j, k)$ to output [S1, unofficial].
      - If $err\_1 > 0$:
        - $j += s_y$
        - $err\_1 -= dx2$
      - If $err\_2 > 0$:
        - $k += s_z$
        - $err\_2 -= dx2$
      - $err\_1 += dy2$
      - $err\_2 += dz2$
      - $i += s_x$
    - Push final point $(i, j, k)$ after the loop [S1, unofficial].

    **Case 2: Y is dominant**
    - Initialize error terms:
      - $err\_1 = dx2 - L_y$
      - $err\_2 = dz2 - L_y$
    - Loop $ii$ from $0$ to $L_y - 1$:
      - Push current point $(i, j, k)$ to output [S1, unofficial].
      - If $err\_1 > 0$:
        - $i += s_x$
        - $err\_1 -= dy2$
      - If $err\_2 > 0$:
        - $k += s_z$
        - $err\_2 -= dy2$
      - $err\_1 += dx2$
      - $err\_2 += dz2$
      - $j += s_y$
    - Push final point $(i, j, k)$ after the loop [S1, unofficial].

    **Case 3: Z is dominant**
    - Initialize error terms:
      - $err\_1 = dy2 - L_z$
      - $err\_2 = dx2 - L_z$
    - Loop $ii$ from $0$ to $L_z - 1$:
      - Push current point $(i, j, k)$ to output [S1, unofficial].
      - If $err\_1 > 0$:
        - $j += s_y$
        - $err\_1 -= dz2$
      - If $err\_2 > 0$:
        - $i += s_x$
        - $err\_2 -= dz2$
      - $err\_1 += dy2$
      - $err\_2 += dx2$
      - $k += s_z$
    - Push final point $(i, j, k)$ after the loop [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def bresenham_voxel_traversal(origin, direction, grid_min, grid_max, ray_cube_intersection):
    """
    Traverses a voxel grid using Bresenham-like integer arithmetic.
    
    Args:
        origin: vec3, ray origin
        direction: vec3, normalized ray direction
        grid_min: vec3, minimum corner of the voxel grid (inclusive)
        grid_max: vec3, maximum corner of the voxel grid (exclusive)
        ray_cube_intersection: function, returns (t_entry, t_exit) for ray and grid bounding box
        
    Returns:
        list of vec3, voxel coordinates visited
    """
    # 1. Ray-Grid Intersection
    t_entry, t_exit = ray_cube_intersection(origin, direction, grid_min, grid_max)
    
    EPSILON = 1e-6
    if t_entry < EPSILON:
        return [vec3(-1, -1, -1)]
    
    # 2. Determine Start and End Points
    inside = all(grid_min[i] <= origin[i] < grid_max[i] for i in range(3))
    start = origin if inside else origin + (t_entry + EPSILON) * direction
    end = origin + t_exit * direction
    
    # 3. Calculate Deltas and Increments
    dx = end.x - start.x
    dy = end.y - start.y
    dz = end.z - start.z
    
    abs_dx = abs(dx)
    abs_dy = abs(dy)
    abs_dz = abs(dz)
    
    x_length = int(abs_dx)
    y_length = int(abs_dy)
    z_length = int(abs_dz)
    
    x_inc = 1 if dx > 0 else (-1 if dx < 0 else 0)
    y_inc = 1 if dy > 0 else (-1 if dy < 0 else 0)
    z_inc = 1 if dz > 0 else (-1 if dz < 0 else 0)
    
    dx2 = 2 * x_length
    dy2 = 2 * y_length
    dz2 = 2 * z_length
    
    # 4. Determine Dominant Axis
    if abs_dx >= abs_dy and abs_dx >= abs_dz:
        # X is dominant
        err_1 = dy2 - x_length
        err_2 = dz2 - x_length
        i = int(start.x)
        j = int(start.y)
        k = int(start.z)
        # Clamp to grid bounds [G]
        i = max(grid_min.x, min(grid_max.x - 1, i))
        j = max(grid_min.y, min(grid_max.y - 1, j))
        k = max(grid_min.z, min(grid_max.z - 1, k))
        
        points = []
        for _ in range(x_length):
            points.append(vec3(i, j, k))
            if err_1 > 0:
                j += y_inc
                err_1 -= dx2
            if err_2 > 0:
                k += z_inc
                err_2 -= dx2
            err_1 += dy2
            err_2 += dz2
            i += x_inc
        points.append(vec3(i, j, k))
        return points
        
    elif abs_dy >= abs_dx and abs_dy >= abs_dz:
        # Y is dominant
        err_1 = dx2 - y_length
        err_2 = dz2 - y_length
        i = int(start.x)
        j = int(start.y)
        k = int(start.z)
        i = max(grid_min.x, min(grid_max.x - 1, i))
        j = max(grid_min.y, min(grid_max.y - 1, j))
        k = max(grid_min.z, min(grid_max.z - 1, k))
        
        points = []
        for _ in range(y_length):
            points.append(vec3(i, j, k))
            if err_1 > 0:
                i += x_inc
                err_1 -= dy2
            if err_2 > 0:
                k += z_inc
                err_2 -= dy2
            err_1 += dx2
            err_2 += dz2
            j += y_inc
        points.append(vec3(i, j, k))
        return points
        
    else:
        # Z is dominant
        err_1 = dy2 - z_length
        err_2 = dx2 - z_length
        i = int(start.x)
        j = int(start.y)
        k = int(start.z)
        i = max(grid_min.x, min(grid_max.x - 1, i))
        j = max(grid_min.y, min(grid_max.y - 1, j))
        k = max(grid_min.z, min(grid_max.z - 1, k))
        
        points = []
        for _ in range(z_length):
            points.append(vec3(i, j, k))
            if err_1 > 0:
                j += y_inc
                err_1 -= dz2
            if err_2 > 0:
                i += x_inc
                err_2 -= dz2
            err_1 += dy2
            err_2 += dx2
            k += z_inc
        points.append(vec3(i, j, k))
        return points
```

**Edge Cases and Pitfalls:**
- **Precision:** The algorithm uses `EPSILON` to offset the start point when the ray originates outside the grid, preventing missed voxels due to floating-point rounding [S1, unofficial].
- **Degenerate Input:** If the ray does not intersect the grid or starts inside with an immediate exit, the algorithm returns $(-1, -1, -1)$ [S1, unofficial].
- **Zero Direction Components:** If a direction component is zero, the corresponding increment is $0$, and the error terms for that axis are skipped, correctly collapsing the traversal to a lower-dimensional path [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Performance:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.

## Background
The Bresenham Voxel Traversal algorithm is used in the `MarchRayVoxel` function to generate a sequence of voxel coordinates for light transmittance calculations [S1, unofficial]. The method is applied within volumetric rendering pipelines to step through voxel grids along ray paths [S1, unofficial].

## Sources
[S1] dotcamdev/VolumetricClouds, https://github.com/dotcamdev/VolumetricClouds, fetched 2026-10-26 (unofficial)
