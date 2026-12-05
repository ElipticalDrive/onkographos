# Discrete Ray Casting

Also called: 3D Bresenham Ray Casting, Discrete Ray-Casting Intersection, Discrete Ray-Casting using Figueiredo-Reveillès' Naive 3D Lines, Figueiredo-Reveillès Ray Casting, Line Scan-conversion Ray Casting, Voxelization-based Ray Casting

## Overview
Discrete Ray Casting is a direct volume rendering technique that traverses a discrete, voxelized representation of the ray rather than a continuous mathematical line [S1][S2, unofficial]. It differs from continuous traversal methods (such as [DDA Traversal](3061-digital-differential-analyzer-dda-traversal.md)) by generating the ray path using integer arithmetic via a 3D Bresenham-like algorithm or 3D line scan-conversion, effectively treating the ray as a sequence of occupied voxels [S1][S2, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ (normalized or unnormalized) [G].
- Uniform grid with voxel size $v$ and dimensions $N_x, N_y, N_z$ [G].
- Volume data array $V$ where $V[i,j,k]$ stores the scalar value at voxel indices $(i,j,k)$ [S1].

**Outputs:**
- Accumulated color and opacity for the pixel corresponding to the ray [S1].

**Data Structures:**
- **Voxel Indices:** Integer tuple $(i, j, k)$ representing the current voxel [G].
- **Ray State:** Current position in voxel space, updated via integer increments [S1].

**Algorithm Steps:**
1.  **Initialization:** Define the viewing direction using a point $O$ at finite distance and the scene center $C$, assuming parallel projection [S1]. Select two orthogonal projection planes (e.g., $P_1$ in the $uv$-plane and $P_2$ in the $ut$-plane) for the 2D projections of the discrete 3D line [S1].
2.  **Discretization:** Generate the sequence of voxels intersected by the ray using the Figueiredo-Reveillès 3D naive line algorithm, which is a direct extension of the 2D Bresenham line algorithm [S1][S2, unofficial]. This produces a list of integer voxel coordinates $(i_m, j_m, k_m)$ for $m=0 \dots M-1$ [G].
3.  **Intersection:** Compute the entry point of each ray into the data volume by reducing the 3D intersection to two 2D intersection computations in the selected planes [S1]. The entry point is $(u, V(D_{k_1}, u), T(D'_{k_2}, u))$ where $u = \min(u_1, u_2)$ [S1].
4.  **Sampling & Integration:** For each voxel in the sequence, retrieve the scalar value $s_m = V[i_m, j_m, k_m]$ using zero-order interpolation [S1][S2, unofficial]. Map the scalar to color and opacity, then composite the contribution of each voxel along the path to produce the final pixel value [S2, unofficial].
5.  **Termination:** Stop when the ray exits the grid bounds or a maximum opacity threshold is reached [G].

**Formulas:**
For the 2D Bresenham lines $D_{k_1}$ and $D'_{k_2}$ in planes $P_1$ and $P_2$ (assuming slope in $[0, 1]$) [S1]:
$$a = \Delta_v, \quad b = -\Delta_u, \quad c = \left[\frac{\omega}{2}\right] - (au_0 + bv_0 + k_1\omega), \quad \omega = \max(|a|, |b|)$$
$$a = \Delta_t, \quad b = -\Delta_u, \quad c = \left[\frac{\omega}{2}\right] - (au_0 + bt_0 + k_2\omega), \quad \omega = \max(|a|, |b|)$$
The bounds for indices $k_1$ and $k_2$ are determined using volume vertex projections: $k_1 \in [k_{1 \min}, k_{1 \max}]$ and $k_2 \in [k_{2 \min}, k_{2 \max}]$ [S1].
The discrete line generation updates coordinates incrementally using remainders $r_1$ and $r_2$ [S1]:
$$r_1 \leftarrow r_1 + |\Delta[Y]|, \quad \text{if } r_1 \geq |\Delta[X]| \text{ then } r_1 \leftarrow r_1 - |\Delta[X]|, \quad pt[Y] \leftarrow pt[Y] + \text{sign}(\Delta[X])$$
$$r_2 \leftarrow r_2 + |\Delta[Z]|, \quad \text{if } r_2 \geq |\Delta[X]| \text{ then } r_2 \leftarrow r_2 - |\Delta[X]|, \quad pt[Z] \leftarrow pt[Z] + \text{sign}(\Delta[X])$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def discrete_ray_casting(ray_origin, ray_direction, voxel_size, volume_data, grid_bounds):
    # 1. Initialize voxel indices from ray origin
    current_voxel = [int(ray_origin[i] // voxel_size) for i in range(3)]
    current_voxel = [max(grid_bounds.min[i], min(grid_bounds.max[i], current_voxel[i])) for i in range(3)]
    
    # 2. Compute direction deltas in voxel space for Bresenham generation
    dx = int(abs(ray_direction[0]) / voxel_size)
    dy = int(abs(ray_direction[1]) / voxel_size)
    dz = int(abs(ray_direction[2]) / voxel_size)
    step = [1 if ray_direction[i] > 0 else (-1 if ray_direction[i] < 0 else 0) for i in range(3)]
    
    # 3. Figueiredo-Reveillès 3D naive line generation loop [S1]
    r1 = 0.0
    r2 = 0.0
    accumulated_color = [0.0, 0.0, 0.0]
    accumulated_opacity = 0.0
    
    # Iterate until ray exits grid bounds
    while grid_bounds.min[0] <= current_voxel[0] <= grid_bounds.max[0] and \
          grid_bounds.min[1] <= current_voxel[1] <= grid_bounds.max[1] and \
          grid_bounds.min[2] <= current_voxel[2] <= grid_bounds.max[2]:
        
        # Sample and composite current voxel [S2, unofficial]
        scalar = volume_data[current_voxel[0], current_voxel[1], current_voxel[2]]
        opacity = min(1.0, scalar * voxel_size)  # Standard mapping [G]
        color = [scalar, scalar, scalar]  # Standard mapping [G]
        
        weight = opacity * (1.0 - accumulated_opacity)
        accumulated_color = [
            accumulated_color[i] + color[i] * weight for i in range(3)
        ]
        accumulated_opacity += weight
        
        if accumulated_opacity >= 1.0:
            break
        
        # Increment X axis (primary axis for Bresenham generation)
        current_voxel[0] += step[0]
        r1 += dy
        if r1 >= dx:
            r1 -= dx
            current_voxel[1] += step[1]
        r2 += dz
        if r2 >= dx:
            r2 -= dx
            current_voxel[2] += step[2]
            
    return accumulated_color
```

**Edge Cases and Pitfalls:**
- **Precision:** Integer arithmetic avoids floating-point accumulation errors in traversal but may introduce aliasing artifacts if the ray direction is not aligned with the grid [S1].
- **Degenerate Input:** Rays parallel to grid axes may require special handling in the Bresenham implementation to avoid skipping voxels or double-counting [S1].
- **Boundary Conditions:** The Bresenham algorithm must correctly handle the exit condition from the grid volume [S1].

## Subtopics

### [Run-based ray traversal](23169-run-based-ray-traversal.md)
Run-based ray traversal is a method for efficiently determining the path of a ray through a discrete height field grid by grouping contiguous cells with identical y-coordinates into "runs," thereby reducing the number of traversal steps from $O(n)$ to $O(n/r)$, where $n$ is the total number of cells and $r$ is the average run length. It differs from standard cell-based algorithms (like DDA) by calculating the length of entire segments of the ray path in a single step using an intercept sequence derived from the ray's slope, rather than stepping through individual lattice points. [Run-based ray traversal](23169-run-based-ray-traversal.md)

### Geometric Correction
Geometric correction is a method to rescale the intermediate screen from ray-casting to fit the final rectangular screen, using discrete affine mapping based on Bresenham line tiling. It projects runs of adequate Bresenham 2D lines over single pixels to rescale the whole intermediate screen. [Geometric Correction](23169-geometric-correction.md)

## Operating characteristics
- **Time Complexity:** $O(L)$, where $L$ is the number of voxels intersected by the ray, determined by the length of the Bresenham path [S1].
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Simple implementation; uses integer arithmetic for traversal; ensures each point of the scene belongs to one and only one ray, tiling the space without losses or doublings [S1].
- **Limitations:** Aliasing artifacts due to discrete sampling; less accurate than continuous methods for oblique rays [S1].
- **When to use:** When computational resources are limited and high precision is not critical; suitable for real-time applications on simple uniform volumes [S1].

## Background
Discrete Ray Casting was introduced as an alternative to continuous ray casting methods, leveraging classic computer graphics line-drawing algorithms (Bresenham's algorithm) for volume traversal [S1]. It is part of the early direct volume rendering techniques that sought to simplify the traversal process by avoiding floating-point arithmetic [S1]. The method is based on the theory of arithmetic discrete geometry and uses Figueiredo-Reveillès' discrete naive 3D lines to model the rays [S1].

## Sources
[S1] Discrete Ray-Casting, https://doi.org/10.1007/3-540-49126-0_34, fetched 2026-10-24
[S2] Volume Rendering, https://www.cs.unh.edu/~cs880/visualization/Celebi-Volume%20Rendering.pdf, fetched 2026-10-26 (unofficial)
[S3] graphXDoses/VolumeInspector, https://github.com/graphXDoses/VolumeInspector, fetched 2026-10-28
