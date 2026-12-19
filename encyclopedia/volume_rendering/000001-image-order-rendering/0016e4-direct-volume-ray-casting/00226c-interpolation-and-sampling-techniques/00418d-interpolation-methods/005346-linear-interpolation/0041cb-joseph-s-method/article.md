# Joseph's Method


## Overview
Joseph's Method is a forward projection algorithm used in computed tomography (CT) and volume rendering to compute line integrals through a discrete voxel grid [S1, unofficial]. It performs similarly to Köhler's method in accuracy, despite using a skewed bilinear kernel compared to Köhler's tri-linear kernel [S1, unofficial].

## How it works
**Inputs:**
- Ray endpoints: $P_1 = (x_1, y_1, z_1)$ and $P_2 = (x_2, y_2, z_2)$ [S1, unofficial].
- Voxel grid: 3D array $V$ with dimensions $N_x \times N_y \times N_z$ and uniform spacing $\Delta x, \Delta y, \Delta z$ [G].

**Outputs:**
- Projected value $P$, representing the weighted line integral along the ray segment [S1, unofficial].

**Data Structures:**
- The voxel grid is stored as a 3D array [G]. Coordinates are mapped to grid indices via $i = \lfloor x / \Delta x \rfloor$, etc. [G].

**Steps:**
1. **Determine Principal Direction:** Calculate the absolute differences along each axis: $\Delta X = |x_1 - x_2|$, $\Delta Y = |y_1 - y_2|$, $\Delta Z = |z_1 - z_2|$. Identify the axis with the maximum difference [S1, unofficial].
2. **Select Principal Axis:** Assume without loss of generality that $\Delta X$ is the largest, making the x-axis the principal direction. The other cases are handled symmetrically [S1, unofficial].
3. **Iterate Along Principal Axis:** Determine the range of grid planes perpendicular to the principal axis that the ray intersects [G]. For the x-axis case, iterate through the relevant $(y, z)$ planes [S1, unofficial].
4. **Bilinear Interpolation:** For each intersection point on a $(y, z)$ plane, perform bilinear interpolation using the four surrounding voxel values in that plane [S1, unofficial].
5. **Summation and Weighting:** Sum the interpolated values $V_{plane}$ obtained in step 4 [S1, unofficial]. Weight this sum by the compensation factor to account for the ray length relative to the principal axis step [S1, unofficial]:
   $$ P = \left( \sum V_{plane} \right) \cdot \frac{\sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2 + (z_1 - z_2)^2}}{|x_1 - x_2|} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def joseph_method(x1, y1, z1, x2, y2, z2, grid, dx, dy, dz, nx, ny, nz):
    dx_ray = x2 - x1
    dy_ray = y2 - y1
    dz_ray = z2 - z1
    
    abs_dx = abs(dx_ray)
    abs_dy = abs(dy_ray)
    abs_dz = abs(dz_ray)
    
    # Determine principal axis
    if abs_dx >= abs_dy and abs_dx >= abs_dz:
        principal = 'x'
        len_ray_axis = abs_dx
    elif abs_dy >= abs_dx and abs_dy >= abs_dz:
        principal = 'y'
        len_ray_axis = abs_dy
    else:
        principal = 'z'
        len_ray_axis = abs_dz
        
    ray_length = (dx_ray**2 + dy_ray**2 + dz_ray**2)**0.5
    weight_factor = ray_length / len_ray_axis
    
    sum_interpolations = 0.0
    
    # Iterate over intersected planes perpendicular to principal axis
    if principal == 'x':
        start_idx = int(x1 / dx)
        end_idx = int(x2 / dx)
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx
        for i in range(start_idx, end_idx + 1):
            if abs_dx > 1e-9:
                t = (i * dx - x1) / dx_ray
                y_int = y1 + t * dy_ray
                z_int = z1 + t * dz_ray
            else:
                continue
            sum_interpolations += bilinear_interpolate_2d(grid[i], y_int, z_int, dy, dz, ny, nz)
            
    elif principal == 'y':
        start_idx = int(y1 / dy)
        end_idx = int(y2 / dy)
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx
        for i in range(start_idx, end_idx + 1):
            if abs_dy > 1e-9:
                t = (i * dy - y1) / dy_ray
                x_int = x1 + t * dx_ray
                z_int = z1 + t * dz_ray
            else:
                continue
            sum_interpolations += bilinear_interpolate_2d(grid[:, i], x_int, z_int, dx, dz, nx, nz)
            
    else: # principal == 'z'
        start_idx = int(z1 / dz)
        end_idx = int(z2 / dz)
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx
        for i in range(start_idx, end_idx + 1):
            if abs_dz > 1e-9:
                t = (i * dz - z1) / dz_ray
                x_int = x1 + t * dx_ray
                y_int = y1 + t * dy_ray
            else:
                continue
            sum_interpolations += bilinear_interpolate_2d(grid[:, :, i], x_int, y_int, dx, dy, nx, ny)
                
    return sum_interpolations * weight_factor

def bilinear_interpolate_2d(slice_2d, u, v, du, dv, nu, nv):
    i = int(u / du)
    j = int(v / dv)
    # Clamp indices to valid range for bilinear interpolation
    i = max(0, min(i, nu - 2))
    j = max(0, min(j, nv - 2))
    
    fu = (u / du) - i
    fv = (v / dv) - j
    
    v00 = slice_2d[i][j]
    v10 = slice_2d[i+1][j]
    v01 = slice_2d[i][j+1]
    v11 = slice_2d[i+1][j+1]
    
    top = v00 * (1.0 - fu) + v10 * fu
    bottom = v01 * (1.0 - fu) + v11 * fu
    return top * (1.0 - fv) + bottom * fv
```

**Edge Cases and Pitfalls:**
- If the ray is parallel to a principal axis (e.g., $x_1 = x_2$), the denominator in the weight factor becomes zero. The method must switch the principal axis to the one with the largest non-zero difference [G].
- Precision issues may arise if the ray length is very small or if coordinates are large [G].
- Boundary conditions require clamping grid indices to prevent out-of-bounds access when the ray intersects near the volume edges [G].

## Subtopics

### [Generalized Joseph Projector with Linear Interpolation](22875-generalized-joseph-projector-with-linear-interpolation.md)
The Generalized Joseph Projector with Linear Interpolation (GJPlin) is a branchless, ray-driven forward projection algorithm designed for efficient GPU execution in cone-beam CT reconstruction. It solves the problem of accurately sampling a 3D voxel volume along arbitrary ray directions while maintaining high memory bandwidth efficiency and avoiding the artifacts associated with nearest-neighbor sampling. Unlike Siddon’s DDA, which degenerates to nearest-neighbor sampling when rays align with grid axes, GJPlin uses driving-axis-aligned sampling to ensure an optimal, non-redundant number of samples, combined with 2D bilinear interpolation in the remaining dimensions to model the integrating nature of detector pixels.

## Operating characteristics
- **Accuracy:** Performs similarly to Köhler's method in accuracy, despite using a skewed interpolation kernel [S1, unofficial]. It is superior to Siddon's method in terms of root mean square error of projection values [S1, unofficial].
- **Complexity:** Time complexity is linear with respect to the number of intersected grid planes. Memory complexity is dominated by the storage of the voxel grid [G].
- **Limitations:** Requires the input voxel volume to be of at least double resolution in each dimension compared to the desired reconstruction resolution to achieve optimal results [S1, unofficial].

## Background
Joseph's Method was described by Joseph in 1982 for the two-dimensional case and is easily extended to three dimensions [S1, unofficial]. It is a forward projection method used in computed tomography [S1, unofficial].

## Sources
[S1] 5 Forward Projection through Voxel Volumes, https://www.cvl.isy.liu.se/education/undergraduate/tsbb31/download/TurbellPhDCh5.pdf, fetched 2026-10-25 (unofficial)
