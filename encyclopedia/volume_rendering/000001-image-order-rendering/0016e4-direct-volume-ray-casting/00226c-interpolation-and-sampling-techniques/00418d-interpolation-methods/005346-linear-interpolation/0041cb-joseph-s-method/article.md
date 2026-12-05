# Joseph's Method
Also called: Joseph forward projection
## Overview
Joseph's Method is a forward projection algorithm for computing line integrals through a discrete voxel volume, primarily used in computed tomography (CT) reconstruction [S1, unofficial]. It solves the problem of accurately sampling a 3D volume along arbitrary ray directions while avoiding artifacts associated with nearest-neighbor sampling [S1, unofficial]. It performs similarly to Köhler's method in accuracy, despite using a skewed interpolation kernel compared to Köhler's tri-linear kernel [S1, unofficial].
## How it works
**Inputs and Outputs:**
- Input: Ray segment defined by endpoints $\mathbf{p}_1 = (x_1, y_1, z_1)$ and $\mathbf{p}_2 = (x_2, y_2, z_2)$ in voxel coordinates [S1, unofficial].
- Input: 3D voxel grid $V$ with dimensions $D_x \times D_y \times D_z$ [S1, unofficial].
- Output: Approximated line integral value along the ray segment [S1, unofficial].

**Data Structures:**
- The voxel grid $V$ is accessed via integer indices $(i, j, k)$ corresponding to $(x, y, z)$ coordinates [G].

**Steps:**
1. **Determine Principal Direction:** Calculate the absolute differences along each axis: $\Delta x = |x_1 - x_2|$, $\Delta y = |y_1 - y_2|$, $\Delta z = |z_1 - z_2|$ [S1, unofficial]. Identify the axis with the maximum difference [S1, unofficial].
2. **Assume Principal Axis:** Assume without loss of generality that $\Delta x$ is the largest, making $x$ the principal direction; the other cases ($\Delta y$ or $\Delta z$ largest) are handled symmetrically [S1, unofficial].
3. **Iterate Along Principal Axis:** Iterate through each $(y,z)$-plane intersected by the ray along the principal axis [S1, unofficial]. For each integer plane index $i$, compute the corresponding ray coordinates $(y_i, z_i)$ [S1, unofficial].
4. **Bilinear Interpolation:** For each slice $i$, perform bilinear interpolation on the four surrounding voxels in the $(y,z)$ plane at $(y_i, z_i)$ [S1, unofficial].
5. **Sum Interpolated Values:** Sum the results of the bilinear interpolations for all traversed planes [S1, unofficial].
6. **Apply Compensation Factor:** Multiply the sum by a compensation factor to account for the longer traversal path of rays deviating from the principal direction [S1, unofficial]. The factor is:
   $$ C = \frac{\sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2 + (z_1 - z_2)^2}}{|x_1 - x_2|} $$
   The final result is $C \times \sum_{i} \text{BilinearInterp}(i)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def joseph_method(V, dims, p1, p2):
    """
    Joseph's forward projection method.
    V: 3D array of voxel values.
    dims: Tuple (Dx, Dy, Dz) of grid dimensions.
    p1: Tuple (x1, y1, z1) start point in voxel coordinates.
    p2: Tuple (x2, y2, z2) end point in voxel coordinates.
    """
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    dz = abs(z2 - z1)
    
    # Determine principal axis and denominator for compensation factor
    if dx >= dy and dx >= dz:
        principal = 'x'
        denom = dx
    elif dy >= dx and dy >= dz:
        principal = 'y'
        denom = dy
    else:
        principal = 'z'
        denom = dz
        
    # Calculate compensation factor
    ray_length = math.sqrt((x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2)
    compensation = ray_length / denom if denom > 0 else 0.0
    
    total_sum = 0.0
    
    if principal == 'x':
        start, end = (x1, x2) if x1 < x2 else (x2, x1)
        for i in range(math.floor(start), math.ceil(end) + 1):
            t = (i - x1) / (x2 - x1) if x2 != x1 else 0.0
            y_i = y1 + t * (y2 - y1)
            z_i = z1 + t * (z2 - z1)
            total_sum += _bilinear_interpolate(V, dims, i, y_i, z_i)
            
    elif principal == 'y':
        start, end = (y1, y2) if y1 < y2 else (y2, y1)
        for j in range(math.floor(start), math.ceil(end) + 1):
            t = (j - y1) / (y2 - y1) if y2 != y1 else 0.0
            x_j = x1 + t * (x2 - x1)
            z_j = z1 + t * (z2 - z1)
            total_sum += _bilinear_interpolate(V, dims, x_j, j, z_j)
            
    else: # principal == 'z'
        start, end = (z1, z2) if z1 < z2 else (z2, z1)
        for k in range(math.floor(start), math.ceil(end) + 1):
            t = (k - z1) / (z2 - z1) if z2 != z1 else 0.0
            x_k = x1 + t * (x2 - x1)
            y_k = y1 + t * (y2 - y1)
            total_sum += _bilinear_interpolate(V, dims, x_k, y_k, k)
            
    return compensation * total_sum

def _bilinear_interpolate(V, dims, x, y, z):
    """
    Performs bilinear interpolation on the plane perpendicular to the principal axis.
    x, y, z are continuous coordinates. One of them is the principal axis index.
    """
    # Clamp coordinates to valid range [G]
    x = max(0, min(x, dims[0] - 1))
    y = max(0, min(y, dims[1] - 1))
    z = max(0, min(z, dims[2] - 1))
    
    # Determine integer and fractional parts for the non-principal axes
    iy = int(y)
    iz = int(z)
    fy = y - iy
    fz = z - iz
    
    # Clamp indices [G]
    iy0, iy1 = max(0, min(iy, dims[1]-1)), max(0, min(iy+1, dims[1]-1))
    iz0, iz1 = max(0, min(iz, dims[2]-1)), max(0, min(iz+1, dims[2]-1))
    
    # Get values
    v00 = V[int(x), iy0, iz0]
    v10 = V[int(x), iy1, iz0]
    v01 = V[int(x), iy0, iz1]
    v11 = V[int(x), iy1, iz1]
    
    # Interpolate
    v0 = v00 * (1 - fy) + v10 * fy
    v1 = v01 * (1 - fy) + v11 * fy
    return v0 * (1 - fz) + v1 * fz
```

**Parameters:**
- None explicitly defined beyond the ray endpoints and grid dimensions [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Degenerate Rays:** If the ray is a single point ($\Delta x = \Delta y = \Delta z = 0$), the denominator in the compensation factor becomes zero; the method returns zero or requires a fallback [G].
- **Boundary Conditions:** Indices must be clamped to the valid range of the voxel grid to prevent out-of-bounds access [G].

## Subtopics

### [Generalized Joseph Projector with Linear Interpolation](22875-generalized-joseph-projector-with-linear-interpolation.md)
A branchless, ray-driven forward projection algorithm designed for efficient GPU execution in cone-beam CT reconstruction. It sets itself apart by using driving-axis-aligned sampling combined with 2D bilinear interpolation to model detector pixel integration, avoiding nearest-neighbor artifacts. Choose it when high memory bandwidth efficiency and accurate sampling along arbitrary ray directions are required.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of voxels traversed by the ray [G].
- **Memory Complexity:** Constant, $O(1)$ auxiliary space, assuming the voxel grid is provided [G].
- **Measured Performance:** Performs similarly to Köhler's method in accuracy [S1, unofficial].
- **Strengths:** Avoids nearest-neighbor artifacts [S1, unofficial].
- **Limitations:** Skewed interpolation kernel compared to tri-linear methods [S1, unofficial].
- **When to Use:** Not specified in the sources.
- **When Not to Use:** Not specified in the sources.

## Background
Joseph's Method was described by Joseph in 1982 for the two-dimensional case and is easily extended to three dimensions [S1, unofficial]. It is a forward projection method used in computed tomography (CT) reconstruction [S1, unofficial].

## Sources
[S1] 5 Forward Projection through Voxel Volumes, https://www.cvl.isy.liu.se/education/undergraduate/tsbb31/download/TurbellPhDCh5.pdf, fetched 2026-10-25 (unofficial)
