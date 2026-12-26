# RenderList-based MIP with Preprocessing Tolerance

Also called: Preprocessing Tolerance for MIP

## Overview
RenderList-based MIP with Preprocessing Tolerance is an optimization for Maximum Intensity Projection (MIP) that reduces computational cost by skipping non-contributing cells during ray traversal [S1, unofficial]. It builds on [MIP Voxel Skipping by Gradient Grouping](14563-mip-voxel-skipping-by-gradient-grouping.md) by introducing a preprocessing phase that uses a tolerance parameter to identify cells where accurate evaluation is unnecessary [S1, unofficial]. The method is compared against ray casting with trilinear interpolation, ray casting with nearest neighbor interpolation, and shear/warp projection with nearest-neighbor interpolation [S1, unofficial].

## How it works
### Inputs and Outputs
- **Input**: Volume dataset, camera parameters (view direction, projection), and a preprocessing tolerance parameter $\tau$ [S1, unofficial].
- **Output**: A 2D MIP image [S1, unofficial].

### Data Structures
The core data structure is a **RenderList** (cell array). Traversal uses strictly linear access to the cell array and cell skipping [S1, unofficial].

### Preprocessing Phase
The preprocessing phase uses a tolerance parameter to determine which cells require accurate evaluation [S1, unofficial]. Increasing this tolerance mainly affects low-gradient areas, which usually do not contain vessel data [S1, unofficial]. The second sweep of the preprocessing can be optionally omitted if it eliminates only a few additional cells, in order to shorten the preprocessing time [S1, unofficial].

### Rendering Phase
1. **Ray Traversal**: For each pixel, cast a ray through the RenderList [S1, unofficial].
2. **Approximation**: For each cell in the RenderList, perform an upper-bound estimation for ray-cell intersections [S1, unofficial].
3. **Exact Evaluation**: If the approximation indicates that a more accurate evaluation is needed, perform trilinear interpolation to evaluate the maximum within the cell [S1, unofficial].
4. **Update Maximum**: Update the global maximum for the ray if the new value is higher [G].
5. **Write Result**: Write the final maximum to the pixel buffer [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_gradient_magnitude(volume, x, y, z):
    """Computes gradient magnitude at a voxel using central differences. [G]"""
    gx = volume[x+1, y, z] - volume[x-1, y, z] if 0 < x < len(volume)-1 else 0
    gy = volume[x, y+1, z] - volume[x, y-1, z] if 0 < y < len(volume[0])-1 else 0
    gz = volume[x, y, z+1] - volume[x, y, z-1] if 0 < z < len(volume[0][0])-1 else 0
    return math.sqrt(gx**2 + gy**2 + gz**2)

def estimate_cell_max(volume, cell):
    """Estimates the maximum value in a cell using corner values. [G]"""
    x, y, z = cell
    return max(
        volume[x+dx, y+dy, z+dz]
        for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)
    )

def evaluate_cell_max_trilinear(volume, cell, t_min, t_max):
    """Evaluates the maximum value in a cell using trilinear interpolation along a ray segment. [G]"""
    # [G] Standard implementation: sample along the segment between t_min and t_max,
    # perform trilinear interpolation at each sample, and return the maximum.
    # Placeholder for exact interpolation logic not provided in sources.
    pass

def preprocess_volume(volume, tolerance):
    """Preprocesses the volume to create a RenderList. [G]"""
    render_list = []
    for z in range(len(volume[0][0])):
        for y in range(len(volume[0])):
            for x in range(len(volume)):
                if compute_gradient_magnitude(volume, x, y, z) >= tolerance:
                    render_list.append((x, y, z))
    # [G] Second sweep implementation details are not provided in sources.
    return render_list

def render_mip(render_list, camera, volume, background_value):
    """Renders MIP using the RenderList. [G]"""
    height, width = camera.image_dimensions
    image = [[background_value for _ in range(width)] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            ray_origin, ray_direction = camera.generate_ray(x, y)
            current_max = background_value
            for cell in render_list:
                approx_max = estimate_cell_max(volume, cell)
                if approx_max > current_max:
                    # [G] Standard ray-cell intersection to find t_min, t_max
                    t_min, t_max = 0.0, 1.0 
                    exact_max = evaluate_cell_max_trilinear(volume, cell, t_min, t_max)
                    if exact_max > current_max:
                        current_max = exact_max
            if current_max > background_value:
                image[y][x] = current_max
    return image
```

### Parameters
- **Tolerance ($\tau$)**: Controls the trade-off between approximation and accuracy [S1, unofficial]. Increasing it causes deviations to appear mainly within areas containing low-valued noise [S1, unofficial]. Typical value: Not given in the sources.

### Edge Cases and Pitfalls
- **Low-Gradient Areas**: Increasing tolerance may lead to inaccuracies in regions with low-valued noise, as these areas are primarily affected by the approximation [S1, unofficial].
- **Second Sweep Omission**: Omitting the second sweep may leave a few additional cells in the RenderList, potentially increasing rendering time slightly but reducing preprocessing time [S1, unofficial].
- **Precision**: Not given in the sources.

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**:
    - Hand dataset ($465^2$): 2.5% of cells accessed, 1518k approximations, 26% of approximations required exact evaluation, pixel set count 1.65 [S1, unofficial].
    - Hand dataset ($512^2$): 4.1% of cells accessed, 2439k approximations, 27% of approximations required exact evaluation, pixel set count 1.5 [S1, unofficial].
    - Kidney dataset ($465^2$): 3.2% of cells accessed, 1077k approximations, 29% of approximations required exact evaluation, pixel set count 1.46 [S1, unofficial].
    - Hardware: PIII/750 PC [S1, unofficial].
- **Strengths**: Significant reduction in the number of cells accessed compared to full volume traversal [S1, unofficial]. Maintains high visual quality through trilinear interpolation [S1, unofficial].
- **Limitations**: Accuracy may suffer in low-gradient areas if tolerance is set too high [S1, unofficial]. Preprocessing adds an initial cost [G].
- **When to Use**: Suitable for real-time MIP visualization on low-end hardware where performance is critical and some approximation in low-contrast areas is acceptable [S1, unofficial].
- **When Not to Use**: Not suitable for applications requiring high accuracy in low-gradient regions or when preprocessing time is prohibitive [G].

## Background
Described in the dissertation "Real-Time Volume Visualization on Low-End Hardware" [S1, unofficial].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
