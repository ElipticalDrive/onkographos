# RenderList-based MIP with Preprocessing Tolerance

Also called: Preprocessing Tolerance for MIP

## Overview
RenderList-based MIP with Preprocessing Tolerance is an optimization for Maximum Intensity Projection (MIP) that reduces computational cost by skipping non-contributing voxels during ray traversal [S1, unofficial]. It builds on [MIP Voxel Skipping by Gradient Grouping](14563-mip-voxel-skipping-by-gradient-grouping.md) by introducing a preprocessing phase that uses a tolerance parameter to identify cells where accurate evaluation is unnecessary [S1, unofficial]. This method sets itself apart from standard ray casting and shear/warp projection by maintaining high visual fidelity through trilinear interpolation while significantly reducing the number of cells accessed, particularly in low-gradient areas [S1, unofficial].

## How it works
The method operates in two phases: a preprocessing phase that constructs an optimized data structure (RenderList) and a rendering phase that traverses this structure [S1, unofficial].

### Inputs and Outputs
- **Input**: Volume dataset $V$, camera parameters (view direction, projection), and a preprocessing tolerance parameter $\tau$ [S1, unofficial].
- **Output**: A 2D image where each pixel contains the maximum intensity value along its corresponding ray [S1, unofficial].

### Data Structures
The core data structure is a **RenderList**, which is an array of cells (voxels) that are likely to contribute to the final image [S1, unofficial]. The structure is generated during preprocessing [S1, unofficial].

### Preprocessing Phase
The goal is to filter out cells that do not require accurate evaluation [S1, unofficial].

1.  **Gradient Estimation**: Compute the gradient magnitude for each cell in the volume [G].
2.  **Tolerance Application**: Compare the gradient magnitude against the tolerance parameter $\tau$ [S1, unofficial].
    -   Cells with gradient magnitude $< \tau$ are considered low-gradient [G].
    -   Increasing $\tau$ primarily affects low-gradient areas, which typically do not contain vessel data or high-contrast features [S1, unofficial].
3.  **Cell Removal**: Remove cells that are deemed irrelevant based on the tolerance [S1, unofficial]. This reduces the size of the RenderList [S1, unofficial].
4.  **Second Sweep (Optional)**: A second pass can be performed to eliminate a few additional cells [S1, unofficial]. This step can be omitted to shorten preprocessing time if the gain is negligible [S1, unofficial].

### Rendering Phase
1.  **Ray Traversal**: For each pixel, cast a ray through the RenderList [S1, unofficial].
2.  **Approximation**: For each cell in the RenderList, perform an upper-bound estimation of the maximum intensity within that cell [S1, unofficial]. This is typically a fast approximation (e.g., using the cell's corner values or a bounding box estimate) [G].
3.  **Exact Evaluation**: If the approximation suggests the cell might contain a value higher than the current maximum, perform a more accurate evaluation using trilinear interpolation to find the true maximum within the cell [S1, unofficial].
4.  **Update Maximum**: Update the global maximum for the ray if the new value is higher [S1, unofficial].
5.  **Write Result**: Write the final maximum to the pixel buffer if it exceeds the background value [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_gradient_magnitude(volume, x, y, z):
    """
    Computes gradient magnitude at a voxel using central differences.
    [G] Standard implementation for gradient estimation.
    """
    gx = volume[x+1, y, z] - volume[x-1, y, z] if 0 < x < len(volume)-1 else 0
    gy = volume[x, y+1, z] - volume[x, y-1, z] if 0 < y < len(volume[0])-1 else 0
    gz = volume[x, y, z+1] - volume[x, y, z-1] if 0 < z < len(volume[0][0])-1 else 0
    return math.sqrt(gx**2 + gy**2 + gz**2)

def get_cell_corners(cell):
    """
    Returns the 8 corner indices of a voxel cell.
    [G] Standard voxel corner enumeration.
    """
    x, y, z = cell
    return [
        (x, y, z), (x+1, y, z), (x, y+1, z), (x+1, y+1, z),
        (x, y, z+1), (x+1, y, z+1), (x, y+1, z+1), (x+1, y+1, z+1)
    ]

def estimate_cell_max(volume, cell):
    """
    Estimates the maximum value in a cell using a fast approximation.
    [G] Typically the maximum of the 8 corner values.
    """
    corners = get_cell_corners(cell)
    return max(volume[c[0], c[1], c[2]] for c in corners)

def evaluate_cell_max_trilinear(volume, cell, ray_origin, ray_direction):
    """
    Evaluates the maximum value in a cell using trilinear interpolation.
    [G] Standard ray-cell intersection followed by trilinear sampling along the segment.
    """
    # [G] Implementation details for exact trilinear max evaluation are not provided in sources.
    # Standard approach: solve for t_min, t_max of ray-cell intersection,
    # sample along the segment, interpolate values, and return the maximum.
    pass

def preprocess_volume(volume, tolerance):
    """
    Preprocesses the volume to create a RenderList.
    volume: 3D array of voxel values.
    tolerance: float, threshold for gradient magnitude.
    Returns: list of cell indices to include in the RenderList.
    """
    render_list = []
    for z in range(len(volume[0][0])):
        for y in range(len(volume[0])):
            for x in range(len(volume)):
                grad_mag = compute_gradient_magnitude(volume, x, y, z)
                if grad_mag >= tolerance:
                    render_list.append((x, y, z))
    # [G] Second sweep implementation details are not provided in sources.
    return render_list

def render_mip(render_list, camera, volume, background_value):
    """
    Renders MIP using the RenderList.
    render_list: list of cell indices.
    camera: object with ray generation method.
    volume: 3D array of voxel values.
    background_value: float, value for non-contributing pixels.
    Returns: 2D image array.
    """
    height, width = camera.image_dimensions
    image = [[background_value for _ in range(width)] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            ray_origin, ray_direction = camera.generate_ray(x, y)
            current_max = background_value
            for cell in render_list:
                approx_max = estimate_cell_max(volume, cell)
                if approx_max > current_max:
                    exact_max = evaluate_cell_max_trilinear(volume, cell, ray_origin, ray_direction)
                    if exact_max > current_max:
                        current_max = exact_max
            if current_max > background_value:
                image[y][x] = current_max
    return image
```

### Parameters
- **Tolerance ($\tau$)**: Controls the trade-off between approximation and accuracy [S1, unofficial]. Increasing $\tau$ causes deviations to appear mainly within areas containing low-valued noise [S1, unofficial]. No specific typical value is given in the sources [S1, unofficial].

### Edge Cases and Pitfalls
- **Low-Gradient Areas**: Increasing tolerance may lead to inaccuracies in regions with low-valued noise, as these areas are primarily affected by the approximation [S1, unofficial].
- **Second Sweep Omission**: Omitting the second sweep may leave a few additional cells in the RenderList, potentially increasing rendering time slightly but reducing preprocessing time [S1, unofficial].
- **Precision**: The method relies on accurate gradient estimation and interpolation [G]. Precision issues may arise in very small or thin structures if the tolerance is too high [G].

## Operating characteristics
- **Time Complexity**: Preprocessing time depends on the volume size and the number of cells removed [G]. Rendering time is proportional to the number of cells in the RenderList and the number of exact evaluations required [G].
- **Memory Complexity**: The RenderList size is proportional to the number of cells retained after preprocessing [G].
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
This method was developed as part of research on real-time volume visualization on low-end hardware [S1, unofficial]. It is described in the dissertation "Real-Time Volume Visualization on Low-End Hardware" [S1, unofficial]. The approach leverages the view-dependence of the contour intensity term and builds on earlier work in MIP voxel skipping [S1, unofficial].

## Sources
[S1] Real-Time Volume Visualization on Low-End Hardware, https://doi.org/10.2312/diss.20018143, fetched 2026-10-26 (unofficial)
