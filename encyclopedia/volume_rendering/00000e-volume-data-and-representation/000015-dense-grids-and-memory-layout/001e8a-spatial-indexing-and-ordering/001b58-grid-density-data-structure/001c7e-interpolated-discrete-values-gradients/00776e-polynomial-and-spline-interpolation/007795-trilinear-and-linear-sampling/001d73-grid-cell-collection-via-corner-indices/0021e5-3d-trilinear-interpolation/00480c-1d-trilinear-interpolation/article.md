# 1D Trilinear Interpolation
Also called: 1D Linear Interpolation, Linear Interpolation Voxel, Trilinear Interpolation (1D Slice)

## Overview
1D Trilinear Interpolation estimates the scalar value of a volume dataset at an arbitrary non-integer position along a single axis (typically the depth or $z$-axis) by linearly interpolating between the values of the two nearest integer grid points along that axis [S1, unofficial]. It serves as the final step in the sequential axis-by-axis decomposition of 3D Trilinear Interpolation, or as a standalone sampling operation when the position is constrained to a single dimension [S1, S2, unofficial]. Unlike full 3D trilinear interpolation, which requires eight corner samples, this method requires only two, making it computationally lighter but limited to 1D variation [S1, unofficial].

## How it works
### Inputs and Outputs
- **Input**: A 3D volume grid $V$ with dimensions $W \times H \times D$, voxel spacing $(d_x, d_y, d_z)$, and a query position $(x, y, z)$.
- **Output**: A single scalar value $V(z)$ representing the interpolated intensity at the query position [S1, S2, unofficial].

### Data Structures
- **Volume Grid ($V$)**: A dense array or texture storing scalar values. Access is performed via integer indices $(i, j, k)$ corresponding to $(x, y, z)$ coordinates [S1, S2, unofficial].
- **Voxel Spacing**: Constants $d_x, d_y, d_z$ defining the physical distance between grid points along each axis [S2, unofficial].

### Steps
1. **Calculate Integer Bounds**: Determine the floor and ceiling of the query coordinate along the interpolation axis (here, $z$).
   $$z_1 = \lfloor z \rfloor$$
   $$z_2 = \lceil z \rceil$$
   [S1, unofficial]

2. **Fetch Corner Values**: Retrieve the scalar values from the volume grid at the two bounding integer positions. The $x$ and $y$ coordinates are held constant at their integer indices $i$ and $j$ (derived from the query position or fixed for a slice) [S1, S2, unofficial].
   $$V_1 = V(i, j, z_1)$$
   $$V_2 = V(i, j, z_2)$$
   [S1, unofficial]

3. **Compute Interpolation Coefficient**: Calculate the relative distance $c_z$ of the query position $z$ from the lower bound $z_1$. If the grid spacing $d_z$ is uniform and normalized to 1, $c_z = z - z_1$. Generally:
   $$c_z = \frac{z - z_1 \cdot d_z}{d_z}$$
   Note: $0 \le c_z < 1$ [S2, unofficial].

4. **Linear Interpolation**: Compute the final value using the weighted average of $V_1$ and $V_2$:
   $$V(z) = V_1 \cdot (1 - c_z) + V_2 \cdot c_z$$
   Alternatively expressed as:
   $$V(z) = V_1 + (V_2 - V_1) \times c_z$$
   [S1, S2, unofficial]

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interpolate_1d_trilinear(volume, x_idx, y_idx, z_query, dz):
    """
    Interpolates a volume value at a specific z-query position.
    
    Args:
        volume: 3D array or grid object supporting getVoxel(i, j, k).
        x_idx: Integer x-coordinate index.
        y_idx: Integer y-coordinate index.
        z_query: Float z-coordinate position to sample.
        dz: Voxel spacing in the z-direction.
        
    Returns:
        Interpolated scalar value.
    """
    # Step 1: Calculate integer bounds
    z1 = floor(z_query)
    z2 = ceil(z_query)
    
    # Step 2: Fetch corner values
    # Note: In a full 3D context, x_idx and y_idx would be floor(x_query) and floor(y_query).
    # Here they are provided as inputs for the 1D slice context.
    v1 = volume.get_voxel(x_idx, y_idx, z1)
    v2 = volume.get_voxel(x_idx, y_idx, z2)
    
    # Step 3: Compute coefficient
    # c_z is the relative distance from z1 to z_query within the voxel
    c_z = (z_query - z1 * dz) / dz
    
    # Step 4: Linear interpolation
    result = v1 * (1.0 - c_z) + v2 * c_z
    
    return result
```
[G] The `floor` and `ceil` functions return integers. If $z_{query}$ is exactly an integer, $z_1 = z_2$, and the result is simply $V_1$. The coefficient $c_z$ will be 0.0.

### Parameters
- **$d_z$**: Voxel spacing in the z-axis direction. If the grid is normalized to unit spacing, $d_z = 1$ [S2, unofficial].
- **Typical Values**: $d_z$ is determined by the input dataset resolution (e.g., DICOM slice thickness) [S2, unofficial].

### Edge Cases and Pitfalls
- **Boundary Conditions**: If $z_{query}$ falls outside the grid bounds $[0, D-1]$, the fetch operation may fail or return undefined values. Clamping or boundary sampling modes (e.g., clamp-to-edge) must be handled by the `get_voxel` implementation [S1, unofficial].
- **Precision**: Floating-point errors in $z_{query}$ can lead to incorrect integer bounds if $z_{query}$ is very close to an integer boundary. Using `floor` and `ceil` directly on the float is standard, but care should be taken with negative coordinates if the grid indexing does not support them [S1, unofficial].
- **Axis Order Independence**: While this is a 1D operation, it is part of the 3D trilinear pipeline. The final result of 3D trilinear interpolation is independent of the order in which axes are interpolated (x, then y, then z is equivalent to z, then y, then x) [S2, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per sample. Requires two memory fetches and one arithmetic interpolation [S1, unofficial].
- **Memory Complexity**: $O(1)$ auxiliary space. No additional data structures are required beyond the volume grid itself [S1, unofficial].
- **Strengths**: Extremely fast; minimal memory bandwidth usage compared to 3D trilinear (2 fetches vs 8) [S1, unofficial].
- **Limitations**: Only accurate for variations along the single interpolated axis. If the query point varies in $x$ or $y$, this method alone is insufficient; it must be combined with interpolation in those axes to form full 3D trilinear interpolation [S1, S2, unofficial].
- **When to Use**: When sampling along a ray where only the depth ($z$) component is varying, or as a sub-step in 3D trilinear interpolation [S1, unofficial].

## Background
1D linear interpolation is a fundamental technique in computer graphics and scientific visualization. In the context of volume rendering, it is specifically applied to sample voxel data at arbitrary positions along the viewing ray or grid axes. The method is described in educational resources on volume rendering implementations, such as the `volume-rendering` repository by Josh Codd, where it is used to assess values between grid points [S1, unofficial]. It is also detailed in academic theses on isosurface detection, such as "Detection of Isosurfaces in Volumetric Data," which outlines the sequential axis-by-axis interpolation process for 3D grids [S2, unofficial].

## Sources
[S1] joshcodd/volume-rendering, https://github.com/joshcodd/volume-rendering, fetched 2026-10-26 (unofficial)
[S2] Detection of Isosurfaces in Volumetric Data, https://is.muni.cz/th/pzq6e, fetched 2026-12-26 (unofficial)
