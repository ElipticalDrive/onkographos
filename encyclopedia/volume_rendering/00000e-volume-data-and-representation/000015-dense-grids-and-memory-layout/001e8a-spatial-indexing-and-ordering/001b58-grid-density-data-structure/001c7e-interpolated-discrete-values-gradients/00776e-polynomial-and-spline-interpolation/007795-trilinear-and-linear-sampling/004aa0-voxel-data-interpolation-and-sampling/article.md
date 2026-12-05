# Voxel Data Interpolation and Sampling

Also called: Sample Grid, Sample Grid Index, Trilinear Volume Interpolation, Voxel Trilinear Interpolation, getNextIntersectColor, getNextIntersectionGradient, getNextIntersectionScalar

## Overview
This method retrieves scalar values, gradients, and transformed colors at arbitrary 3D positions within a dense volume grid, supporting different interpolation and transfer function modes [S1, unofficial]. It is implemented as the `Sample Grid` node for interpolated evaluation and the `Sample Grid Index` node for low-level access at integer coordinates [S2, unofficial]. The core sampling logic uses trilinear interpolation across the eight nearest voxel corners [S4, unofficial].

## How it works
**Inputs:**
*   `pos`: A 3D position vector $(x, y, z)$ in voxel coordinates [S4, unofficial]. (If normalized $[0, 1]$ coordinates are used, they must be multiplied by the grid dimensions first).
*   `Width`, `Height`, `Depth`: The integer dimensions of the volume grid [S4, unofficial].
*   `INTER_MODE`: Integer flag controlling interpolation type (1 for trilinear, 2 for nearest neighbor) [S1, unofficial].
*   `TRN_MODE`: Integer flag controlling transfer function input preparation (1 for scalar-only, 2 for scalar + gradient magnitude) [S1, unofficial].

**Outputs:**
*   Interpolated scalar value.
*   Interpolated gradient vector.
*   Transfer function input tuple.

**Data Structures:**
The volume data is stored in two vectors [S1, unofficial]:
1.  `scalars`: `vector<float>` storing the voxel values.
2.  `gradients`: `vector<glm::vec3>` storing the gradient vectors for each voxel.

The index for a voxel at integer coordinates $(x, y, z)$ is calculated using row-major ordering [S1, unofficial]:
$$ \text{index}(x, y, z) = x + (y \cdot \text{Width}) + (z \cdot \text{Width} \cdot \text{Height}) $$

**Algorithm Steps:**

1.  **Coordinate Mapping:** Assign the input position components directly to grid coordinates [S4, unofficial].
    $$ X = \text{pos}.x, \quad Y = \text{pos}.y, \quad Z = \text{pos}.z $$
    [S4, unofficial]

2.  **Corner Identification:** Determine the integer indices of the voxel containing the point and the next voxel indices [S4, unofficial].
    $$ iX = \lfloor X \rfloor, \quad iY = \lfloor Y \rfloor, \quad iZ = \lfloor Z \rfloor $$
    $$ iX_n = iX + 1, \quad iY_n = iY + 1, \quad iZ_n = iZ + 1 $$
    [S4, unofficial]

3.  **Fractional Distance Calculation:** Compute the interpolation weights (distances from the lower corner) [S4, unofficial].
    $$ XD = X - iX $$
    $$ YD = Y - iY $$
    $$ ZD = Z - iZ $$
    [S4, unofficial]

4.  **Boundary Check:** If any integer coordinate $(iX, iY, iZ)$ is outside the valid grid bounds $[0, \text{Width}-1] \times [0, \text{Height}-1] \times [0, \text{Depth}-1]$, return a default value (e.g., $(0,0,0,0)$ for color) [S1, unofficial].

5.  **Interpolation:**
    *   **Nearest Neighbor (`INTER_MODE == 2`):** Return the value at $(iX, iY, iZ)$ directly [S1, unofficial].
    *   **Trilinear Interpolation (`INTER_MODE == 1`):** Perform linear interpolation along the Z, Y, and X axes [S4, unofficial].
        1.  Interpolate along Z for the bottom face (Y, Z fixed at $iY, iZ$):
            $$ LL = \text{lerp}(\text{Volume}[iX, iY, iZ], \text{Volume}[iX, iY, iZ_n], ZD) $$
            $$ LR = \text{lerp}(\text{Volume}[iX_n, iY, iZ], \text{Volume}[iX_n, iY, iZ_n], ZD) $$
        2.  Interpolate along Z for the top face (Y fixed at $iY_n$):
            $$ UL = \text{lerp}(\text{Volume}[iX, iY_n, iZ], \text{Volume}[iX, iY_n, iZ_n], ZD) $$
            $$ UR = \text{lerp}(\text{Volume}[iX_n, iY_n, iZ], \text{Volume}[iX_n, iY_n, iZ_n], ZD) $$
        3.  Interpolate along Y using the Z-interpolated values:
            $$ L = \text{lerp}(LL, UL, YD) $$
            $$ R = \text{lerp}(LR, UR, YD) $$
        4.  Interpolate along X using the Y-interpolated values:
            $$ \text{Result} = \text{lerp}(L, R, XD) $$
        [S4, unofficial]

6.  **Transfer Function Preparation (`TRN_MODE`):**
    *   If `TRN_MODE == 1`: Pass the interpolated scalar value twice to the transfer function transformer [S1, unofficial].
    *   If `TRN_MODE == 2`:
        1.  Retrieve the interpolated gradient vector $\vec{g}$ at the sample position.
        2.  Compute the gradient magnitude: $m = \|\vec{g}\|$.
        3.  Clamp the magnitude to $[0, 1]$.
        4.  Scale by 256: $m' = m \cdot 256$.
        5.  Pass the scalar value and $m'$ to the transfer function transformer [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_voxel(pos, width, height, depth, scalars, gradients, inter_mode, trn_mode):
    # 1. Coordinate Mapping (expects voxel coordinates)
    X = pos.x
    Y = pos.y
    Z = pos.z

    # 2. Corner Identification
    iX = int(X) if X >= 0 else int(X) - 1  # floor for negative numbers
    iY = int(Y) if Y >= 0 else int(Y) - 1
    iZ = int(Z) if Z >= 0 else int(Z) - 1
    
    iXn = iX + 1
    iYn = iY + 1
    iZn = iZ + 1

    # 3. Fractional Distances
    XD = X - iX
    YD = Y - iY
    ZD = Z - iZ

    # 4. Boundary Check
    if not (0 <= iX < width and 0 <= iY < height and 0 <= iZ < depth):
        return (0.0, (0.0, 0.0, 0.0), (0.0, 0.0))

    # Helper to get scalar value with boundary check
    def get_scalar(ix, iy, iz):
        if not (0 <= ix < width and 0 <= iy < height and 0 <= iz < depth):
            return 0.0
        idx = ix + (iy * width) + (iz * width * height)
        return scalars[idx]

    # Helper to get gradient vector with boundary check
    def get_gradient(ix, iy, iz):
        if not (0 <= ix < width and 0 <= iy < height and 0 <= iz < depth):
            return (0.0, 0.0, 0.0)
        idx = ix + (iy * width) + (iz * width * height)
        return gradients[idx]

    # 5. Interpolation
    if inter_mode == 2: # Nearest Neighbor
        scalar_val = get_scalar(iX, iY, iZ)
        grad_val = get_gradient(iX, iY, iZ)
    else: # Trilinear Interpolation
        # Z-axis interpolation for bottom face
        LL = lerp(get_scalar(iX, iY, iZ), get_scalar(iX, iY, iZn), ZD)
        LR = lerp(get_scalar(iXn, iY, iZ), get_scalar(iXn, iY, iZn), ZD)
        
        # Z-axis interpolation for top face
        UL = lerp(get_scalar(iX, iYn, iZ), get_scalar(iX, iYn, iZn), ZD)
        UR = lerp(get_scalar(iXn, iYn, iZ), get_scalar(iXn, iYn, iZn), ZD)
        
        # Y-axis interpolation
        L = lerp(LL, UL, YD)
        R = lerp(LR, UR, YD)
        
        # X-axis interpolation
        scalar_val = lerp(L, R, XD)
        
        # Gradient interpolation (same trilinear logic)
        gLL = lerp(get_gradient(iX, iY, iZ), get_gradient(iX, iY, iZn), ZD)
        gLR = lerp(get_gradient(iXn, iY, iZ), get_gradient(iXn, iY, iZn), ZD)
        gUL = lerp(get_gradient(iX, iYn, iZ), get_gradient(iX, iYn, iZn), ZD)
        gUR = lerp(get_gradient(iXn, iYn, iZ), get_gradient(iXn, iYn, iZn), ZD)
        gL = lerp(gLL, gUL, YD)
        gR = lerp(gLR, gUR, YD)
        grad_val = lerp(gL, gR, XD)

    # 6. Transfer Function Preparation
    if trn_mode == 1:
        tf_input = (scalar_val, scalar_val)
    elif trn_mode == 2:
        mag = (grad_val[0]**2 + grad_val[1]**2 + grad_val[2]**2)**0.5
        mag = max(0.0, min(1.0, mag))
        mag_scaled = mag * 256.0
        tf_input = (scalar_val, mag_scaled)
    else:
        tf_input = (scalar_val, 0.0)

    # Return interpolated values and TF inputs; actual TF evaluation is external [G]
    return scalar_val, grad_val, tf_input

def lerp(a, b, t):
    return a + t * (b - a)
```

## Subtopics

### [VTK Image Interpolation](18492-vtk-image-interpolation.md)
VTK Image Interpolation is a family of classes in the Visualization Toolkit (VTK) library used to resample volume data into an isotropic grid by retrieving scalar values at arbitrary 3D positions. It distinguishes itself from sibling methods by providing specific implementations for standard polynomial interpolation (`vtkImageInterpolator`) and windowed sinc approximation (`vtkImageSincInterpolator`), allowing users to balance computational cost against spectral fidelity during volume resampling.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample, as it involves a fixed number of arithmetic operations and memory accesses (8 neighbors for trilinear) [G].
*   **Memory Complexity:** $O(N)$ where $N$ is the number of voxels, for storing the scalar and gradient arrays [G].
*   **Performance:** The method is computationally lightweight, making it suitable for real-time ray casting if the transfer function evaluation is also optimized [G].
*   **Strengths:** Simple to implement, fast, provides smooth results with trilinear interpolation [G].
*   **Limitations:** Aliasing artifacts may occur at low resolutions [G]. Gradient computation requires additional memory and preprocessing [G]. Boundary conditions must be handled explicitly to avoid out-of-bounds memory access [G].
*   **When to use:** Real-time volume rendering, field evaluation in geometry nodes [S2, unofficial], when computational efficiency is prioritized over high-frequency detail preservation [G].
*   **When not to use:** When high spectral fidelity is required (consider [VTK Image Interpolation](18492-vtk-image-interpolation.md) with sinc interpolation) or when dealing with extremely large volumes where cache locality becomes a bottleneck [G].

## Background
The method originates from standard computer graphics techniques for volume rendering, specifically ray casting through dense voxel grids [G]. The specific implementation details are derived from academic projects and open-source repositories such as the CSE-333 Computer Graphics course materials [S1, unofficial]. The concept of sampling grids via position inputs is also prevalent in modern procedural geometry systems like Blender's Geometry Nodes [S2, unofficial]. The use of trilinear interpolation for volume data is a well-established practice in scientific visualization, as seen in libraries like VTK [S3, unofficial].

## Sources
[S1] CSE-333-Computer-Graphics-2020/VolumeRayCasting, https://github.com/CSE-333-Computer-Graphics-2020/VolumeRayCasting, fetched 2026-10-26 (unofficial)
[S2] Volume Grids in Geometry Nodes — Blender Developers Blog, https://code.blender.org/2025/10/volume-grids-in-geometry-nodes/, fetched 2026-10-27 (unofficial)
[S3] GhadaDx/Volume-Rendering-VTKjs, https://github.com/GhadaDx/Volume-Rendering-VTKjs, fetched 2026-10-27 (unofficial)
[S4] 3D Texture Only interpolates on Y-Axis, https://gamedev.stackexchange.com/questions/166205, fetched 2026-10-29 (unofficial)
