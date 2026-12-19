# Intermediate Difference Gradient

Also called: Intermediate Difference Gradient Operator, Intermediate Difference Method, Midpoint Gradient, Shifted Gradient

## Overview
The Intermediate Difference Gradient is a method for estimating the volume gradient by subtracting two adjacent voxel values, resulting in a gradient vector located at the midpoint between those samples [S1, unofficial]. It is distinct from the [Forward Difference Gradient](3362-forward-difference-gradient.md) and the Central Difference Gradient because it avoids the large spatial separation of central differences, thereby reducing excessive low-pass filtering and better preserving high-frequency details in the gradient field [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:** A scalar volume data field $D$ defined on a regular 3D grid with indices $(n_x, n_y, n_z)$ [S1, unofficial]. The method outputs three separate gradient component grids, $G_x$, $G_y$, and $G_z$, where each component is shifted by half a sample in its respective axis direction [S1, unofficial].

**Data Structures:** The method does not produce a single gradient vector per voxel [S1, unofficial]. Instead, it produces three grids: $G_x$ stores the x-component at $(n_x + 0.5, n_y, n_z)$, $G_y$ stores the y-component at $(n_x, n_y + 0.5, n_z)$, and $G_z$ stores the z-component at $(n_x, n_y, n_z + 0.5)$ [S1, unofficial].

**Steps:**
1. Iterate over all valid voxel indices $(n_x, n_y, n_z)$ in the input volume $D$ [S1, unofficial].
2. For each voxel, compute the forward difference in the x-direction and store it in the $G_x$ grid at position $(n_x + 0.5, n_y, n_z)$ [S1, unofficial].
3. Compute the forward difference in the y-direction and store it in the $G_y$ grid at position $(n_x, n_y + 0.5, n_z)$ [S1, unofficial].
4. Compute the forward difference in the z-direction and store it in the $G_z$ grid at position $(n_x, n_y, n_z + 0.5)$ [S1, unofficial].
5. To evaluate the gradient at an arbitrary location $(x, y, z)$ during rendering, reconstruct each component ($G_x, G_y, G_z$) separately using an interpolation function and combine them into a vector [S1, unofficial].

**Formulas:**
The gradient components are calculated as follows [S1, unofficial]:
$$G_x(n_x + 0.5, n_y, n_z) = D(n_x + 1, n_y, n_z) - D(n_x, n_y, n_z)$$
$$G_y(n_x, n_y + 0.5, n_z) = D(n_x, n_y + 1, n_z) - D(n_x, n_y, n_z)$$
$$G_z(n_x, n_y, n_z + 0.5) = D(n_x, n_y, n_z + 1) - D(n_x, n_y, n_z)$$
The operator corresponds to a 1D kernel $[-1, 1]$ along each axis [S2, unofficial].

**Parameters:** Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The output grids have dimensions reduced by 1 in the direction of the difference [S1, unofficial]. Boundary handling (e.g., clamping, mirroring, or zero-padding) must be defined for the interpolation step when evaluating gradients near the volume edges [G].
*   **Orientation Sensitivity:** Flipping the orientation of the data or the subtraction order computes a different gradient for the identical voxel position, which can cause undesired visual artifacts [S2, unofficial].
*   **High Frequency Detection:** Unlike the central difference operator, this method detects high frequencies that might otherwise be lost [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_intermediate_gradient(volume: list) -> tuple:
    """
    Computes the intermediate difference gradient components.
    Args:
        volume: A 3D list D[nx][ny][nz] representing the scalar field.
    Returns:
        gx, gy, gz: Three 3D lists representing the gradient components.
                    Gx has shape (nx-1, ny, nz), Gy has (nx, ny-1, nz), Gz has (nx, ny, nz-1).
    """
    nx = len(volume)
    ny = len(volume[0])
    nz = len(volume[0][0])

    # Initialize output grids with zeros
    gx = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx - 1)]
    gy = [[[0.0 for _ in range(nz)] for _ in range(ny - 1)] for _ in range(nx)]
    gz = [[[0.0 for _ in range(nz - 1)] for _ in range(ny)] for _ in range(nx)]

    for x in range(nx - 1):
        for y in range(ny):
            for z in range(nz):
                gx[x][y][z] = volume[x + 1][y][z] - volume[x][y][z]

    for x in range(nx):
        for y in range(ny - 1):
            for z in range(nz):
                gy[x][y][z] = volume[x][y + 1][z] - volume[x][y][z]

    for x in range(nx):
        for y in range(ny):
            for z in range(nz - 1):
                gz[x][y][z] = volume[x][y][z + 1] - volume[x][y][z]

    return gx, gy, gz

def evaluate_gradient_at(gx: list, gy: list, gz: list, x: float, y: float, z: float) -> tuple:
    """
    Evaluates the gradient vector at an arbitrary continuous location (x, y, z)
    by interpolating the three shifted component grids.
    """
    val_gx = interpolate_trilinear(gx, x, y, z)
    val_gy = interpolate_trilinear(gy, x, y, z)
    val_gz = interpolate_trilinear(gz, x, y, z)
    return (val_gx, val_gy, val_gz)

def interpolate_trilinear(grid: list, x: float, y: float, z: float) -> float:
    """Standard trilinear interpolation [G]."""
    nx = len(grid)
    ny = len(grid[0])
    nz = len(grid[0][0])
    # Clamp coordinates to grid bounds for safety [G]
    x = max(0.0, min(float(nx - 1), x))
    y = max(0.0, min(float(ny - 1), y))
    z = max(0.0, min(float(nz - 1), z))
    x0, y0, z0 = int(x), int(y), int(z)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    dx, dy, dz = x - x0, y - y0, z - z0
    # Interpolate along x
    def lerp_x(v0, v1): return v0 * (1 - dx) + v1 * dx
    def lerp_y(v0, v1): return v0 * (1 - dy) + v1 * dy
    def lerp_z(v0, v1): return v0 * (1 - dz) + v1 * dz
    v000 = grid[x0][y0][z0]
    v100 = grid[x1][y0][z0]
    v010 = grid[x0][y1][z0]
    v110 = grid[x1][y1][z0]
    v001 = grid[x0][y0][z1]
    v101 = grid[x1][y0][z1]
    v011 = grid[x0][y1][z1]
    v111 = grid[x1][y1][z1]
    return lerp_z(
        lerp_y(lerp_x(v000, v100), lerp_x(v010, v110)),
        lerp_y(lerp_x(v001, v101), lerp_x(v011, v111))
    )
```

## Subtopics

### Central Difference Gradient
Uses a larger kernel (distance of two samples) and averages gradients. It is equivalent to the intermediate difference gradient after pre-filtering the data with $[1/2, 1/2]$, making it more prone to filtering out high frequencies [S1, unofficial].

### Sobel Operator
Uses all 26 surrounding voxels to produce nearly isotropic gradients. It is more complex to compute but provides better directional consistency than the intermediate difference [S2, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Requires one subtraction per output element per component [G].
*   **Accuracy:** Much more accurate than interpolated central differences at the midpoint between samples [S1, unofficial].
*   **Strengths:** Preserves high-frequency gradient details [S2, unofficial]; smaller kernel than central difference [S1, unofficial].
*   **Limitations:** Produces anisotropic gradients if not interpolated carefully [G]; sensitive to orientation flips [S2, unofficial].

## Background
The intermediate difference gradient was introduced to address the excessive filtering caused by the large distance between samples in central difference gradient calculations [S1, unofficial]. It is cited in works by Bos, Terzopoulos, and Benes from the mid-1990s ([BOS95a], [TER96], [BEN95], [BEN96]) as a superior alternative for visualization algorithms based on derivatives [S1, unofficial].

## Sources
[S1] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
