# Volume Normalization to Unit Cube
Also called: Volume Transform Normalization

## Overview
Volume Normalization to Unit Cube rescales and translates a voxel grid's world-space bounding box to fit within a unit cube centered at the origin [S1, unofficial]. This standardization ensures consistent rendering parameters across different scene scales [G]. It differs from sibling methods like [Spherical Voxel Grid Setup](3883-spherical-voxel-grid-setup.md) by enforcing a Cartesian cubic domain rather than a spherical one, and from [Incremental Back-Rotation for Voxel Mapping](6759-incremental-back-rotation-for-voxel-mapping.md) by handling the global spatial transform rather than per-pixel ray mapping [G].

## How it works
**Inputs:**
- `volume`: A structure containing a list of grids (`volume->grids`) and a global transform matrix (`volume->transform`) [S1, unofficial].
- `density_scale`: A scalar parameter used to adjust density values relative to spatial scale [S1, unofficial].

**Outputs:**
- Updated `volume->transform`: The composite transformation matrix mapping world coordinates to the normalized unit cube space [S1, unofficial].
- Updated `density_scale`: The adjusted density scaling factor [S1, unofficial].

**Data Structures:**
- `bb_min`, `bb_max`: `vec3` representing the minimum and maximum coordinates of the world-space bounding box [S1, unofficial].
- `extent`: `vec3` representing the size of the bounding box ($\text{extent} = bb_{\text{max}} - bb_{\text{min}}$) [S1, unofficial].
- `size`: `float` representing the length of the longest axis of the bounding box [S1, unofficial].
- `grid`: A structure containing `transform` (mat4) and `index_extent` (vec3) [S1, unofficial].

**Steps:**
1. Initialize `bb_min` to $(\text{FLT\_MAX}, \text{FLT\_MAX}, \text{FLT\_MAX})$ and `bb_max` to $(\text{FLT\_MIN}, \text{FLT\_MIN}, \text{FLT\_MIN})$ [S1, unofficial].
2. Iterate through each frame in `volume->grids` [S1, unofficial]. For each frame:
   a. Retrieve the density grid.
   b. Compute the world-space position of the grid's origin: $p_{\text{min}} = \text{grid.transform} \times (0, 0, 0, 1)^\top$ [S1, unofficial].
   c. Compute the world-space position of the grid's opposite corner: $p_{\text{max}} = \text{grid.transform} \times (\text{grid.index\_extent}.x, \text{grid.index\_extent}.y, \text{grid.index\_extent}.z, 1)^\top$ [S1, unofficial].
   d. Update `bb_min` component-wise: $bb_{\text{min}} = \min(bb_{\text{min}}, p_{\text{min}})$ [S1, unofficial].
   e. Update `bb_max` component-wise: $bb_{\text{max}} = \max(bb_{\text{max}}, p_{\text{max}})$ [S1, unofficial].
3. Calculate the bounding box extent: $\text{extent} = bb_{\text{max}} - bb_{\text{min}}$ [S1, unofficial].
4. Calculate the maximum dimension size: $\text{size} = \max(\text{extent}.x, \max(\text{extent}.y, \text{extent}.z))$ [S1, unofficial].
5. If $\text{size} \neq 1.0$:
   a. Construct a scaling matrix $S$ that scales by $1/\text{size}$ along all axes [S1, unofficial].
   b. Construct a translation matrix $T$ that translates by $-(bb_{\text{min}} + 0.5 \times \text{extent})$ [S1, unofficial].
   c. Update `volume->transform` to $T \times S$ (applied in that order, assuming column-major multiplication where the vector is on the right) [S1, unofficial].
   d. Update `density_scale` by multiplying it by the original $\text{size}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize_volume_to_unit_cube(volume, density_scale):
    # Step 1: Initialize bounding box
    bb_min = [float('inf'), float('inf'), float('inf')]
    bb_max = [float('-inf'), float('-inf'), float('-inf')]

    # Step 2: Iterate over grids to find global bounding box
    for frame in volume.grids:
        grid = frame.density_grid
        transform = grid.transform
        idx_extent = grid.index_extent

        # Compute world-space corners
        p_min = transform_mul_vec4(transform, [0.0, 0.0, 0.0, 1.0])
        p_max = transform_mul_vec4(transform, [idx_extent[0], idx_extent[1], idx_extent[2], 1.0])

        # Update global bounding box
        for i in range(3):
            if p_min[i] < bb_min[i]:
                bb_min[i] = p_min[i]
            if p_max[i] > bb_max[i]:
                bb_max[i] = p_max[i]

    # Step 3: Calculate extent and max size
    extent = [bb_max[i] - bb_min[i] for i in range(3)]
    size = max(extent)

    # Step 4: Apply normalization if size is not 1.0
    if size != 1.0:
        scale_factor = 1.0 / size
        center = [bb_min[i] + 0.5 * extent[i] for i in range(3)]
        translation = [-center[i] for i in range(3)]

        # Construct scale matrix
        scale_mat = [[scale_factor if i == j else 0.0 for j in range(4)] for i in range(4)]
        scale_mat[3][3] = 1.0

        # Construct translation matrix
        translate_mat = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        translate_mat[0][3] = translation[0]
        translate_mat[1][3] = translation[1]
        translate_mat[2][3] = translation[2]

        # Combine: T * S (GLM order: translate(scale(I, s), t) -> I * S * T)
        # When applied to column vectors: p' = T * S * p
        volume.transform = multiply_matrices(translate_mat, scale_mat)

        # Adjust density scale
        density_scale = density_scale * size

    return volume.transform, density_scale

def transform_mul_vec4(mat, vec):
    res = [0.0, 0.0, 0.0, 0.0]
    for i in range(4):
        for j in range(4):
            res[i] += mat[i][j] * vec[j]
    return res

def multiply_matrices(A, B):
    C = [[0.0]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                C[i][j] += A[i][k] * B[k][j]
    return C
```

**Parameters:**
Typical values are not given in the sources [S1, unofficial]. The method operates on the computed `size` and input `density_scale` [S1, unofficial].

**Edge Cases:**
- If `size` is 0.0 (degenerate volume), division by zero occurs in scaling [S1, unofficial]. The sources do not explicitly handle this case [S1, unofficial]. Implementers should add a guard to prevent division by zero [G].
- Precision issues with floating-point limits are managed by standard language equivalents of `FLT_MAX` and `FLT_MIN` [G].

## Subtopics

### [Display-Space Cube Mapping](20363-display-space-cube-mapping.md)
Transforms a voxel dataset into a fixed-size cubic display space centered on the screen, enabling consistent projection across orientations. It differs from perspective-based methods by omitting perspective correction, which allows for direct measurement of voxel distances from the screen at the cost of perspective distortions. Choose it when consistent screen-space voxel distances are required without perspective warping.

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of grids in the volume, $O(N)$, where $N$ is the number of frames/grids [G]. The bounding box calculation requires a constant number of operations per grid [G].
- **Memory Complexity:** Constant, $O(1)$, as it only stores bounding box coordinates and transformation matrices [G].
- **Strengths:** Ensures consistent spatial scaling for rendering, simplifying ray marching and sampling parameters [G].
- **Limitations:** Does not account for aspect ratio or camera frustum, only the object's bounding box [G].

## Background
This method is part of the voxel space setup pipeline [S1, unofficial]. It ensures that the volume data is normalized to a unit cube, facilitating consistent rendering across different scene scales [S1, unofficial].

## Sources
[S1] nihofm/volren: Simple OpenGL-based renderer for ..., https://github.com/nihofm/volren, fetched 2026-10-29 (unofficial)
