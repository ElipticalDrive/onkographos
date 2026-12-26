# Display-Space Cube Mapping


## Overview
Display-Space Cube Mapping transforms a voxel dataset into a fixed-size cubic display space centered on the screen, enabling consistent projection across orientations [S1, unofficial]. It differs from perspective-based methods by omitting perspective correction, which allows for direct measurement of voxel distances from the screen at the cost of perspective distortions [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel dataset with dimensions $(D_X, D_Y, D_Z)$, where Cartesian coordinates correspond to voxel indices [S1, unofficial]. A transformation matrix applied to the voxel coordinates [S1, unofficial].
*   **Output:** A 2D image projected onto the frontal face of a cubic display space of dimensions $(I_D, I_D, I_D)$ [S1, unofficial].

**Data Structures:**
*   **Voxel Coordinates:** 3D vectors $(x, y, z)$ representing object space indices [S1, unofficial].
*   **Display Space:** A conceptual cube of size $I_D \times I_D \times I_D$ [S1, unofficial].
*   **Transformation Matrix:** A $3 \times 3$ matrix derived from rotation angles, applied via vector-matrix multiplication [S1, unofficial].

**Steps:**
1.  **Transformation:** Apply the object transformation matrix to each voxel coordinate $y_i$ (treated as a vector) to obtain transformed coordinates [S1, unofficial]. For a 2D rotation about an axis $\alpha$, the new coordinates $(x', y')$ of a point $(x, y)$ are:
    $$
    x' = x \cos \alpha - y \sin \alpha
    $$
    $$
    y' = x \sin \alpha + y \cos \alpha
    $$
    Equivalent relations apply for 3D rotations [S1, unofficial].
2.  **Offset Calculation:** Calculate an offset for the transformed origin to center the voxel dataset in the display space, positioning the dataset center at the projection screen center for all orientations [S1, unofficial].
3.  **Projection:** Compute the final image by projecting the transformed voxel set onto the frontal face of the $I_D \times I_D \times I_D$ cube using parallel projection with uncorrected $x$ and $y$ coordinates [S1, unofficial].

**Parameters:**
*   $I_D$: Dimension of the cubic display space. Typically chosen to match or scale to the target screen resolution (e.g., $512 \times 780$) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Perspective Distortion:** Omitting perspective correction causes perspective distortions in the image [S1, unofficial]. Perspective correction would require dividing transformed $x$ and $y$ coordinates by the $z$ coordinate, but the prototype uses uncorrected values [S1, unofficial].
*   **Clipping:** Clipping is not required if the screen size is chosen sufficiently large for the resulting image to fit for all voxel-data orientations [S1, unofficial]. However, clipping must be used for larger voxel-data sets without increasing screen resolution, costing two comparisons for the $x$ and $y$ coordinates against the screen dimensions [S1, unofficial].
*   **Hidden Surface Elimination:** Distant voxels are obscured by closer voxels [S1, unofficial]. Implementation tests the $z$-value against a cutting plane (voxels in front are not visualized) and filters voxels with a grey value below a user-selected threshold [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def display_space_cube_mapping(voxels, transform_matrix, id_dim, threshold, offset):
    """
    voxels: list of (x, y, z, value) tuples
    transform_matrix: 3x3 matrix (list of lists)
    id_dim: integer, dimension of the display cube
    threshold: float, minimum grey value for visualization
    offset: tuple (ox, oy, oz) to center the transformed dataset
    """
    # 1. Transform and Offset
    # [G] The source describes calculating an offset for the transformed origin to center the dataset,
    # but does not provide the exact formula. We assume a centering offset is applied.
    transformed_voxels = []
    for x, y, z, value in voxels:
        tx = transform_matrix[0][0]*x + transform_matrix[0][1]*y + transform_matrix[0][2]*z
        ty = transform_matrix[1][0]*x + transform_matrix[1][1]*y + transform_matrix[1][2]*z
        tz = transform_matrix[2][0]*x + transform_matrix[2][1]*y + transform_matrix[2][2]*z
        tx -= offset[0]
        ty -= offset[1]
        tz -= offset[2]
        transformed_voxels.append((tx, ty, tz, value))

    # 2. Filter and Sort for Hidden Surface Elimination
    # [G] Standard painter's algorithm: sort by z-depth (closer first)
    transformed_voxels.sort(key=lambda v: v[2], reverse=True)

    # Initialize display buffer
    display_buffer = [[None for _ in range(id_dim)] for _ in range(id_dim)]

    # 3. Project and Render
    for tx, ty, tz, value in transformed_voxels:
        # Filter by threshold
        if value < threshold:
            continue
        # Clipping check against screen dimensions
        if 0 <= tx < id_dim and 0 <= ty < id_dim:
            # Parallel projection: use uncorrected x and y directly
            # Hidden surface: overwrite if closer (already sorted)
            display_buffer[int(ty)][int(tx)] = value

    return display_buffer
```

## Subtopics

### Parallel Projection with Offset Centering
A projection method where perspective correction is omitted, using uncorrected $x$ and $y$ coordinates. The data set center is positioned at the screen center via an offset [S1, unofficial]. It allows measurement of voxel distances from the screen but causes perspective distortions [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of voxels for transformation and projection [G]. Clipping adds constant-time comparisons per voxel [S1, unofficial].
*   **Memory Complexity:** Proportional to the number of voxels and the display buffer size ($I_D^2$) [G].
*   **Strengths:** Simple implementation; allows direct measurement of voxel distances from the screen; no need for complex perspective division [S1, unofficial].
*   **Limitations:** Perspective distortions in the image; requires sufficient screen resolution to avoid clipping for large datasets [S1, unofficial].

## Background
Originating from the TNO report "Voxel Data Processing on a Transputer Network", this method was developed for a voxel processor system [S1, unofficial]. It was designed to handle 3D voxel data visualization on a parallel processing architecture [S1, unofficial].

## Sources
[S1] DTIC ADA245410: Voxel Data Processing on a Transputer Network, https://archive.org/details/DTIC_ADA245410, fetched 2026-10-26 (unofficial)
