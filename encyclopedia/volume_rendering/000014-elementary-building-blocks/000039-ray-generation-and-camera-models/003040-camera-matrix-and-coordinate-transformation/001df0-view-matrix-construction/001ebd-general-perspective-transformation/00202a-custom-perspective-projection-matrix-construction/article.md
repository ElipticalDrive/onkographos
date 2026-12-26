# Custom Perspective Projection Matrix Construction

Also called: 3D Projection Matrix Construction, Camera projection matrix setup, Canvas projection setup, Custom Perspective Projection Matrix, PerspectiveLens, View matrix assembly, View matrix setup

## Overview
This method constructs the perspective projection matrix that maps 3D view-space coordinates to clip space, establishing the field of view, aspect ratio, and depth range for volume rendering and 3D Gaussian Splatting [S4][S1, unofficial]. It solves the problem of defining the camera's optical properties to introduce perspective distortion, distinguishing itself from orthographic models by adjusting for an opening view angle [S4, S5]. It differs from simpler camera models by explicitly deriving the projection matrix from focal lengths or field-of-view parameters and combining it with the view matrix for GPU consumption [S1, S2, unofficial].

## How it works
**Inputs:**
- `width`, `height`: Render target dimensions in pixels [S2, S3, unofficial].
- `fx`, `fy`: Focal lengths in pixels [S2, unofficial].
- `near`, `far`: Depth clipping plane distances in view space [S2, S3, unofficial].

**Outputs:**
- `P`: A 4x4 column-major projection matrix [S2, unofficial].

**Data Structures:**
- `P`: `float[4][4]` (or `float[16]` in column-major layout) [S2, unofficial].

**Steps:**
1. **Calculate Focal Lengths (if not provided):** If `fx` and `fy` are not given, compute them from the vertical field of view (`fov_y` in radians) and image height: $f_y = \frac{height}{2 \tan(\frac{fov_y}{2})}$, $f_x = f_y \times \frac{width}{height}$ [G].
2. **Compute Matrix Elements:** Initialize the 4x4 matrix `P` to zero [S2, unofficial]. Set the elements based on the standard perspective projection formula [S2, unofficial]:
   - $P_{0,0} = \frac{2 f_x}{width}$ [S2, unofficial].
   - $P_{1,1} = \frac{2 f_y}{height}$ [S2, unofficial].
   - $P_{2,2} = -\frac{far + near}{far - near}$ [S2, unofficial].
   - $P_{2,3} = -1$ [S2, unofficial].
   - $P_{3,2} = -\frac{2 \cdot far \cdot near}{far - near}$ [S2, unofficial].
   - All other elements are $0$ [S2, unofficial].
3. **Combine with View and Model Matrices:** Multiply the projection matrix `P` by the view matrix `V` and model matrix `M` to form the final transformation matrix passed to the shader: $M_{final} = P \times V \times M$ [S3, unofficial].
4. **Handle Resizing:** On window resize, update `width` and `height`, recalculate `fx` and `fy` (if using FOV), and update `P` [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def construct_perspective_projection_matrix(width, height, fx, fy, near, far):
    """
    Constructs a 4x4 perspective projection matrix.
    Assumes row-major storage for the resulting matrix list-of-lists.
    """
    # Initialize 4x4 matrix with zeros
    P = [[0.0] * 4 for _ in range(4)]
    
    # Set diagonal and off-diagonal elements based on [S2, unofficial]
    P[0][0] = (2.0 * fx) / width
    P[1][1] = (2.0 * fy) / height
    P[2][2] = -(far + near) / (far - near)
    P[2][3] = -1.0
    P[3][2] = -(2.0 * far * near) / (far - near)
    
    return P

def combine_matrices(projection_matrix, view_matrix, model_matrix):
    """
    Multiplies projection, view, and model matrices.
    Assumes all are 4x4 matrices.
    """
    result = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            sum_val = 0.0
            for k in range(4):
                sum_val += projection_matrix[i][k] * view_matrix[k][j]
            result[i][j] = sum_val
    final = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            sum_val = 0.0
            for k in range(4):
                sum_val += result[i][k] * model_matrix[k][j]
            final[i][j] = sum_val
    return final
```

**Parameters:**
- `fx`, `fy`: Focal lengths. Default values from [S2, unofficial]: `fx = 1159.5880733038064`, `fy = 1164.6601287484507`.
- `near`: Default `0.1` [S2, S3, unofficial].
- `far`: Default `500.0` [S2, unofficial] or `1000.0` [S3, unofficial].
- `aspect_ratio`: `width / height`. Default `1280/720` [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Zero Angles:** Rotations (yaw/pitch) should be skipped if the angle is near zero (threshold $10^{-20}$) to prevent numerical instability [S1, unofficial].
- **Aspect Ratio Mismatch:** Failing to update `fx` and `fy` (or the projection matrix) on resize causes distortion [S2, unofficial].
- **Precision:** Standard perspective projection suffers from depth precision loss at large distances, which is addressed by variants like Reverse Z [S1, unofficial].

## Subtopics

### [View and Projection Matrix Construction](2432-view-and-projection-matrix-construction.md)
This method constructs the view and projection matrices required to transform world-space coordinates into clip space for volume rendering and 3D Gaussian Splatting. It solves the problem of defining the camera's position, orientation, and field of view, and combining them into a single view-projection matrix for GPU consumption. It differs from simpler camera models by explicitly deriving the view matrix from a camera-to-world transformation and computing a perspective projection matrix that accounts for aspect ratio and field of view. It builds on [Custom Perspective Projection Matrix Construction](2175-custom-perspective-projection-matrix-construction.md).

### [Reverse Z Perspective Projection with Infinite Far Plane](7544-reverse-z-perspective-projection-with-infinite-far-plane.md)
This method constructs a perspective projection matrix that maps view space coordinates to clip space while utilizing a reversed depth buffer (Reverse Z) and an effectively infinite far plane. It solves the problem of depth precision loss at large distances inherent in standard finite-far-plane projections, thereby avoiding far-plane clipping artifacts and maintaining high precision near the camera. It differs from standard perspective projections by inverting the depth range and removing the far-plane dependency from the matrix structure. It builds on [Custom Perspective Projection Matrix Construction](2175-custom-perspective-projection-matrix-construction.md) [G].

### [MiniGS Full Projection Matrix](13954-minigs-full-projection-matrix.md)
The MiniGS Full Projection Matrix constructs a combined view-projection matrix matching the MiniGS reference kernel convention using explicit frustum plane calculations and a specific z-near/z-far mapping. It differs from standard column-major projection matrices by explicitly transposing the computed matrix before batched multiplication with the view transform.

### Object Space Projection
A projection technique where a second-order tensor $T$ is projected onto object space using a symmetric projection matrix $P$ [S6, unofficial]. It projects a second-order tensor $T$ from world space to object space (surface space) using the formula $T' = P \cdot T \cdot P^T$ [S6, unofficial]. The projection matrix $P$ is defined as:
$$P = \begin{pmatrix} 1 - n_x^2 & -n_y n_x & -n_z n_x \\ -n_x n_y & 1 - n_y^2 & -n_z n_y \\ -n_x n_z & -n_y n_z & 1 - n_z^2 \end{pmatrix}$$
where $n_x, n_y, n_z$ are the components of the surface normal $n$ [S6, unofficial]. This is used in image-space tensor field visualization to transform tensor fields from world space to object space before rendering [S6, unofficial].

## Operating characteristics
Time complexity: Not given in the sources. [G]
Memory complexity: Not given in the sources. [G]
Performance: Not given in the sources. [G]
Strengths: Not given in the sources. [G]
Limitations: Not given in the sources. [G]
When to use: Not given in the sources. [G]
When not to use: Not given in the sources. [G]

## Background
This method is used in volume rendering systems like the yt project [S4, S5] and various 3D visualization frameworks [S1, S2, S3, unofficial]. The yt project's `PerspectiveLens` adjusts for an opening view angle to introduce perspective [S4, S5].

## Sources
[S1] hikaricai/vdrm, https://github.com/hikaricai/vdrm, fetched 2026-10-26 (unofficial)
[S2] akbartus/Gaussian-Splatting-WebViewers, https://github.com/akbartus/Gaussian-Splatting-WebViewers, fetched 2026-10-27 (unofficial)
[S3] Kaefaell/VoxelDemo, https://github.com/Kaefaell/VoxelDemo, fetched 2026-10-27 (unofficial)
[S4] 3D Visualization and Volume Rendering, https://yt-project.org/doc/visualizing/volume_rendering.html, fetched 2026-10-28
[S5] https://yt-project.org/docs/dev/visualizing/volume_rendering.html, fetched 2026-10-29
[S6] Image-Space Tensor Field Visualization Using a LIC-like Method, https://doi.org/10.1007/978-3-642-21608-4_11, fetched 2026-10-27 (unofficial)
