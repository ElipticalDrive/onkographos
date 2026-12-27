# 2D Covariance Projection and Ellipse Axis Calculation

Also called: 2D Gaussian Projection with Covariance Stabilization, 3D Gaussian Attribute Computation, Forward pass: Compute attributes, Gaussian Splatting View-Space Covariance, Gaussian projection attributes

## Overview
This method computes the 2D screen-space covariance matrix of a 3D Gaussian splat to determine its projected elliptical shape for rasterization [S2, unofficial]. It differs from naive affine projection by explicitly computing the perspective division Jacobian and stabilizing the resulting eigenvalues and axes to prevent degenerate or excessively large splats during rendering [S1][S2, unofficial].

## How it works
**Inputs:**
- Vertex index (integer) used to fetch data from textures [S2, unofficial].
- View matrix ($V$) and Projection matrix ($P$) [S2, unofficial].
- Camera position in world space (derived from view matrix or passed explicitly) [S2, unofficial].
- Focal lengths ($f_x, f_y$) derived from the projection matrix or camera intrinsics [S2, unofficial].

**Outputs:**
- 2D screen-space position of the Gaussian center [S2, unofficial].
- Major and minor axis vectors of the projected ellipse [S2, unofficial].
- Boolean flag indicating if the primitive is visible (not culled or degenerate) [S2, unofficial].

**Data Structures:**
- **Covariance Texture:** Stores the upper-triangular elements of the 3D covariance matrix [S2, unofficial]. The source uses a specific packing scheme where the index determines the location:
  - Center position is fetched at index `i` [S2, unofficial].
  - Covariance elements are fetched at index `i + 1` (specifically the "odd index" relative to the center) [S2, unofficial].
  - The texture coordinates are calculated as:
    $$ u = \left( (i \ \& \ 0x3FF) \ll 1 \right) + \text{offset} $$
    $$ v = i \gg 10 $$
    Where `offset` is 0 for center and 1 for covariance [S2, unofficial].
- **3x3 Symmetric Matrix ($V_{rk}$):** Constructed from 6 half-precision components unpacked from the texture [S2, unofficial].

**Steps:**

1.  **Fetch and Transform Center:**
    - Fetch the 3D center position $(x, y, z)$ from the texture using the vertex index [S2, unofficial].
    - Transform the center to camera space:
      $$ \mathbf{c}_{cam} = V \begin{bmatrix} x \\ y \\ z \\ 1 \end{bmatrix} $$
    - Transform to clip space:
      $$ \mathbf{p}_{clip} = P \mathbf{c}_{cam} $$
    - **Culling:** If $\mathbf{p}_{clip}.z < 0.0$, the primitive is behind the camera. Set position to origin and return [S2, unofficial].

2.  **Fetch and Unpack Covariance:**
    - Fetch the 3 covariance components from the texture using the associated odd index [S2, unofficial].
    - Unpack half-precision values into floats:
      $$ u_1 = \text{unpackHalf2x16}(\text{cov}.x) $$
      $$ u_2 = \text{unpackHalf2x16}(\text{cov}.y) $$
      $$ u_3 = \text{unpackHalf2x16}(\text{cov}.z) $$
    - Construct the symmetric 3x3 matrix $V_{rk}$:
      $$ V_{rk} = \begin{bmatrix} u_{1,x} & u_{1,y} & u_{2,x} \\ u_{1,y} & u_{2,y} & u_{3,x} \\ u_{2,x} & u_{3,x} & u_{3,y} \end{bmatrix} $$
      [S2, unofficial]

3.  **Compute Jacobian ($J$):**
    - Calculate the Jacobian of the perspective projection transformation at the camera-space center $\mathbf{c}_{cam} = (c_x, c_y, c_z)$ [S2, unofficial]:
      $$ J = \begin{bmatrix} \frac{f_x}{c_z} & 0 & -\frac{f_x c_x}{c_z^2} \\ 0 & \frac{f_y}{c_z} & \frac{f_y c_y}{c_z^2} \\ 0 & 0 & 0 \end{bmatrix} $$
      [S2, unofficial]

4.  **Compute View-to-World Rotation ($T$):**
    - Extract the rotation component from the view matrix $V$. The source defines $T$ as:
      $$ T = V_{rot}^T J $$
      Where $V_{rot}$ is the upper-left 3x3 rotation submatrix of $V$ [S2, unofficial].

5.  **Compute 2D Covariance ($C_{2D}$):**
    - Project the 3D covariance into 2D screen space:
      $$ C_{2D} = T^T V_{rk} T $$
      [S2, unofficial]

6.  **Stabilize and Calculate Eigenvalues:**
    - Add `0.3` to the diagonal elements of $C_{2D}$ to ensure numerical stability and invertibility, as the matrix is only positive semi-definite by construction [S1].
    - Compute the trace and determinant components to find eigenvalues $\lambda_1$ (major) and $\lambda_2$ (minor) [S2, unofficial]:
      $$ \text{mid} = \frac{C_{2D}[0][0] + C_{2D}[1][1]}{2.0} $$
      $$ \text{radius} = \sqrt{ \left( \frac{C_{2D}[0][0] - C_{2D}[1][1]}{2.0} \right)^2 + C_{2D}[0][1]^2 } $$
      $$ \lambda_1 = \text{mid} + \text{radius} $$
      $$ \lambda_2 = \text{mid} - \text{radius} $$
      [S2, unofficial]
    - Apply a minimum value of `0.1` inside the square root to prevent negative inputs due to numerical errors [S1].

7.  **Compute Axis Vectors:**
    - **Major Axis Direction:**
      $$ \mathbf{d} = \text{normalize} \begin{bmatrix} C_{2D}[0][1] \\ \lambda_1 - C_{2D}[0][0] \end{bmatrix} $$
      [S2, unofficial]
    - **Major Axis Magnitude:**
      $$ \mathbf{a}_{major} = \min(\sqrt{2 \lambda_1}, 1024.0) \cdot \mathbf{d} $$
      [S2, unofficial]
    - **Minor Axis Direction:**
      Orthogonal to the major axis:
      $$ \mathbf{d}_{minor} = \begin{bmatrix} d_y \\ -d_x \end{bmatrix} $$
      [S2, unofficial]
    - **Minor Axis Magnitude:**
      $$ \mathbf{a}_{minor} = \min(\sqrt{2 \lambda_2}, 1024.0) \cdot \mathbf{d}_{minor} $$
      [S2, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_2d_covariance_and_axes(index, view_matrix, proj_matrix, focal_lengths, image_dims):
    # 1. Fetch and transform center
    u = ((index & 0x3FF) << 1)
    v = index >> 10
    cen = fetch_texture_center(u, v)
    cam = view_matrix @ vec4(cen, 1.0)
    pos2d = proj_matrix @ cam
    if pos2d.z < 0.0:
        return vec2(0.0), vec2(0.0), vec2(0.0), 1.0, False

    # 2. Fetch and unpack covariance
    u_cov = ((index & 0x3FF) << 1) | 1
    v_cov = index >> 10
    cov = fetch_texture_cov(u_cov, v_cov)
    u1 = unpack_half2x16(cov.x)
    u2 = unpack_half2x16(cov.y)
    u3 = unpack_half2x16(cov.z)
    Vrk = mat3(u1.x, u1.y, u2.x, u1.y, u2.y, u3.x, u2.x, u3.x, u3.y)

    # 3. Jacobian
    fx, fy = focal_lengths
    cx, cy, cz = cam.xyz
    J = mat3(fx/cz, 0, -(fx*cx)/(cz*cz),
             0, fy/cz, (fy*cy)/(cz*cz),
             0, 0, 0)

    # 4. T and Cov2D
    V_rot = view_matrix[:3, :3]
    T = transpose(V_rot) @ J
    cov2d = transpose(T) @ Vrk @ T

    # 5. Stabilize & Eigenvalues
    cov2d[0][0] += 0.3
    cov2d[1][1] += 0.3
    mid = 0.5 * (cov2d[0][0] + cov2d[1][1])
    radius = sqrt(max(0.1, ((cov2d[0][0] - cov2d[1][1]) / 2.0)**2 + cov2d[0][1]**2))
    lambda1 = mid + radius
    lambda2 = mid - radius
    if lambda2 < 0:
        return vec2(0.0), vec2(0.0), vec2(0.0), 1.0, False

    # 6. Axes
    diag_vec = normalize(vec2(cov2d[0][1], lambda1 - cov2d[0][0]))
    major_axis = min(sqrt(2.0 * lambda1), 1024.0) * diag_vec
    minor_axis = min(sqrt(2.0 * lambda2), 1024.0) * vec2(diag_vec.y, -diag_vec.x)

    # 7. Screen pos & radius
    p_w = 1.0 / (pos2d.w + 0.0000001)
    p_proj = pos2d.xyz * p_w
    screen_uv = ndc_to_pixel(p_proj.xy, image_dims)
    radius_px = ceil(3.0 * sqrt(max(lambda1, lambda2)))

    return screen_uv, major_axis, minor_axis, radius_px, True
```

**Parameters:**
- `scaling_modifier` (`mod`): A scale factor applied to the 3D scaling. Default is 1.0 during training. Can be set <1 to shrink Gaussians or >1 to increase size during inference [S1].
- `0.1`: A minimum value passed to `max()` inside the square root for eigenvalue calculation to prevent negative inputs due to numerical errors [S1].
- `0.0000001`: A small epsilon added to the homogeneous w-component to prevent division by zero during perspective division [S1].
- `0.3`: Added to the diagonal elements of the 2D covariance matrix to ensure numerical stability and invertibility [S1].
- `1024.0`: Maximum clamping value for axis lengths to prevent rasterization artifacts or overflow [S2, unofficial].

**Edge Cases and Pitfalls:**
- **Behind Camera:** Primitives with clip-space z < 0.0 are culled by returning early [S2, unofficial].
- **Degenerate Ellipse:** If $\lambda_2 < 0$, the covariance matrix is not positive semi-definite (often due to numerical error or extreme perspective). The primitive is discarded by returning early [S2, unofficial].
- **Numerical Stability:** The 2D covariance matrix is only positive semi-definite by construction ($A^TA$), making it potentially non-invertible. Adding `0.3` to the diagonal ensures invertibility for downstream operations [S1].
- **Radius Calculation:** The radius is approximated as the radius of a circle circumscribing the projected ellipse, calculated as 3 times the square root of the larger eigenvalue, ceilinged to at least 1 pixel because rendering operates in pixel space [S1].

## Operating characteristics
- **Time Complexity:** $O(1)$ per primitive [G]. Involves a fixed number of matrix multiplications, square roots, and comparisons [G].
- **Memory Complexity:** $O(1)$ auxiliary memory [G].
- **Strengths:** Handles perspective distortion correctly via the explicit Jacobian. Explicit culling and degenerate checks improve robustness [S2, unofficial].
- **Limitations:** Relies on accurate unpacking of half-precision covariance data. The specific clamping value (1024) is arbitrary and may need adjustment for different resolutions or field-of-views [S2, unofficial].

## Background
This method is part of the 3D Gaussian Splatting rendering pipeline, specifically the projection stage where 3D Gaussians are rasterized as 2D ellipses [S2, unofficial]. The approach of using the Jacobian of the projection matrix to transform the covariance matrix is standard in computer graphics for handling perspective projection of ellipsoids [S1]. The specific implementation details, including the texture indexing and clamping, are derived from WebGL-based implementations of 3DGS [S2, unofficial].

## Sources
[S1] kwea123/gaussian_splatting_notes, https://github.com/kwea123/gaussian_splatting_notes, fetched 2026-11-03
[S2] DleXoX/WebGL-3DGS-Editor, https://github.com/DleXoX/WebGL-3DGS-Editor, fetched 2026-11-04 (unofficial)
