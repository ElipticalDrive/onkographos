# WebGL Vertex Shader Rasterization

Also called: EWA Gaussian Rasterization Vertex Shader, Gaussian Splatting Rasterization (WebGL Vertex Shader), Gaussian Splatting WebGL Forward Pass

## Overview
This method implements the vertex shader stage of 3D Gaussian Splatting rasterization for WebGL environments, transforming 3D Gaussian primitives into screen-space quads with pre-computed conic matrices for fragment-stage alpha blending [S1, unofficial]. It differs from GPU-native implementations by handling the projection, covariance transformation, and bounding box generation entirely within the vertex shader to minimize CPU-GPU data transfer and leverage WebGL's fixed-function rasterizer for culling [S1, unofficial]. Unlike tiled approaches, this method processes Gaussians individually per vertex, relying on the fragment shader for the actual blending accumulation [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Vertex Attributes:**
    *   `a_center` (`vec3`): 3D position of the Gaussian center [S1, unofficial].
    *   `a_covA` (`vec3`): First three elements of the symmetric 3D covariance matrix ($V_{rk}$) [S1, unofficial].
    *   `a_covB` (`vec3`): Last three elements of the symmetric 3D covariance matrix ($V_{rk}$) [S1, unofficial].
    *   `a_col` (`vec3`): RGB color [S1, unofficial].
    *   `a_opacity` (`float`): Opacity scalar [S1, unofficial].
*   **Uniforms:**
    *   `projmatrix` (`mat4`): Projection matrix [S1, unofficial].
    *   `viewmatrix` (`mat4`): View matrix [S1, unofficial].
    *   `W` (`float`): Screen width in pixels [S1, unofficial].
    *   `H` (`float`): Screen height in pixels [S1, unofficial].
    *   `scale_modifier` (`float`): Global scale adjustment factor [S1, unofficial].
    *   `boxmin` (`vec3`): Scene bounding box minimum [S1, unofficial].
    *   `boxmax` (`vec3`): Scene bounding box maximum [S1, unofficial].
    *   `focal_x` (`float`): Focal length X [S1, unofficial].
    *   `focal_y` (`float`): Focal length Y [S1, unofficial].
    *   `tan_fovx` (`float`): Tangent of horizontal field of view [S1, unofficial].
    *   `tan_fovy` (`float`): Tangent of vertical field of view [S1, unofficial].
*   **Outputs (Varyings to Fragment Shader):**
    *   `col` (`vec3`): Color [S1, unofficial].
    *   `con_o` (`vec4`): Conic matrix components $(C_{xx}, C_{xy}, C_{yy})$ and opacity [S1, unofficial].
    *   `xy` (`vec2`): Screen-space center in pixels [S1, unofficial].
    *   `pixf` (`vec2`): Screen-space corner position [S1, unofficial].
    *   `depth` (`float`): View-space Z depth [S1, unofficial].
    *   `scale_modif` (`float`): Inverse scale modifier [S1, unofficial].

**Data Structures**
The 3D covariance matrix $V_{rk}$ is stored as a 6-element array (upper triangle) split into two `vec3` attributes for WebGL compatibility [S1, unofficial]. The 2D screen-space covariance is transformed into a conic matrix (inverse of the 2D covariance) to facilitate efficient distance evaluation in the fragment shader [S1, unofficial].

**Numbered Steps**

1.  **Near Culling:** Transform the Gaussian center `p_orig` to view space: $p_{view} = \text{viewmatrix} \times [p_{orig}, 1]^T$ [S1, unofficial]. If $p_{view}.z \leq 0.4$, discard the vertex by setting `gl_Position` to a degenerate value and returning [S1, unofficial]. This prevents artifacts from Gaussians too close to the camera plane [S1, unofficial].
2.  **Clip Space Projection:** Transform `p_orig` to clip space: $p_{hom} = \text{projmatrix} \times [p_{orig}, 1]^T$ [S1, unofficial]. Perform perspective division: $p_w = 1.0 / (p_{hom}.w + 10^{-7})$ [S1, unofficial]. Compute projected NDC coordinates: $p_{proj} = p_{hom}.xyz \times p_w$ [S1, unofficial].
3.  **3D Covariance Reconstruction:** Reconstruct the $3 \times 3$ symmetric 3D covariance matrix $V_{rk}$ from attributes `a_covA` and `a_covB`:
    $$
    V_{rk} = \begin{bmatrix}
    a_{covA}.x & a_{covA}.y & a_{covA}.z \\
    a_{covA}.y & a_{covB}.x & a_{covB}.y \\
    a_{covA}.z & a_{covB}.y & a_{covB}.z
    \end{bmatrix}
    $$
    [S1, unofficial].
4.  **2D Covariance Computation:** Compute the screen-space covariance matrix using the EWA (Elliptical Weighted Average) algorithm [S1, unofficial].
    *   Transform the mean to view space (already computed in Step 1) [S1, unofficial].
    *   Compute the Jacobian $J$ of the projection and the rotation matrix $W$ (from view to camera space) [G].
    *   Compute the transformation matrix $T = W \times J$ [G].
    *   Compute the 2D covariance: $\text{cov} = T^T \times V_{rk}^T \times T$ [S1, unofficial].
    *   **Regularization:** Add a constant $\epsilon = 0.3$ to the diagonal elements to ensure numerical stability: $\text{cov}_{00} += 0.3$, $\text{cov}_{11} += 0.3$ [S1, unofficial].
5.  **Conic Matrix Inversion:** Invert the $2 \times 2$ 2D covariance matrix to obtain the conic matrix $\mathbf{C}$ [S1, unofficial].
    *   Calculate determinant: $\det = \text{cov}_{00} \times \text{cov}_{11} - \text{cov}_{01}^2$ [S1, unofficial].
    *   If $\det \approx 0$, discard the vertex (singular matrix) [S1, unofficial].
    *   Calculate inverse determinant: $\det_{inv} = 1.0 / \det$ [S1, unofficial].
    *   Compute conic components:
        $$
        \begin{aligned}
        C_{xx} &= \text{cov}_{11} \times \det_{inv} \\
        C_{xy} &= -\text{cov}_{01} \times \det_{inv} \\
        C_{yy} &= \text{cov}_{00} \times \det_{inv}
        \end{aligned}
        $$
        Store as `conic = vec3(C_{xx}, C_{xy}, C_{yy})` [S1, unofficial].
6.  **Bounding Radius Calculation:** Determine the radius in screen pixels to define the quad size [S1, unofficial].
    *   Calculate eigenvalues of the 2D covariance matrix:
        $$
        \begin{aligned}
        \text{mid} &= 0.5 \times (\text{cov}_{00} + \text{cov}_{11}) \\
        \lambda_1 &= \text{mid} + \sqrt{\max(0.1, \text{mid}^2 - \det)} \\
        \lambda_2 &= \text{mid} - \sqrt{\max(0.1, \text{mid}^2 - \det)}
        \end{aligned}
        $$
        The clamp of $0.1$ inside the square root prevents NaNs from precision errors [S1, unofficial].
    *   Set base radius: $r_{base} = \lceil 3.0 \times \sqrt{\max(\lambda_1, \lambda_2)} \rceil$ [S1, unofficial].
    *   Apply WebGL-specific scale modification: $r = r_{base} \times (0.15 + \text{scale\_modifier} \times 0.85)$ [S1, unofficial].
    *   Store inverse scale: $\text{scale\_modif} = 1.0 / \text{scale\_modifier}$ [S1, unofficial].
7.  **Pixel Coordinate Conversion:** Convert NDC coordinates to pixel coordinates for the center:
    $$
    \begin{aligned}
    x_{pix} &= \frac{(p_{proj}.x + 1.0) \times W - 1.0}{2.0} \\
    y_{pix} &= \frac{(p_{proj}.y + 1.0) \times H - 1.0}{2.0}
    \end{aligned}
    $$
    Store as `xy = vec2(x_{pix}, y_{pix})` [S1, unofficial].
8.  **Quad Generation:** Generate 4 vertices per Gaussian representing the corners of the bounding box [S1, unofficial].
    *   Determine corner offset based on `gl_VertexID` (0-3):
        $$
        \begin{aligned}
        c_x &= ((\text{gl\_VertexID} \ll 1) \& 2) - 1.0 \\
        c_y &= (\text{gl\_VertexID} \& 2) - 1.0
        \end{aligned}
        $$
    *   Compute screen position: $p_{screen} = [x_{pix}, y_{pix}]^T + r \times [c_x, c_y]^T$ [S1, unofficial].
9.  **Final Output:**
    *   Pass color, conic matrix, opacity, depth, and scale to fragment shader [S1, unofficial].
    *   Convert screen position to clip space for `gl_Position`:
        $$
        \begin{aligned}
        x_{clip} &= \frac{p_{screen}.x}{W} \times 2.0 - 1.0 \\
        y_{clip} &= \frac{p_{screen}.y}{H} \times 2.0 - 1.0
        \end{aligned}
        $$
        Set `gl_Position = vec4(x_{clip}, y_{clip}, 0.0, 1.0)` [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def vertex_shader(a_center, a_covA, a_covB, a_col, a_opacity, projmatrix, viewmatrix, W, H, scale_modifier, vertex_id):
    # 1. Near Culling
    p_view = viewmatrix @ np.array([*a_center, 1.0])
    if p_view[2] <= 0.4:
        return None  # Discard vertex

    # 2. Clip Space Projection
    p_hom = projmatrix @ np.array([*a_center, 1.0])
    p_w = 1.0 / (p_hom[3] + 1e-7)
    p_proj = p_hom[:3] * p_w

    # 3. 3D Covariance Reconstruction
    Vrk = np.array([
        [a_covA[0], a_covA[1], a_covA[2]],
        [a_covA[1], a_covB[0], a_covB[1]],
        [a_covA[2], a_covB[1], a_covB[2]]
    ])

    # 4. 2D Covariance Computation
    # Compute Jacobian J and rotation matrix W from viewmatrix and projmatrix [G]
    T = W @ J
    cov = T.T @ Vrk.T @ T
    cov[0, 0] += 0.3
    cov[1, 1] += 0.3

    # 5. Conic Matrix Inversion
    det = cov[0, 0] * cov[1, 1] - cov[0, 1] ** 2
    if det == 0.0:
        return None
    det_inv = 1.0 / det
    conic = np.array([cov[1, 1] * det_inv, -cov[0, 1] * det_inv, cov[0, 0] * det_inv])

    # 6. Bounding Radius Calculation
    mid = 0.5 * (cov[0, 0] + cov[1, 1])
    lambda1 = mid + np.sqrt(max(0.1, mid ** 2 - det))
    lambda2 = mid - np.sqrt(max(0.1, mid ** 2 - det))
    my_radius = np.ceil(3.0 * np.sqrt(max(lambda1, lambda2)))
    my_radius *= 0.15 + scale_modifier * 0.85
    scale_modif = 1.0 / scale_modifier

    # 7. Pixel Coordinate Conversion
    point_image = np.array([
        ((p_proj[0] + 1.0) * W - 1.0) * 0.5,
        ((p_proj[1] + 1.0) * H - 1.0) * 0.5
    ])
    xy = point_image

    # 8. Quad Generation
    corner = np.array([
        float(((vertex_id << 1) & 2) - 1.0),
        float((vertex_id & 2) - 1.0)
    ])
    screen_pos = point_image + my_radius * corner
    pixf = screen_pos

    # 9. Final Output
    col = a_col
    con_o = np.array([*conic, a_opacity])
    depth = p_view[2]

    clip_pos = screen_pos / np.array([W, H]) * 2.0 - 1.0
    gl_Position = np.array([*clip_pos, 0.0, 1.0])
    return gl_Position, col, con_o, xy, pixf, depth, scale_modif
```

**Parameters**
*   `scale_modifier`: A global float uniform used to adjust the visual size of splats. Typical values depend on the scene scale, but the formula weights it between 0.15 and 1.0 [S1, unofficial].
*   Near clipping threshold: Fixed at 0.4 view-space units [S1, unofficial].
*   Covariance regularization: Fixed at 0.3 [S1, unofficial].
*   Eigenvalue clamp: Fixed at 0.1 [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Near Clipping:** Gaussians with view-space Z $\leq 0.4$ are discarded. This is a hard cutoff to prevent rendering artifacts from splats intersecting the camera plane [S1, unofficial].
*   **Singular Covariance:** If the determinant of the 2D covariance matrix is zero, the inverse cannot be computed. The vertex is discarded [S1, unofficial].
*   **Numerical Stability:** The term inside the square root for eigenvalue calculation ($\text{mid}^2 - \det$) is clamped to a minimum of 0.1 to prevent NaN results due to floating-point precision errors [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ for $N$ Gaussians, as each Gaussian is processed independently in the vertex shader [S1, unofficial]. Sorting is performed on the CPU (Web Worker) prior to rendering [S1, unofficial].
*   **Memory Complexity:** Minimal GPU memory overhead for vertex attributes [S1, unofficial].
*   **Performance:** Sorting on the CPU using algorithms like Quick Sort or Counting Sort takes approximately 0.3–0.9 seconds for large datasets, depending on the algorithm and dataset size [S1, unofficial]. The vertex shader itself is lightweight, relying on the GPU's rasterizer for culling [S1, unofficial].
*   **Strengths:** Leverages WebGL's fixed-function pipeline for efficient culling and blending [S1, unofficial]. Simple implementation compared to tile-based GPU sorting [S1, unofficial].
*   **Limitations:** Lacks the memory efficiency of tiled rasterization [S1, unofficial]. Performance degrades with very high Gaussian counts due to overdraw and lack of tile-based culling [S1, unofficial]. Sorting on the CPU can become a bottleneck for dynamic scenes [S1, unofficial].
*   **When to use:** Suitable for WebGL environments where GPU-based sorting is not available or too complex to implement [S1, unofficial]. Good for static or slowly changing scenes [S1, unofficial].
*   **When not to use:** High-performance real-time rendering with millions of Gaussians, where tiled rasterization or GPU-based sorting is required [S1, unofficial].

## Background
This method is derived from the implementation of 3D Gaussian Splatting for WebGL, specifically the `Gaussian-Splatting-WebGL` project by kishimisu [S1, unofficial]. It adapts the original CUDA-based rasterization pipeline to run in a browser environment using WebGL 2.0, handling the projection and covariance transformation in the vertex shader to minimize data transfer and leverage the GPU's rasterizer [S1, unofficial].

## Sources
[S1] kishimisu/Gaussian-Splatting-WebGL, https://github.com/kishimisu/Gaussian-Splatting-WebGL, fetched 2026-11-04 (unofficial)
