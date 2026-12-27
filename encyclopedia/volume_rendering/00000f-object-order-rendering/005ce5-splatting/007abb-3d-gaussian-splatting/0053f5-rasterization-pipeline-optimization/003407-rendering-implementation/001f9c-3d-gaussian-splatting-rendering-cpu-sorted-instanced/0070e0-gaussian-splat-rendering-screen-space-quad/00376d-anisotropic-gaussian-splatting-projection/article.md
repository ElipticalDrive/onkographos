# Anisotropic Gaussian Splatting Projection

Also called: 2D-covariance projection, Conic Gaussian Billboard Rendering, EWA Elliptical Gaussian Splatting, EWA Projected Gaussian Splat Rendering, Ellipsoidal Wavelet Approximation, anisotropic 2D-covariance

## Overview
Anisotropic Gaussian Splatting Projection is a rendering technique that projects 3D Gaussian ellipses onto screen space by computing a 2x2 covariance matrix, allowing for accurate anisotropic rendering of splats as ellipses rather than circles [S1, S2, S3, unofficial]. It differs from isotropic rendering by using the full covariance matrix to render ellipses, which reduces overdraw compared to max-axis discs and provides a sharper image [S1, unofficial].

## How it works
**Inputs:**
*   Splat data: Position, rotation (quaternion), scale, and color.
*   Camera matrices: Projection matrix ($P$), View matrix ($V$).
*   Viewport dimensions ($W, H$).
*   Focal length parameters derived from the projection matrix.

**Outputs:**
*   Screen-space quad vertices (position, color, alpha).
*   Fragment shader inputs for alpha blending.

**Data Structures:**
*   **Splat Buffer:** Contains per-splat attributes. In some implementations, rotation and scale are packed into textures (e.g., a third RGBA16F texture) if not stored in the primary buffer [S1, unofficial].
*   **2D Covariance Matrix ($\Sigma_{2D}$):** A 2x2 symmetric matrix representing the projected Gaussian shape in screen space.

**Steps:**

1.  **Retrieve Splat Data:** Get the splat's position, rotation quaternion ($q$), and scale vector ($s$) using the instance index [S3, unofficial].
2.  **Construct 3D Covariance Matrix ($\Sigma_{3D}$):**
    *   Convert the rotation quaternion $q$ to a 3x3 rotation matrix $R$ [S3, unofficial].
    *   Construct the scale matrix $S = \text{diag}(s_x, s_y, s_z)$ [S1, unofficial].
    *   Compute $\Sigma_{3D} = R \cdot S \cdot S^T \cdot R^T$ [S1, S2, unofficial].
3.  **Transform to View Space:**
    *   Transform the splat center to view space: $t = V \cdot p$ [S3, unofficial].
    *   Extract the rotation component of the view matrix, $R_v$ [S3, unofficial].
    *   Transform the covariance to view space: $V_{rk}^{view} = R_v \cdot \Sigma_{3D} \cdot R_v^T$ [S3, unofficial].
4.  **Project to Screen Space (Jacobian):**
    *   Compute the Jacobian of the projection. Let $focal = (P_{0,0} \cdot W, P_{1,1} \cdot H)$ [S3, unofficial].
    *   Compute intermediate terms:
        $$ J_1 = \frac{focal}{t_z} $$
        $$ J_2 = \frac{-focal \cdot t_{xy}}{t_z^2} $$
    *   Construct the 3x3 Jacobian matrix $J$:
        $$ J = \begin{bmatrix} J_{1,x} & 0 & J_{2,x} \\ 0 & J_{1,y} & J_{2,y} \\ 0 & 0 & 0 \end{bmatrix} $$
    *   Compute the 2D covariance matrix $\Sigma_{2D}$ (often denoted as `cov`):
        $$ \Sigma_{2D} = J^T \cdot V_{rk}^{view} \cdot J $$
        Note: Only the top-left 2x2 block of the resulting 3x3 matrix is used [S3, unofficial].
5.  **Eigen-decomposition:**
    *   Compute the eigenvalues and eigenvectors of $\Sigma_{2D}$ to determine the major and minor axes of the ellipse [S1, unofficial].
    *   A stable closed-form solution for the 2x2 symmetric matrix $\begin{bmatrix} a & b \\ b & c \end{bmatrix}$ is used [S3, unofficial]:
        *   $d_1 = a + 0.3$, $d_2 = c + 0.3$, $offd = b$ [S3, unofficial].
        *   $mid = 0.5 \cdot (d_1 + d_2)$ [S3, unofficial].
        *   $radius = \sqrt{((d_1 - d_2) \cdot 0.5)^2 + offd^2}$ [S3, unofficial].
        *   $\lambda_1 = mid + radius$ [S3, unofficial].
        *   $\lambda_2 = \max(mid - radius, 0.1)$ [S3, unofficial].
        *   Eigenvector direction $diag = \text{normalize}(\vec{2}(b, \lambda_1 - a))$ [S3, unofficial].
        *   The axes vectors are scaled by $\sqrt{2\lambda}$ to define the quad extent [S3, unofficial].
6.  **Compute Quad Vertices:**
    *   Calculate the quad offset in Normalized Device Coordinates (NDC) based on the eigenvalues and eigenvectors [S3, unofficial].
    *   Apply a scale multiplier `splatScale` (typically 2.0, matching Spark's $\sqrt{8}$ sigma extent) to the quad size [S3, unofficial].
    *   Transform vertices to clip space and set output position [S3, unofficial].
7.  **Culling:**
    *   Discard the splat if the view-space depth $t_z \ge 0$ (behind the camera) or clip-space $w \le 0$ [S3, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def project_gaussian_splat(splat, view_matrix, proj_matrix, viewport_width, viewport_height):
    # 1. Retrieve Data
    pos = splat.position # vec3
    quat = splat.rotation # vec4 (x,y,z,w)
    scale = splat.scale # vec3
    color = splat.color # vec4 (rgba)

    # 2. Construct 3D Covariance
    R = quaternion_to_rotation_matrix(quat)
    S = diag_matrix(scale)
    Sigma_3D = R @ (S @ S.T) @ R.T

    # 3. Transform to View Space
    t = view_matrix @ vec4(pos, 1.0)
    t = t.xyz / t.w # Perspective divide for view position
    R_v = view_matrix[0:3, 0:3] # Rotation part of view matrix
    Vrk_view = R_v @ Sigma_3D @ R_v.T

    # 4. Project to Screen Space
    focal_x = proj_matrix[0, 0] * viewport_width
    focal_y = proj_matrix[1, 1] * viewport_height
    
    # Jacobian components
    J1_x = focal_x / t.z
    J1_y = focal_y / t.z
    J2_x = -focal_x * t.x / (t.z * t.z)
    J2_y = -focal_y * t.y / (t.z * t.z)
    
    J = mat3x3(
        J1_x, 0.0, J2_x,
        0.0, J1_y, J2_y,
        0.0, 0.0, 0.0
    )
    
    # 2D Covariance (top-left 2x2 of J^T * Vrk_view * J)
    cov = J.T @ Vrk_view @ J
    cov_2x2 = cov[0:2, 0:2]

    # 5. Eigen-decomposition
    a = cov_2x2[0, 0]
    b = cov_2x2[0, 1]
    c = cov_2x2[1, 1]
    
    d1 = a + 0.3
    d2 = c + 0.3
    offd = b
    
    mid = 0.5 * (d1 + d2)
    radius = length(vec2((d1 - d2) * 0.5, offd))
    
    l1 = mid + radius
    l2 = max(mid - radius, 0.1)
    
    diag = normalize(vec2(offd, l1 - d1))
    
    # 6. Compute Quad Offsets
    # Scale by sqrt(2*lambda) and apply splatScale multiplier
    splat_scale = 2.0
    axis1 = vec2(diag.x, diag.y) * min(sqrt(2 * l1), 1024.0) * splat_scale
    axis2 = vec2(diag.y, -diag.x) * min(sqrt(2 * l2), 1024.0) * splat_scale
    
    # Generate 4 corners relative to center
    corners = [
        axis1 + axis2,
        axis1 - axis2,
        -axis1 - axis2,
        -axis1 + axis2
    ]
    
    # 7. Transform to Clip Space
    # Note: In a real vertex shader, this is done per-vertex. 
    # Here we compute the final clip positions for the quad.
    clip_corners = []
    for corner in corners:
        # Add offset to view position
        view_pos_corner = t.xyz + corner # Approximation for small splats
        clip_pos = proj_matrix * vec4(view_pos_corner, 1.0)
        clip_corners.append(clip_pos)
        
    return clip_corners, color
```

**Edge Cases and Pitfalls:**
*   **Precision:** Use FP16 render targets for antialiasing to maintain quality [S2, unofficial].
*   **Culling:** Fragments with $d^2 > 1.0$ (distance from center in normalized space) are discarded, cutting ~21% of fragments [S3, unofficial].
*   **Invisible Contributions:** Fragments with alpha contribution $B < 0.0039$ are discarded [S3, unofficial].
*   **Degenerate Input:** If the splat is behind the camera ($t_z \le 0$), the projection is invalid and must be culled [S3, unofficial].

## Operating characteristics
*   **Time Complexity:** The projection and eigen-decomposition are $O(1)$ per splat. The overall rendering complexity is dominated by the sorting step, which is $O(N \log N)$ for CPU-based sorting or $O(N)$ for bucket sorting [S1, S2, unofficial].
*   **Memory Complexity:** Requires storage for splat data (position, rotation, scale, color). Anisotropic projection may require an additional texture (e.g., RGBA16F) for rotation/scale if not packed into existing buffers, adding ~16-24 bytes per splat [S1, unofficial].
*   **Performance:** Anisotropic ellipses reduce overdraw compared to isotropic max-axis discs, offering a performance win on fill-rate limited hardware [S1, unofficial].
*   **Strengths:** Sharper image quality, reduced overdraw, accurate representation of Gaussian shape.
*   **Limitations:** More complex vertex shader computation than isotropic rendering. Requires careful handling of perspective projection and culling.
*   **When to use:** When high visual fidelity is required and the hardware can handle the increased vertex shader complexity. Suitable for real-time rendering on modern GPUs.
*   **When not to use:** On very low-end hardware where the overhead of eigen-decomposition is prohibitive, or when isotropic approximation is sufficient.

## Background
Anisotropic Gaussian Splatting Projection is based on the Elliptical Weighted Average (EWA) method, originally developed for volume rendering and texture mapping [S2, S3, unofficial]. It was adapted for 3D Gaussian Splatting to accurately project 3D Gaussians onto the 2D screen plane. The technique is implemented in various real-time renderers, including those using DirectX 12 and WebGPU [S2, S3, unofficial]. It is a key component in modern 3D Gaussian Splatting rendering pipelines, enabling efficient and high-quality visualization of large-scale 3D scenes [S1, unofficial].

## Sources
[S1] Explore: Gaussian splatting, OpenUSD, AI world generation, volumetric video — study, https://github.com/sceneview/sceneview/issues/4023, fetched 2026-10-27 (unofficial)
[S2] mogmog-0110/realtime-gaussian-splatting, https://github.com/mogmog-0110/realtime-gaussian-splatting, fetched 2026-11-03 (unofficial)
[S3] keyboardspecialist/livewire, https://github.com/keyboardspecialist/livewire, fetched 2026-11-08 (unofficial)
