# 2D Gaussian Projection with Covariance Stabilization

Also called: 2D Gaussian Projection, 3D Gaussian Projection, 3D to 2D Projection in Gaussian Splatting, EWA Projection, Elliptical Weighted Average projection, Gaussian Projection, Linearized 2D Gaussian Projection, Splat Projection

## Overview
This method projects an anisotropic 3D Gaussian primitive onto the 2D image plane to generate a screen-space elliptical footprint (splat) for rasterization [S1, S3, unofficial]. It solves the problem of rendering millions of 3D probability distributions efficiently by approximating the non-linear perspective projection with a local affine transformation, preserving the Gaussian form in 2D [S3, S5, unofficial].

## How it works
**Inputs:**
*   3D Gaussian mean $\boldsymbol{\mu}_{3D} \in \mathbb{R}^3$ and covariance $\boldsymbol{\Sigma}_{3D} \in \mathbb{R}^{3 \times 3}$ (symmetric positive semi-definite) [S1, S10, unofficial].
*   Camera view matrix $\mathbf{V}$ (rotation block $\mathbf{W} \in \mathbb{R}^{3 \times 3}$, translation $\mathbf{t} \in \mathbb{R}^3$) [S1, S8, unofficial].
*   Camera intrinsics: focal lengths $f_x, f_y$ (pixels), principal point $c_x, c_y$ (pixels) [S1, S8, unofficial].
*   Stabilization epsilon $\epsilon_{2d}$ (default $0.3$ [S2, S5, unofficial] or $0.01$ [S4, unofficial]).

**Outputs:**
*   2D mean $\boldsymbol{\mu}_{2D} \in \mathbb{R}^2$ (pixel coordinates) [S1, S8, unofficial].
*   2D covariance $\boldsymbol{\Sigma}_{2D} \in \mathbb{R}^{2 \times 2}$ (symmetric) [S1, unofficial].
*   Inverse 2D covariance (conic matrix) $\boldsymbol{\Sigma}_{2D}^{-1} \in \mathbb{R}^{2 \times 2}$ [S2, unofficial].
*   Bounding box or quad vertices for rasterization [S1, unofficial].

**Data Structures:**
The 2D covariance is stored as a symmetric $2 \times 2$ matrix [S1, unofficial].

**Steps:**

1.  **Reconstruct 3D Covariance (if stored as rotation/scale):**
    If $\boldsymbol{\Sigma}_{3D}$ is not explicitly stored, reconstruct it from quaternion $\mathbf{q}$ and scale vector $\mathbf{s}$:
    $$ \mathbf{R} = \text{QuaternionToMatrix}(\mathbf{q}) $$
    $$ \mathbf{S} = \text{diag}(\exp(s_0), \exp(s_1), \exp(s_2)) $$
    $$ \boldsymbol{\Sigma}_{3D} = \mathbf{R} \mathbf{S} \mathbf{S}^\top \mathbf{R}^\top $$
    [S1, S8, unofficial]

2.  **Transform to Camera Space:**
    Transform the mean and covariance from world space to camera space using the view matrix rotation $\mathbf{W}$ and translation $\mathbf{t}$:
    $$ \boldsymbol{\mu}_{cam} = \mathbf{W} \boldsymbol{\mu}_{3D} + \mathbf{t} $$
    $$ \boldsymbol{\Sigma}_{cam} = \mathbf{W} \boldsymbol{\Sigma}_{3D} \mathbf{W}^\top $$
    Let $\boldsymbol{\mu}_{cam} = (x_c, y_c, z_c)^\top$ [S1, S8, unofficial]. Note that $z_c$ must be positive (in front of camera) [S1, S8, unofficial].

3.  **Compute Jacobian:**
    Compute the $2 \times 3$ Jacobian $\mathbf{J}$ of the perspective projection at $\boldsymbol{\mu}_{cam}$:
    $$ \mathbf{J} = \begin{bmatrix} \frac{f_x}{z_c} & 0 & -\frac{f_x x_c}{z_c^2} \\ 0 & \frac{f_y}{z_c} & -\frac{f_y y_c}{z_c^2} \end{bmatrix} $$
    [S1, S8, unofficial]

4.  **Project Covariance:**
    Compute the unnormalized 2D covariance:
    $$ \boldsymbol{\Sigma}_{2D}^{\text{raw}} = \mathbf{J} \boldsymbol{\Sigma}_{cam} \mathbf{J}^\top $$
    [S1, S3, unofficial]

5.  **Stabilize Covariance:**
    Add $\epsilon_{2d}$ to the diagonal elements to ensure positive definiteness and prevent aliasing/singularities:
    $$ \boldsymbol{\Sigma}_{2D}[0,0] = \boldsymbol{\Sigma}_{2D}^{\text{raw}}[0,0] + \epsilon_{2d} $$
    $$ \boldsymbol{\Sigma}_{2D}[1,1] = \boldsymbol{\Sigma}_{2D}^{\text{raw}}[1,1] + \epsilon_{2d} $$
    $$ \boldsymbol{\Sigma}_{2D}[0,1] = \boldsymbol{\Sigma}_{2D}^{\text{raw}}[0,1] $$
    [S2, S5, unofficial]

6.  **Compute 2D Mean:**
    Apply perspective projection to the camera-space mean:
    $$ \mu_{2D, x} = f_x \frac{x_c}{z_c} + c_x $$
    $$ \mu_{2D, y} = f_y \frac{y_c}{z_c} + c_y $$
    [S1, S8, unofficial]

7.  **Compute Inverse Covariance:**
    Calculate the determinant:
    $$ \det = \boldsymbol{\Sigma}_{2D}[0,0] \boldsymbol{\Sigma}_{2D}[1,1] - \boldsymbol{\Sigma}_{2D}[0,1]^2 $$
    If $\det \le 0$, cull the splat [S2, unofficial].
    Compute the inverse:
    $$ \boldsymbol{\Sigma}_{2D}^{-1} = \frac{1}{\det} \begin{bmatrix} \boldsymbol{\Sigma}_{2D}[1,1] & -\boldsymbol{\Sigma}_{2D}[0,1] \\ -\boldsymbol{\Sigma}_{2D}[0,1] & \boldsymbol{\Sigma}_{2D}[0,0] \end{bmatrix} $$
    [S2, unofficial]

8.  **Compute Bounding Quad (Optional for Rasterization):**
    Compute eigenvalues $\lambda_{1,2}$ of $\boldsymbol{\Sigma}_{2D}$:
    $$ \lambda_{1,2} = \frac{\text{tr}(\boldsymbol{\Sigma}_{2D})}{2} \pm \sqrt{\frac{\text{tr}(\boldsymbol{\Sigma}_{2D})^2}{4} - \det} $$
    Compute unit eigenvectors $e_1, e_2$. Define half-axes $b_1 = 3\sqrt{\lambda_1}e_1$, $b_2 = 3\sqrt{\lambda_2}e_2$ (using $3\sigma$ cutoff) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_gaussian(mu_3d, cov_3d, view_rot, view_trans, fx, fy, cx, cy, eps2d=0.3):
    """
    Projects a 3D Gaussian to 2D screen space.
    
    Args:
        mu_3d: (3,) array, world space mean.
        cov_3d: (3, 3) array, world space covariance.
        view_rot: (3, 3) array, rotation part of view matrix.
        view_trans: (3,) array, translation part of view matrix.
        fx, fy: float, focal lengths in pixels.
        cx, cy: float, principal point offsets.
        eps2d: float, stabilization epsilon.
        
    Returns:
        mu_2d: (2,) array, screen space mean.
        cov2d_inv: (3,) array, conic matrix [a, b, d] for inverse covariance.
        depth: float, z-depth in camera space.
        cull: bool, True if splat should be discarded.
    """
    # Step 2: Transform to Camera Space
    mu_cam = view_rot @ mu_3d + view_trans
    cov_cam = view_rot @ cov_3d @ view_rot.T
    
    xc, yc, zc = mu_cam
    
    # Check depth
    if zc <= 0.0:
        return None, None, None, True

    # Step 3: Compute Jacobian
    inv_zc = 1.0 / zc
    inv_zc_sq = inv_zc * inv_zc
    
    J00 = fx * inv_zc
    J02 = -fx * xc * inv_zc_sq
    J11 = fy * inv_zc
    J12 = -fy * yc * inv_zc_sq
    
    # J is 2x3:
    # [[J00, 0,   J02],
    #  [0,   J11, J12]]
    
    # Step 4: Project Covariance
    # Sigma_2D = J @ Sigma_cam @ J.T
    # We compute this explicitly to avoid full matrix mult overhead if desired, 
    # but standard matmul is clear.
    
    # Let's compute row by row for clarity and efficiency
    # Row 0 of J @ Sigma_cam
    r0 = J00 * cov_cam[0, :] + J02 * cov_cam[2, :]
    # Row 1 of J @ Sigma_cam
    r1 = J11 * cov_cam[1, :] + J12 * cov_cam[2, :]
    
    # Sigma_2D[0,0] = r0 @ J.T[:,0] = r0[0]*J00 + r0[2]*J02
    # Sigma_2D[0,1] = r0 @ J.T[:,1] = r0[1]*J11 + r0[2]*J12
    # Sigma_2D[1,0] = r1 @ J.T[:,0] = r1[0]*J00 + r1[2]*J02
    # Sigma_2D[1,1] = r1 @ J.T[:,1] = r1[1]*J11 + r1[2]*J12
    
    cov2d_00 = r0[0] * J00 + r0[2] * J02
    cov2d_01 = r0[1] * J11 + r0[2] * J12
    cov2d_10 = r1[0] * J00 + r1[2] * J02 # Should equal cov2d_01
    cov2d_11 = r1[1] * J11 + r1[2] * J12
    
    # Step 5: Stabilize
    cov2d_00 += eps2d
    cov2d_11 += eps2d
    
    # Symmetrize (numerical noise might make 01 != 10)
    cov2d_01 = (cov2d_01 + cov2d_10) / 2.0
    
    # Step 6: Compute 2D Mean
    mu_2d_x = fx * (xc * inv_zc) + cx
    mu_2d_y = fy * (yc * inv_zc) + cy
    
    # Step 7: Compute Inverse Covariance
    det = cov2d_00 * cov2d_11 - cov2d_01 * cov2d_01
    
    if det <= 0.0:
        return None, None, None, True
        
    inv_det = 1.0 / inv_det
    
    # Conic matrix [a, b, d] corresponding to [[a, b], [b, d]]
    a = cov2d_11 * inv_det
    b = -cov2d_01 * inv_det
    d = cov2d_00 * inv_det
    
    return (mu_2d_x, mu_2d_y), (a, b, d), zc, False
```

## Subtopics

### [Adaptive Bounding Box Computation](1206-adaptive-bounding-box-computation.md)
Computes a tight AABB based on opacity threshold, reducing false-positive tile intersections compared to the circular/3-sigma box.

### [Render Means](2070-render-means.md)
Renders each Gaussian as a single pixel at its projected mean, ignoring spread.

### [Optimal Gaussian Splatting Projection](3311-optimal-gaussian-splatting-projection.md)
Projects onto a per-Gaussian tangent plane to reduce wide-FOV artifacts.

### [Projection Jacobian Computation](4272-projection-jacobian-computation.md)
Details the computation of the Jacobian matrix used in this method.

### [Per-Primitive Texture Mapping for Gaussian Splatting](8622-per-primitive-texture-mapping-for-gaussian-splatting.md)
Uses texture maps in local splat space, decoupling geometry from appearance.

### [3D Ellipsoid Projection](15723-3d-ellipsoid-projection.md)
Approximates 3D Gaussian range as a sphere for candidate sampling.

### [Rotationally Invariant Gaussian Splatting](18868-rotationally-invariant-gaussian-splatting.md)
Uses a closed-form analytic solution for rotational symmetry.

### [Covariance Stabilization and Correction](19062-covariance-stabilization-and-correction.md)
Family of methods adjusting covariance via low-pass filtering or regression.

### [Candidate-Driven Projection and Gradient Storage](20076-candidate-driven-projection-and-gradient-storage.md)
Memory optimization restricting projection to relevant Gaussians.

### [2D Gaussian Splatting Projection](20513-2d-gaussian-splatting-projection.md)
Explicitly computes ray transform matrix for affine approximation in 2D GS.

### [Canvas Expansion and Padding for Gaussian Projection](24520-canvas-expansion-and-padding-for-gaussian-projection.md)
Handles boundary artifacts with edge-replicated padding.

### Ellipse Parameter Extraction
Extracts semi-major/minor axes, rotation, and center from the 2D covariance matrix [S4, unofficial]. Compute semi-major axis $\sigma_x = \sqrt{0.5 (\Sigma_{00} + \Sigma_{11} + \sqrt{(\Sigma_{00}-\Sigma_{11})^2 + 4\Sigma_{01}^2})}$ and semi-minor $\sigma_y = \sqrt{0.5 (\Sigma_{00} + \Sigma_{11} - \sqrt{(\Sigma_{00}-\Sigma_{11})^2 + 4\Sigma_{01}^2})}$ [S4, unofficial]. Rotation components are derived via half-angle identities on covariance elements, with sign adjustments based on $\Sigma_{01}$ and $\Sigma_{00}-\Sigma_{11}$ [S4, unofficial]. Pitfall: Inverse is undefined if discriminant is zero [S4, unofficial].

### Skip Zero-Jacobian Matrix Multiplication
Optimization that skips projection for Gaussians with zero/negligible Jacobian determinant, reducing computation by 52.53% and increasing throughput to 75.70% FPS at 1080p [S13].

### Projection and Local-Error Sampling
Projects Gaussian centers to image space to characterize local MSE/SSIM errors in 5x5 neighborhoods, excluding non-positive depth or out-of-bounds projections [S14].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per Gaussian for projection (constant number of matrix-vector multiplications) [S3, unofficial].
*   **Memory Complexity:** $O(N)$ to store projected attributes (mean, conic, depth, color) [S2, unofficial].
*   **Performance:** Enables real-time rendering of millions of Gaussians (e.g., 134 fps on Mip-NeRF360) [S3, unofficial].
*   **Strengths:** Closed-form, differentiable, efficient GPU/CPU implementation via tile-based rasterization [S3, unofficial].
*   **Limitations:** Approximation error from linearization increases with distance from the centroid or extreme aspect ratios [S3, unofficial]. Singularities if $\det \le 0$ without stabilization [S2, unofficial].
*   **When to use:** Standard real-time 3DGS rendering [S3, unofficial].
*   **When not to use:** When high geometric accuracy at extreme wide FOVs is required [S1, unofficial].

## Background
Originally described by Zwicker et al. in 2002 for anti-aliased EWA Volume Splatting [S3, unofficial]. Reused by 3D Gaussian Splatting (3DGS) for the closed-form projection of 3D Gaussians, enabling real-time rendering by sacrificing negligible global geometric accuracy for speed [S3, S1, unofficial].

## Sources
[S1] 3D Gaussian Splatting in a Weekend, https://bfeldman.me/3dgs-weekend/, fetched 2026-10-26 (unofficial)
[S2] Tsplat – Run Gaussian splatting in your terminal, https://github.com/darshanmakwana412/tsplat, fetched 2026-10-26 (unofficial)
[S3] An Architectural Review of the 3D Gaussian Splatting Rendering Pipeline, https://doi.org/10.5281/zenodo.21739653, fetched 2026-10-26 (unofficial)
[S4] thomasantony/splat, https://github.com/thomasantony/splat, fetched 2026-10-27 (unofficial)
[S5] Fhz2346/3D-Gaussian-Splatting, https://github.com/Fhz2346/3D-Gaussian-Splatting, fetched 2026-10-27 (unofficial)
[S6] metin-yat/mini-splat, https://github.com/metin-yat/mini-splat, fetched 2026-10-28 (unofficial)
[S7] 3D Gaussian Splatting - Paper Explained, Training NeRFStudio, https://learnopencv.com/3d-gaussian-splatting/, fetched 2026-10-28 (unofficial)
[S8] 驚くほどキレイな三次元シーン復元、「3D Gaussian Splatting」を徹底的に解説する, https://qiita.com/scomup/items/d5790da25a846e645de1, fetched 2026-10-29 (unofficial)
[S9] AtomGS: Atomizing Gaussian Splatting for High-Fidelity Radiance Field, https://core.ac.uk/works/391753628, fetched 2026-10-30 (unofficial)
[S10] gsplat: An Open-Source Library for Gaussian Splatting, https://doi.org/10.48550/arXiv.2409.06765, fetched 2026-10-29 (unofficial)
[S11] https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md, fetched 2026-10-30
[S12] KHR_gaussian_splatting, https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting, fetched 2026-10-30
[S13] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S14] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
