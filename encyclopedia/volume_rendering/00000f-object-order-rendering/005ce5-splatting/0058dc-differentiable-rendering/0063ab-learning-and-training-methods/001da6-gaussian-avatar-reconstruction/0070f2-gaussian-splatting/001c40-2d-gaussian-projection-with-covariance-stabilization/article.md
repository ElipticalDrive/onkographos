# 2D Gaussian Projection with Covariance Stabilization

Also called: 2D Gaussian Projection, 3D Gaussian Projection, 3D to 2D Projection in Gaussian Splatting, EWA Projection, Elliptical Weighted Average projection, Gaussian Projection, Linearized 2D Gaussian Projection, Splat Projection

## Overview
2D Gaussian Projection with Covariance Stabilization transforms a 3D Gaussian primitive (defined by a mean and a covariance matrix) into a 2D elliptical footprint on the image plane, enabling efficient rasterization via alpha blending [S1, unofficial][S3, unofficial]. It solves the problem of rendering millions of anisotropic 3D probability distributions in real-time by approximating the non-linear perspective projection with a local affine transformation, thereby preserving the Gaussian form in screen space [S3, unofficial][S5, unofficial]. It sets itself apart from sibling methods like [Render Means](2070-render-means.md) by computing the full screen-space covariance for elliptical splatting rather than treating primitives as point sprites, and from [Optimal Gaussian Splatting Projection](3311-optimal-gaussian-splatting-projection.md) by using a fixed image plane approximation rather than per-primitive tangent planes [S1, unofficial][S3, unofficial].

## How it works
**Inputs:**
*   $M$ 3D Gaussians, each defined by:
    *   Mean $\mu_w \in \mathbb{R}^3$ (world coordinates) [S10, unofficial].
    *   Rotation quaternion $q \in \mathbb{R}^4$ (normalized) [S8, unofficial].
    *   Scale vector $s \in \mathbb{R}^3$ (log-space, i.e., actual scale is $\exp(s)$) [S8, unofficial].
    *   Opacity $\alpha \in [0, 1]$.
    *   Spherical Harmonic (SH) coefficients $h$ for view-dependent color [S8, unofficial].
*   Camera parameters:
    *   View matrix $V \in \mathbb{R}^{4 \times 4}$ (world to camera) [S1, unofficial].
    *   Projection matrix $P \in \mathbb{R}^{4 \times 4}$ (camera to clip) [S1, unofficial].
    *   Image dimensions $W, H$ (pixels).
    *   Focal lengths $f_x, f_y$ (pixels).

**Outputs:**
*   A list of projected splats, each containing:
    *   Screen mean $\mu_{2D} \in \mathbb{R}^2$ [S1, unofficial].
    *   Screen covariance $\Sigma_{2D} \in \mathbb{R}^{2 \times 2}$ [S2, unofficial].
    *   Inverse covariance $\Sigma_{2D}^{-1}$ (conic) [S2, unofficial].
    *   Depth $z_c$ (camera space).
    *   Bounding box (AABB) in screen space.
    *   Color and opacity.

**Data Structures:**
The 3D covariance $\Sigma$ is stored implicitly as quaternion $q$ and scale $s$ to ensure positive semi-definiteness during optimization [S1, unofficial][S8, unofficial]. The 2D covariance $\Sigma_{2D}$ is stored as a symmetric $2 \times 2$ matrix, often flattened to 3 elements $(\sigma_{00}, \sigma_{01}, \sigma_{11})$ or its inverse (conic) $(a, b, d)$ for the equation $ax^2 + 2bxy + dy^2$ [S2, unofficial][S8, unofficial].

**Steps:**

1.  **Reconstruct 3D Covariance:**
    Compute the $3 \times 3$ covariance matrix $\Sigma$ from the quaternion $q$ and scale $s$ [S1, unofficial][S8, unofficial]:
    $$ R = \text{Matrix}(q) $$
    $$ S = \text{diag}(\exp(s_0), \exp(s_1), \exp(s_2)) $$
    $$ \Sigma = R S S^\top R^\top $$

2.  **Transform to Camera Space:**
    Transform the mean and covariance to camera space using the view matrix $V$ [S1, unofficial][S8, unofficial]:
    $$ \mu_c = V_{3 \times 3} \mu_w + V_{3 \times 1} $$
    $$ \Sigma_c = V_{3 \times 3} \Sigma V_{3 \times 3}^\top $$
    Note: Translation in $V$ affects the mean but not the covariance [S1, unofficial].

3.  **Compute Jacobian:**
    Compute the $2 \times 3$ Jacobian $J$ of the perspective projection at $\mu_c = (x_c, y_c, z_c)$ [S1, unofficial][S3, unofficial][S8, unofficial]:
    $$ J = \begin{bmatrix} \frac{f_x}{z_c} & 0 & -\frac{f_x x_c}{z_c^2} \\ 0 & \frac{f_y}{z_c} & -\frac{f_y y_c}{z_c^2} \end{bmatrix} $$
    *Note: Some sources define $J$ with negative signs depending on coordinate system handedness; the magnitude determines the scaling [S1, unofficial][S8, unofficial].*

4.  **Project Covariance (Linearization):**
    Approximate the 2D screen-space covariance $\Sigma_{2D}$ using the first-order Taylor expansion (affine approximation) [S1, unofficial][S3, unofficial][S8, unofficial]:
    $$ \Sigma_{2D} = J \Sigma_c J^\top $$
    This yields a $2 \times 2$ symmetric matrix [S1, unofficial].

5.  **Covariance Stabilization (Low-Pass Filter):**
    Add a small constant $\epsilon_{2d}$ to the diagonal elements of $\Sigma_{2D}$ to prevent singularities and aliasing when the Gaussian projects to a very small size [S2, unofficial][S4, unofficial][S5, unofficial]:
    $$ \Sigma_{2D} \leftarrow \Sigma_{2D} + \epsilon_{2d} I $$
    Typical value: $\epsilon_{2d} = 0.3$ [S2, unofficial][S5, unofficial].

6.  **Compute Screen Mean:**
    Project the camera-space mean $\mu_c$ to 2D screen coordinates [S1, unofficial][S8, unofficial]:
    $$ u = f_x \frac{x_c}{z_c} + c_x $$
    $$ v = f_y \frac{y_c}{z_c} + c_y $$
    $$ \mu_{2D} = (u, v) $$
    where $c_x, c_y$ are principal point offsets (typically $W/2, H/2$) [S8, unofficial].

7.  **Compute Inverse Covariance (Conic):**
    Compute the inverse of the stabilized $\Sigma_{2D}$ for efficient evaluation in the fragment shader [S2, unofficial]:
    $$ \det = \Sigma_{2D,00} \Sigma_{2D,11} - \Sigma_{2D,01}^2 $$
    If $\det \le 0$, cull the splat [S2, unofficial].
    $$ \Sigma_{2D}^{-1} = \frac{1}{\det} \begin{bmatrix} \Sigma_{2D,11} & -\Sigma_{2D,01} \\ -\Sigma_{2D,01} & \Sigma_{2D,00} \end{bmatrix} $$

8.  **Compute Bounding Box:**
    Extract eigenvalues $\lambda_{1,2}$ and eigenvectors $e_1, e_2$ of $\Sigma_{2D}$ [S1, unofficial]:
    $$ \lambda_{1,2} = \frac{\text{tr}(\Sigma_{2D})}{2} \pm \sqrt{\frac{\text{tr}(\Sigma_{2D})^2}{4} - \det(\Sigma_{2D})} $$
    Define half-axes $b_1 = 3\sqrt{\lambda_1}e_1$ and $b_2 = 3\sqrt{\lambda_2}e_2$ (using $3\sigma$ cutoff) [S1, unofficial].
    Compute the AABB enclosing the parallelogram spanned by $\mu_{2D} \pm b_1 \pm b_2$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def project_gaussian(mu_w, q, s, alpha, V, fx, fy, cx, cy, eps2d=0.3):
    """
    Projects a single 3D Gaussian to 2D screen space.
    
    Args:
        mu_w: (3,) World space mean.
        q: (4,) Normalized quaternion (w, x, y, z).
        s: (3,) Log-scale.
        alpha: Float, opacity.
        V: (4,4) View matrix.
        fx, fy: Float, focal lengths in pixels.
        cx, cy: Float, principal point.
        eps2d: Float, stabilization constant.
        
    Returns:
        dict with 'mu_2d', 'cov2d', 'cov2d_inv', 'depth', 'bbox', 'alpha' or None if culled.
    """
    # 1. Reconstruct 3D Covariance
    # Convert quaternion to rotation matrix R
    w, x, y, z = q
    R = np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),       1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
        [2*(x*z - y*w),       2*(y*z + x*w),     1 - 2*(x**2 + y**2)]
    ])
    
    # Scale matrix S
    scale = np.exp(s)
    S = np.diag(scale)
    
    # Sigma = R * S * S^T * R^T
    RS = R @ S
    Sigma = RS @ RS.T
    
    # 2. Transform to Camera Space
    # Extract 3x3 rotation from View matrix
    R_cam = V[:3, :3]
    t_cam = V[:3, 3]
    
    mu_c = R_cam @ mu_w + t_cam
    Sigma_c = R_cam @ Sigma @ R_cam.T
    
    x_c, y_c, z_c = mu_c
    
    # Cull if behind camera
    if z_c <= 0.0:
        return None
        
    # 3. Compute Jacobian
    # J = d(u,v)/d(x,y,z) at mu_c
    # Using the form from [S1, unofficial][S8, unofficial]:
    # u = fx * x / z + cx, v = fy * y / z + cy
    # du/dx = fx/z, du/dz = -fx*x/z^2
    # dv/dy = fy/z, dv/dz = -fy*y/z^2
    
    J = np.array([
        [fx / z_c, 0,        -fx * x_c / (z_c**2)],
        [0,        fy / z_c, -fy * y_c / (z_c**2)]
    ])
    
    # 4. Project Covariance
    Sigma_2d = J @ Sigma_c @ J.T
    
    # 5. Stabilization
    Sigma_2d[0, 0] += eps2d
    Sigma_2d[1, 1] += eps2d
    
    # 6. Screen Mean
    u = fx * (x_c / z_c) + cx
    v = fy * (y_c / z_c) + cy
    mu_2d = np.array([u, v])
    
    # 7. Inverse Covariance
    det = Sigma_2d[0, 0] * Sigma_2d[1, 1] - Sigma_2d[0, 1]**2
    if det <= 0.0:
        return None
        
    inv_det = 1.0 / det
    cov2d_inv = np.array([
        [Sigma_2d[1, 1] * inv_det, -Sigma_2d[0, 1] * inv_det],
        [-Sigma_2d[0, 1] * inv_det, Sigma_2d[0, 0] * inv_det]
    ])
    
    # 8. Bounding Box (3-sigma)
    # Eigen decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma_2d)
    # eigenvalues are sorted ascending, so lambda1 is smallest
    lambda1, lambda2 = eigenvalues[0], eigenvalues[1]
    e1, e2 = eigenvectors[:, 0], eigenvectors[:, 1]
    
    # Half axes
    b1 = 3.0 * np.sqrt(lambda1) * e1
    b2 = 3.0 * np.sqrt(lambda2) * e2
    
    # Corners of the bounding parallelogram
    corners = [
        mu_2d + b1 + b2,
        mu_2d + b1 - b2,
        mu_2d - b1 + b2,
        mu_2d - b1 - b2
    ]
    
    bbox = np.array([
        min(c[0] for c in corners),
        min(c[1] for c in corners),
        max(c[0] for c in corners),
        max(c[1] for c in corners)
    ])
    
    return {
        'mu_2d': mu_2d,
        'cov2d': Sigma_2d,
        'cov2d_inv': cov2d_inv,
        'depth': z_c,
        'bbox': bbox,
        'alpha': alpha
    }
```

## Subtopics

### [Adaptive Bounding Box Computation](1206-adaptive-bounding-box-computation.md)
Computes a tight, axis-aligned bounding box (AABB) for a 2D Gaussian splat based on a specific opacity threshold, replacing the loose circular bounding box used in original 3D Gaussian Splatting (3DGS). This method significantly reduces false-positive tile intersections and the resulting number of duplicated splat fragments during rasterization.

### [Render Means](2070-render-means.md)
Render Means is the simplest possible rendering mode for 3D Gaussian Splatting, where each Gaussian is represented by a single pixel at the location where its 3D mean projects onto the 2D image plane. It demonstrates the basic camera transformation pipeline (world → camera → image) and frustum culling without any rasterization complexity. Unlike its sibling [2D Gaussian Projection with Covariance Stabilization](1198-2d-gaussian-projection-with-covariance-stabilization.md), which computes screen-space covariance matrices for elliptical splatting, Render Means ignores shape and spread, treating Gaussians as point sprites.

### [Optimal Gaussian Splatting Projection](3311-optimal-gaussian-splatting-projection.md)
Optimal Gaussian Splatting Projection is a rendering method that minimizes projection error by projecting each 3D Gaussian onto a plane tangent to the line connecting the Gaussian mean to the camera center, rather than a fixed image plane. It sets itself apart from standard 3D-GS by using a unique tangent plane for each Gaussian based on its position relative to the camera, significantly reducing artifacts like blurriness and needle-like structures, particularly in wide-field-of-view or short focal length scenarios.

### [Projection Jacobian Computation](4272-projection-jacobian-computation.md)
Computes the $2 \times 3$ Jacobian matrix of the perspective projection function with respect to 3D coordinates, used for linearizing the projection of 3D Gaussians into screen space. It builds on [2D Gaussian Projection with Covariance Stabilization](1198-2d-gaussian-projection-with-covariance-stabilization.md), which computes the 2D screen-space covariance matrix and its inverse for a 3D Gaussian splat, ensuring numerical stability by adding a small epsilon to the diagonal to guarantee positive definiteness [G].

### [Per-Primitive Texture Mapping for Gaussian Splatting](8622-per-primitive-texture-mapping-for-gaussian-splatting.md)
Per-Primitive Texture Mapping for Gaussian Splatting assigns material properties as texture maps in the splat's local coordinate system rather than single attribute values per primitive, enabling higher-frequency spatial detail without increasing primitive count. It decouples geometry from appearance, allowing complex visual features and detailed normal maps to be captured within the existing Gaussian representation. This method differs from standard Gaussian Splatting by treating alpha-blending as a smoothing filter in a deferred rendering pipeline, which stabilizes the optimization of texture-sampled features and produces more cohesive results compared to shading directly on Gaussians.

### [3D Ellipsoid Projection](15723-3d-ellipsoid-projection.md)
3D Ellipsoid Projection is a Gaussian selection method that approximates the range of a 3D Gaussian as a sphere based on the maximum axis length of the Gaussian ellipsoid, projecting a cube onto each image slice. This yields identical 2D bounding boxes across all slices, which simplifies candidate sampling but causes redundant computation.

### [Rotationally Invariant Gaussian Splatting](18868-rotationally-invariant-gaussian-splatting.md)
Rotationally Invariant Gaussian Splatting is a volume rendering technique that uses a Gaussian weighting function to achieve rotational symmetry, thereby avoiding the need for separate integration for each new orientation in perspective projection. It sets itself apart from its siblings by providing a closed-form analytic solution for the 2D projection of a 3D Gaussian kernel, which simplifies the handling of varying orientations within a single frame.

### [Covariance Stabilization and Correction](19062-covariance-stabilization-and-correction.md)
This family modifies the 2D screen-space covariance matrix of a Gaussian primitive to ensure numerical stability or correct projection errors before rasterization. It sets itself apart from sibling methods by explicitly adjusting covariance entries via low-pass filtering with density preservation or linear regression, rather than relying on geometric bounding heuristics.

### [Candidate-Driven Projection and Gradient Storage](20076-candidate-driven-projection-and-gradient-storage.md)
Candidate-Driven Projection and Gradient Storage is a memory optimization technique for differentiable 3D Gaussian Splatting that restricts expensive projection and gradient accumulation to a subset of Gaussians likely to affect the current view. It reduces memory consumption proportional to the number of view candidates $n_v$ rather than the total Gaussian count, addressing the peak memory usage caused by storing full-model activation states and dense gradients. It builds on [2D Gaussian Projection with Covariance Stabilization](1198-2d-gaussian-projection-with-covariance-stabilization.md) by using conservative screening to avoid computing full rotated covariances and spherical harmonic colors for irrelevant primitives during the initial pass.

### [2D Gaussian Splatting Projection](20513-2d-gaussian-splatting-projection.md)
Projects 3D Gaussians into 2D image space to compute screen-space means, radii, depths, and ray transform matrices required for accumulation in 2D Gaussian Splatting. It differs from standard 3D Gaussian Splatting by explicitly computing the ray transform matrix $M$ for affine approximation of the projection, enabling efficient rasterization of elliptical splats.

### Ellipse Parameter Extraction
Extracts the semi-major/minor axes, rotation angle, and center position from a 2D covariance matrix (represented as a 3x3 matrix with the third row/col being 0 or ignored) [S4, unofficial].
*   **Semi-major axis:** $\sqrt{0.5 \cdot (\Sigma_{00} + \Sigma_{11} + \sqrt{(\Sigma_{00}-\Sigma_{11})^2 + 4\Sigma_{01}^2})}$ [S4, unofficial].
*   **Semi-minor axis:** $\sqrt{0.5 \cdot (\Sigma_{00} + \Sigma_{11} - \sqrt{(\Sigma_{00}-\Sigma_{11})^2 + 4\Sigma_{01}^2})}$ [S4, unofficial].
*   **Rotation:** Computed using half-angle identities on covariance elements, with sign adjustments based on $\Sigma_{01}$ and $\Sigma_{00}-\Sigma_{11}$ [S4, unofficial].
*   **Pitfall:** If the discriminant ($\Sigma_{00}\Sigma_{11} - \Sigma_{01}^2$) is zero, the inverse is undefined [S4, unofficial].

### Skip Zero-Jacobian Matrix Multiplication
An optimization in the projection stage that skips multiplications involving zero elements in the Jacobian matrix, reducing computation by 52.53% compared to the original 3DGS projection step [S13]. It increases throughput from 35.94% to 75.70% (2.11× gain), raising FPS from 46.4 to 97.7 at 1080p [S13].

### Projection and Local-Error Sampling
Local MSE is defined as the mean value of the pixel-wise RGB MSE map within a 5x5-pixel neighborhood centered on each projected location [S14]. Sampled local errors are used to characterize coarse spatial associations between projected Gaussian-center locations and local image-space errors [S14]. Pitfalls include excluding Gaussians with non-positive depth or projections outside image boundaries, and clipping neighborhoods intersecting image boundaries [S14].

## Operating characteristics
*   **Time Complexity:** $O(M)$ for projection of $M$ Gaussians, assuming constant-time matrix operations [G]. Sorting is $O(M \log M)$ or $O(M)$ with bucket sort [G]. Rasterization is proportional to the number of covered pixels and splats [G].
*   **Memory Complexity:** $O(M)$ to store projected splat attributes [G].
*   **Performance:** Enables real-time rendering (e.g., 134 fps on Mip-NeRF360) by avoiding ray marching [S3, unofficial]. The closed-form pipeline sacrifices negligible global geometric accuracy to unlock immense computational speed [S3, unofficial].
*   **Strengths:** Closed-form solution, differentiable, highly optimized for GPU/CPU parallelization.
*   **Limitations:** Approximation error increases with distance from the centroid and with extreme perspective distortion. The $3\sigma$ bounding box can be loose for highly anisotropic Gaussians, leading to overdraw [S1, unofficial].
*   **When to use:** Standard real-time rendering of 3D Gaussian Splatting scenes [G].
*   **When not to use:** When high geometric fidelity is required for very large, distant Gaussians (consider [Optimal Gaussian Splatting Projection](3311-optimal-gaussian-splatting-projection.md)) or when memory is extremely constrained (consider [Candidate-Driven Projection](20076-candidate-driven-projection-and-gradient-storage.md)) [G].

## Background
The method originates from Elliptical Weighted Average (EWA) Volume Splatting by Zwicker et al. (2002), which introduced the closed-form projection of anisotropic 3D Gaussians to 2D elliptical footprints using local affine approximation [S3, unofficial][S7, unofficial]. It was adopted by 3D Gaussian Splatting (3DGS) by Kerbl et al. (2023) as the core rendering primitive, allowing for real-time differentiable rendering of explicit Gaussian primitives [S3, unofficial]. The covariance stabilization (adding $\epsilon$ to the diagonal) is a practical addition to prevent numerical instability during optimization and rendering [S2, unofficial][S5, unofficial].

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
[S11] https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md, https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md, fetched 2026-10-30
[S12] KHR_gaussian_splatting, https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting, fetched 2026-10-30
[S13] A 129 FPS Full HD Real-Time Accelerator for 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2026.3683714, fetched 2026-10-27
[S14] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
