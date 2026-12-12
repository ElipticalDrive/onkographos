# 2D Gaussian Projection with Covariance Stabilization

Also called: 2D Gaussian Projection, 3D Gaussian Projection, 3D to 2D Projection in Gaussian Splatting, EWA Projection, Elliptical Weighted Average projection, Gaussian Projection, Linearized 2D Gaussian Projection, Splat Projection

## Overview
This method projects an anisotropic 3D Gaussian primitive onto the 2D image plane to generate a screen-space Gaussian distribution (splat) for rasterization [S1, S3, unofficial]. It solves the problem of rendering millions of 3D probability distributions in real-time by approximating the non-linear perspective projection with a local affine transformation, thereby preserving the Gaussian form as a 2D ellipse [S3, S5, unofficial]. It sets itself apart from sibling methods like [Optimal Gaussian Splatting](3293-optimal-gaussian-splatting.md) by using a fixed image plane and standard perspective projection Jacobian, rather than tangent planes unique to each Gaussian [S1, unofficial].

## How it works
**Inputs:**
*   3D Gaussian parameters: mean $\boldsymbol{\mu} \in \mathbb{R}^3$, rotation quaternion $\mathbf{q}$, scale vector $\mathbf{s} \in \mathbb{R}^3$, opacity $\alpha$, and spherical harmonic coefficients $\mathbf{h}$ [S8, unofficial].
*   Camera parameters: View matrix $\mathbf{V}$, Projection matrix $\mathbf{P}$, image width $W$, height $H$ [S1, unofficial].

**Outputs:**
*   2D mean $\boldsymbol{\mu}_{2D} \in \mathbb{R}^2$ (pixel coordinates) [S1, unofficial].
*   2D covariance matrix $\boldsymbol{\Sigma}_{2D} \in \mathbb{R}^{2 \times 2}$ (screen space) [S1, unofficial].
*   Inverse 2D covariance (conic) $\boldsymbol{\Sigma}_{2D}^{-1}$ [S2, unofficial].
*   Bounding box (AABB) enclosing the projected splat [S2, unofficial].

**Data Structures:**
The projected Gaussian is stored in a struct containing:
*   `screen`: `Vec2` (pixel center $s_x, s_y$) [S2, unofficial].
*   `depth`: `f32` (camera-space $z_c$, positive in front) [S2, unofficial].
*   `cov2d_inv`: `Mat2` (inverse 2D covariance matrix) [S2, unofficial].
*   `bbox`: `[i32; 4]` (inclusive $x_0, y_0, x_1, y_1$) [S2, unofficial].
*   `color`: `Vec3` (RGB) [S2, unofficial].
*   `opacity`: `f32` ($[0, 1]$) [S2, unofficial].

**Steps:**

1.  **Reconstruct 3D Covariance:** Compute the $3 \times 3$ covariance matrix $\boldsymbol{\Sigma}$ from the quaternion $\mathbf{q}$ and scale $\mathbf{s}$ [S1, unofficial].
    $$ \boldsymbol{\Sigma} = \mathbf{R}\mathbf{S}\mathbf{S}^\top\mathbf{R}^\top $$
    Where $\mathbf{R}$ is the rotation matrix derived from $\mathbf{q}$, and $\mathbf{S} = \text{diag}(\exp(s_0), \exp(s_1), \exp(s_2))$ [S1, S8, unofficial].

2.  **Transform to Camera Space:** Extract the $3 \times 3$ rotation block $\mathbf{W}$ from the view matrix $\mathbf{V}$ (ignoring translation, as covariance describes spread) [S1, unofficial]. Transform the covariance:
    $$ \boldsymbol{\Sigma}_{cam} = \mathbf{W} \boldsymbol{\Sigma} \mathbf{W}^\top $$
    Transform the mean to camera space: $\boldsymbol{\mu}_{cam} = \mathbf{V}_{3\times3} \boldsymbol{\mu} + \mathbf{t}_{cam}$ [S8, unofficial].

3.  **Compute Jacobian:** Calculate the $2 \times 3$ Jacobian $\mathbf{J}$ of the perspective projection at $\boldsymbol{\mu}_{cam} = (x_c, y_c, z_c)$ [S1, unofficial].
    $$ \mathbf{J} = \begin{bmatrix} \frac{f_x}{z_c} & 0 & -\frac{f_x x_c}{z_c^2} \\ 0 & \frac{f_y}{z_c} & -\frac{f_y y_c}{z_c^2} \end{bmatrix} $$
    Where $f_x, f_y$ are focal lengths in pixels [S1, S3, S8, unofficial].

4.  **Project Covariance:** Compute the 2D covariance matrix $\boldsymbol{\Sigma}_{2D}$ using the affine approximation [S1, S3, unofficial]:
    $$ \boldsymbol{\Sigma}_{2D} = \mathbf{J} \boldsymbol{\Sigma}_{cam} \mathbf{J}^\top = \mathbf{J} \mathbf{W} \boldsymbol{\Sigma} \mathbf{W}^\top \mathbf{J}^\top $$
    Extract the top-left $2 \times 2$ block [S1, unofficial].

5.  **Covariance Stabilization:** Add a small epsilon $\epsilon_{2d}$ to the diagonal elements of $\boldsymbol{\Sigma}_{2D}$ to ensure positive definiteness and prevent aliasing [S2, S5, unofficial].
    $$ \boldsymbol{\Sigma}_{2D} \leftarrow \boldsymbol{\Sigma}_{2D} + \epsilon_{2d} \mathbf{I} $$
    Typical value: $\epsilon_{2d} = 0.3$ [S2, S5, unofficial].

6.  **Compute 2D Mean:** Project the camera-space mean to screen coordinates [S1, unofficial]:
    $$ \boldsymbol{\mu}_{2D} = \begin{bmatrix} f_x \frac{x_c}{z_c} + c_x \\ f_y \frac{y_c}{z_c} + c_y \end{bmatrix} $$
    Where $c_x, c_y$ are principal point offsets [S8, unofficial].

7.  **Compute Inverse Covariance:** Calculate $\boldsymbol{\Sigma}_{2D}^{-1}$ for rasterization [S2, unofficial]. For $\boldsymbol{\Sigma}_{2D} = \begin{bmatrix} a & b \\ b & d \end{bmatrix}$:
    $$ \det = ad - b^2 $$
    $$ \boldsymbol{\Sigma}_{2D}^{-1} = \frac{1}{\det} \begin{bmatrix} d & -b \\ -b & a \end{bmatrix} $$
    If $\det \le 0$, cull the splat [S2, unofficial].

8.  **Compute Bounding Box:** Compute eigenvalues $\lambda_{1,2}$ and eigenvectors of $\boldsymbol{\Sigma}_{2D}$ [S1, unofficial]. Define half-axes $b_1 = 3\sqrt{\lambda_1}\mathbf{e}_1$ and $b_2 = 3\sqrt{\lambda_2}\mathbf{e}_2$ [S1, unofficial]. Compute the four corners of the bounding quad as $\boldsymbol{\mu}_{2D} \pm b_1 \pm b_2$ [S1, unofficial]. Compute the axis-aligned bounding box (AABB) enclosing these corners for rasterization culling [S2, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def quaternion_to_rotation_matrix(q):
    """Convert quaternion (w, x, y, z) to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]
    ])

def project_gaussian(gaussian, camera):
    """
    gaussian: dict with keys 'mu' (3,), 'q' (4,), 's' (3,), 'alpha' (float)
    camera: dict with keys 'V' (4x4), 'P' (4x4), 'W' (int), 'H' (int)
    """
    # 1. Reconstruct 3D Covariance
    R = quaternion_to_rotation_matrix(gaussian['q'])
    S = np.diag(np.exp(gaussian['s']))
    Sigma_3d = R @ S @ S.T @ R.T
    
    # 2. Transform to Camera Space
    W_3x3 = camera['V'][:3, :3]
    Sigma_cam = W_3x3 @ Sigma_3d @ W_3x3.T
    mu_cam = W_3x3 @ gaussian['mu'] + camera['V'][:3, 3]
    
    x_c, y_c, z_c = mu_cam
    
    # 3. Compute Jacobian
    # Focal lengths derived from projection matrix P
    # Assuming standard OpenGL projection matrix structure
    fx = camera['P'][0, 0] * camera['W'] / 2
    fy = camera['P'][1, 1] * camera['H'] / 2
    cx = camera['P'][0, 2] * camera['W'] / 2
    cy = camera['P'][1, 2] * camera['H'] / 2
    
    J = np.array([
        [fx / z_c, 0,        -fx * x_c / (z_c**2)],
        [0,        fy / z_c, -fy * y_c / (z_c**2)]
    ])
    
    # 4. Project Covariance
    Sigma_2d = J @ Sigma_cam @ J.T
    
    # 5. Covariance Stabilization
    epsilon_2d = 0.3
    Sigma_2d[0, 0] += epsilon_2d
    Sigma_2d[1, 1] += epsilon_2d
    
    # 6. Compute 2D Mean
    mu_2d = np.array([
        fx * (x_c / z_c) + cx,
        fy * (y_c / z_c) + cy
    ])
    
    # 7. Compute Inverse Covariance
    det = Sigma_2d[0, 0] * Sigma_2d[1, 1] - Sigma_2d[0, 1]**2
    if det <= 0.0:
        return None # Cull splat
    
    inv_det = 1.0 / det
    Sigma_2d_inv = np.array([
        [Sigma_2d[1, 1] * inv_det, -Sigma_2d[0, 1] * inv_det],
        [-Sigma_2d[0, 1] * inv_det, Sigma_2d[0, 0] * inv_det]
    ])
    
    # 8. Compute Bounding Box
    # Eigen decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma_2d)
    # eigenvalues are sorted ascending, so lambda_1 is smallest
    lambda_1 = eigenvalues[0]
    lambda_2 = eigenvalues[1]
    e_1 = eigenvectors[:, 0]
    e_2 = eigenvectors[:, 1]
    
    # Half axes
    b1 = 3 * math.sqrt(lambda_1) * e_1
    b2 = 3 * math.sqrt(lambda_2) * e_2
    
    # Bounding box corners
    corners = [
        mu_2d + b1 + b2,
        mu_2d + b1 - b2,
        mu_2d - b1 + b2,
        mu_2d - b1 - b2
    ]
    
    x_min = min(c[0] for c in corners)
    x_max = max(c[0] for c in corners)
    y_min = min(c[1] for c in corners)
    y_max = max(c[1] for c in corners)
    
    bbox = [int(math.floor(x_min)), int(math.floor(y_min)), 
            int(math.ceil(x_max)), int(math.ceil(y_max))]
            
    return {
        'screen': mu_2d,
        'depth': z_c,
        'cov2d_inv': Sigma_2d_inv,
        'bbox': bbox,
        'opacity': gaussian['alpha']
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

### [Canvas Expansion and Padding for Gaussian Projection](24520-canvas-expansion-and-padding-for-gaussian-projection.md)
This method extends the input feature maps (RGB, depth, descriptors) with edge-replicated padding to handle boundary artifacts during the projection of 3D Gaussians onto a 2D canvas, while simultaneously defining a residual-based composition scheme for Gaussian attributes (scale, rotation, opacity, color) derived from a neural network predictor. It sets itself apart from standard splatting by decoupling the geometric projection (handled by the parent [2D Gaussian Projection with Covariance Stabilization](1198-2d-gaussian-projection-with-covariance-stabilization.md)) from the attribute generation, using a bounded sigmoid multiplier for scales and linear residuals for rotation to ensure numerical stability and smooth gradients.

### Ellipse Parameter Extraction
Extracts the semi-major/minor axes, rotation angle, and center position from a 2D covariance matrix (represented as a 3x3 matrix with the third row/col being 0 or ignored) [S4, unofficial].
*   **Steps:** Compute semi-major axis: $\sqrt{0.5 \cdot (cov_{00} + cov_{11} + \sqrt{(cov_{00}-cov_{11})^2 + 4cov_{01}^2})}$ [S4, unofficial]. Compute semi-minor axis: $\sqrt{0.5 \cdot (cov_{00} + cov_{11} - \sqrt{(cov_{00}-cov_{11})^2 + 4cov_{01}^2})}$ [S4, unofficial]. Compute rotation components $j$ (sin) and $k$ (cos) using half-angle identities [S4, unofficial]. Adjust signs based on $cov_{01}$ and $cov_{00}-cov_{11}$ [S4, unofficial]. Swap $j$ and $k$ if $cov_{00} - cov_{11} < 0$ [S4, unofficial]. Compute center by solving the linear system from partial derivatives of the implicit ellipse equation [S4, unofficial].
*   **Pitfall:** If the discriminant ($cov_{00}cov_{11} - cov_{01}^2$) is zero, the inverse is undefined [S4, unofficial].

### Skip Zero-Jacobian Matrix Multiplication
An optimization in the projection stage that skips multiplications involving zero elements in the Jacobian matrix, reducing computation by 52.53% compared to the original 3DGS projection step [S13]. It skips projection-side computation for Gaussians whose Jacobian determinant is zero or negligible [S13]. This increases throughput from 35.94% to 75.70% (2.11× gain), raising FPS from 46.4 to 97.7 at 1080p [S13].

### Projection and Local-Error Sampling
Local MSE is defined as the mean value of the pixel-wise RGB MSE map within a 5x5-pixel neighborhood centered on each projected location [S14]. Local SSIM error is defined as the mean value of the 1-SSIM map within a 5x5-pixel neighborhood centered on each projected location [S14]. Sampled local errors are not attributed to individual Gaussians as their rendering errors, but are used to characterize coarse spatial associations between projected Gaussian-center locations and local image-space errors [S14].
*   **Steps:** Project Gaussian centers onto a representative test image using estimated camera intrinsic and extrinsic parameters [S14]. Round projected coordinates to the nearest integer pixel [S14].
*   **Pitfall:** Exclude Gaussians with non-positive depth in the camera coordinate system or projections outside the image boundaries [S14]. Clip neighborhoods intersecting the image boundary to the valid image area [S14].

## Operating characteristics
*   **Time Complexity:** $O(N)$ for projection of $N$ Gaussians, dominated by matrix multiplications and eigen-decomposition per splat [S1, S3, unofficial].
*   **Memory Complexity:** $O(N)$ to store projected parameters (mean, covariance, inverse, bbox) [S2, unofficial].
*   **Performance:** Enables real-time rendering of millions of Gaussians (e.g., 134 fps on Mip-NeRF360) by avoiding ray marching [S3, unofficial].
*   **Strengths:** Closed-form projection allows efficient GPU rasterization; differentiable for training [S3, unofficial].
*   **Limitations:** Approximation error from local affine assumption; requires careful handling of perspective divide singularities (e.g., $z_c \to 0$) [S3, unofficial].
*   **When to use:** Real-time rendering of 3D Gaussian Splatting scenes [S3, unofficial].
*   **When not to use:** When high geometric accuracy is required for large Gaussians far from the centroid, as the linear approximation degrades [S3, unofficial].

## Background
Originally described by Zwicker et al. in 2002 for anti-aliased splatting (EWA Volume Splatting) [S3, unofficial]. It was reused by 3D Gaussian Splatting (3DGS) for the closed-form projection of 3D Gaussians, enabling real-time differentiable rendering [S3, unofficial].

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
