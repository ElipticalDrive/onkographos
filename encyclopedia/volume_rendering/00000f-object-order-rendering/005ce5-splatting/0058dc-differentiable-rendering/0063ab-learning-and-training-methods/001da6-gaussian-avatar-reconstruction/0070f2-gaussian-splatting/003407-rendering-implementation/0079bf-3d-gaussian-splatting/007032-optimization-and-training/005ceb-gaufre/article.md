# GauFRe

Also called: Gaussian Deformation Fields

## Overview
GauFRe is a method for real-time dynamic novel view synthesis using deformable 3D Gaussians [S2]. It solves the problem of reconstructing non-rigid dynamic scenes from monocular video by explicitly modeling temporal deformations of a canonical Gaussian primitive set [S2]. Unlike backward-warping deformation fields used in NeRFs, GauFRe uses a forward-warping deformation field, which is more efficient for explicit primitive-based systems because it predicts the deformed primitive state at a specific time rather than querying a canonical space for every ray sample [S2]. It further decouples static and dynamic regions using a GS-specific static component [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A sequence of monocular RGB images of a dynamic scene, along with camera poses (intrinsic $K$ and extrinsic $V$) and time stamps $t$ [S2].
*   **Outputs:** A rendered image for a given camera pose and time $t$, and the optimized parameters of the Gaussian primitives and deformation field [S2].

**Data Structures:**
The scene is represented by two sets of 3D Gaussians:
1.  **Deformable Set (Dynamic):** A set of $N_d$ Gaussians residing in a canonical space [S2]. Each Gaussian $i$ has attributes:
    *   Position: $x_i \in \mathbb{R}^3$ [S2].
    *   Covariance: $\Sigma_i \in \mathbb{R}^{3\times3}$, factored into rotation $R_i$ and scaling $s_i$ [S2].
    *   Density: $\sigma_i \in \mathbb{R}$ [S2].
    *   Color: $c_i$, represented by $m$-order spherical harmonics [S2].
2.  **Static Set (Non-deforming):** A set of $N_s$ Gaussians initialized around SfM-derived 3D points [S2]. These Gaussians do not deform over time [S2].

The deformation is modeled by a time-dependent forward-warping deformation field (DF), implemented as an MLP [S1][S2]. The MLP takes the canonical position $x_i$ and time $t$ as input and outputs delta values for scaling and rotation [S1][S2].

**Formulas:**
*   **Covariance Factorization:** To ensure positive semi-definiteness, the covariance matrix is factored as [S2]:
    $$ \Sigma_i = R_i \text{Exp}(s_i) \text{Exp}(s_i)^T R_i^T $$
    where $\text{Exp}(s_i)$ is a diagonal matrix with entries $e^{s_{i,k}}$, and $R_i$ is derived from a unit-length quaternion $q_i \in \mathbb{R}^4$ [S2].
*   **Deformation Field Output:** The MLP predicts deltas $\Delta s_i$ and $\Delta q_i$ (or rotation delta) for the scaling and rotation [S1][S2].
*   **Attribute Update:** The deformed scaling $s'_i$ and rotation $R'_i$ at time $t$ are computed by applying exponential and normalization operations to the deltas added to the canonical values [S1][S2]:
    $$ s'_i = \text{Exp}(s_i + \Delta s_i) $$
    $$ R'_i = \text{Normalize}(R_i + \Delta R_i) $$
*   **Screen-space Projection:** Given camera view transformation $V$ and projection matrix $K$, the 2D covariance $\Sigma'_i$ and projected mean $u_i$ are [S2]:
    $$ u_i = K V x_i $$
    $$ \Sigma'_i = J V \Sigma_i V^T J^T $$
    where $J$ is the Jacobian of the projection matrix $K$ [S2].

**Algorithm Steps:**
1.  **Initialization:**
    *   Initialize the position $x_i$ of the Gaussians using a 3D point cloud obtained from Structure-from-Motion (SfM) or random initialization [S2].
    *   Randomly initialize the point cloud into dynamic point clouds and static point clouds [S1][S3, unofficial].
    *   Initialize the static Gaussians around SfM-derived 3D points [S2].
2.  **Deformation Prediction:**
    *   For each Gaussian $i$ in the deformable set, input its canonical position $x_i$ and the current time $t$ into the deformation field MLP [S2].
    *   The MLP outputs delta values $\Delta s_i$ and $\Delta R_i$ (or quaternion delta) [S1][S2].
3.  **Attribute Update:**
    *   Compute the deformed scaling $s'_i$ by adding $\Delta s_i$ to the canonical scaling $s_i$ and applying the exponential operation [S1][S2].
    *   Compute the deformed rotation $R'_i$ by adding the rotation delta to the canonical rotation $R_i$ and applying normalization [S1][S2].
    *   Construct the deformed covariance $\Sigma'_i$ using the updated $s'_i$ and $R'_i$ [S2].
4.  **Rendering:**
    *   Project the deformed Gaussians (both dynamic and static) to screen space using the camera parameters $V$ and $K$ [S2].
    *   Rasterize the 2D Gaussians using elliptical weighted average splatting [S2].
5.  **Optimization:**
    *   Optimize the entire system (canonical Gaussian attributes, static Gaussian attributes, and deformation field MLP) end-to-end using a self-supervised rendering loss [S2].
    *   Periodically clone, split, and prune Gaussians to balance quality and computational resources [S2].
    *   Note: [S1] states that for stable training, static 3DGS is optimized first and then the deformation field is optimized, whereas [S2] states the method is optimized end-to-end.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import numpy as np

def normalize_quaternion(q):
    return q / np.linalg.norm(q)

def quaternion_to_rotation_matrix(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
    ])

def diag(v):
    return np.diag(v)

def jacobian_of_projection(K, x_cam):
    z = x_cam[2]
    return (1.0 / z) * K[:, :3]

def rasterize_splatting(gaussians, width, height):
    return np.zeros((height, width, 3))

def forward_gaussian_deformation(canonical_gaussians, static_gaussians, time, deformation_mlp, V, K):
    """
    canonical_gaussians: list of dicts with keys 'x' (3,), 's' (3,), 'q' (4,), 'sigma' (float), 'c' (vector)
    static_gaussians: list of dicts with keys 'x' (3,), 'Sigma' (3x3), 'sigma' (float), 'c' (vector)
    deformation_mlp: callable(x, t) -> (delta_s (3,), delta_q (4,))
    V: 4x4 view matrix, K: 3x4 projection matrix
    """
    deformed_gaussians = []

    for g in canonical_gaussians:
        # 1. Predict deltas for scaling and rotation
        delta_s, delta_q = deformation_mlp(g['x'], time)

        # 2. Update scaling: apply exponential to canonical scaling + delta
        new_s = [math.exp(s + ds) for s, ds in zip(g['s'], delta_s)]

        # 3. Update rotation: normalize quaternion sum
        new_q = normalize_quaternion(g['q'] + delta_q)

        # 4. Construct deformed covariance
        R = quaternion_to_rotation_matrix(new_q)
        S = diag(new_s)
        Sigma = R @ S @ S.T @ R.T

        # 5. Project to screen space
        # Mean projection: u = K V x
        u = K @ (V @ g['x'])

        # Covariance projection: Sigma' = J V Sigma V^T J^T
        J = jacobian_of_projection(K, V @ g['x'])
        Sigma_prime = J @ (V @ Sigma @ V.T) @ J.T

        deformed_gaussians.append({'x': g['x'], 'u': u, 'Sigma': Sigma_prime, 'sigma': g['sigma'], 'c': g['c']})

    for g in static_gaussians:
        # Static Gaussians do not deform
        u = K @ (V @ g['x'])
        J = jacobian_of_projection(K, V @ g['x'])
        Sigma_prime = J @ (V @ g['Sigma'] @ V.T) @ J.T
        deformed_gaussians.append({'x': g['x'], 'u': u, 'Sigma': Sigma_prime, 'sigma': g['sigma'], 'c': g['c']})

    # Rasterize using elliptical weighted average splatting
    image = rasterize_splatting(deformed_gaussians, width, height)
    return image
```

**Parameters:**
*   Training time: Approximately 20 minutes for real-world scenes [S2].
*   Rendering performance: 96 FPS on an RTX 3090 GPU at 480x270 resolution [S2].

**Edge Cases and Pitfalls:**
*   **Static Regions:** Dynamic scenes often contain large static parts, and handling these separately increases reconstruction quality [S2].
*   **Optimization Stability:** Directly optimizing scaling and rotation can be unstable [S1]. Applying exponential to scaling and normalization to rotation after adding MLP deltas ensures convenient and reasonable optimization [S1].
*   **Backward vs. Forward Warping:** Using backward-warping in primitive-based systems is inefficient because the status of all primitives at a timestep must be known at once to render a ray [S2]. Forward-warping avoids this by explicitly predicting the deformed state [S2].

## Subtopics

### Foreground Gaussian Scale Residual Learning
A variant that initializes 3D Gaussian scales using KNN distances and learns scale residuals from volume latent features via a decoder to improve convergence and model capacity [S4]. It initializes the scale vector $\mathbf{s}_{init}$ using the average distance of $K$ nearest neighbors via the KNN algorithm, decodes the scale residual $\Delta \mathbf{s}$ from volume latent feature $\mathbf{f}_i$ using a decoder $\mathcal{D}_{cov}$, and computes the final scale $\mathbf{s} = \mathbf{s}_{init} + \Delta \mathbf{s}$ [S4]. It uses a 3D vector $\mathbf{s}$ for scaling and a quaternion $\mathbf{q}$ for rotation separately to allow independent optimization [S4].

## Operating characteristics
*   **Time Complexity:** Optimization takes approximately 20 minutes for real-world scenes, which is significantly faster than NeRF-based methods that take hours [S2].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Achieves 96 FPS real-time rendering on an RTX 3090 GPU at 480x270 resolution [S2].
*   **Quality:** On the D-NeRF dataset, GauFRe achieves a PSNR of 34.80, SSIM of 0.985, and LPIPS of 0.028 [S1].
*   **Strengths:** Real-time rendering, efficient optimization, explicit modeling of non-rigid transformations, decoupling of static and dynamic regions [S2].
*   **Limitations:** Requires SfM initialization for static components [S2]. Performance is measured at a specific resolution (480x270) [S2].

## Background
GauFRe (Gaussian Deformation Fields) was proposed to address the challenge of high-quality 3D reconstruction of dynamic scenes from monocular video [S2]. It builds on 3D Gaussian Splatting [S2] and introduces a forward-warping deformation field to model non-rigid transformations [S2]. The method was shown to achieve competitive results with higher efficiency compared to previous state-of-the-art NeRF and Gaussian-based methods [S2].

## Sources
[S1] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S2] GauFRe: Gaussian Deformation Fields for Real-Time Dynamic Novel View Synthesis, https://doi.org/10.1109/wacv61041.2025.00262, fetched 2026-10-26
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S4] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
