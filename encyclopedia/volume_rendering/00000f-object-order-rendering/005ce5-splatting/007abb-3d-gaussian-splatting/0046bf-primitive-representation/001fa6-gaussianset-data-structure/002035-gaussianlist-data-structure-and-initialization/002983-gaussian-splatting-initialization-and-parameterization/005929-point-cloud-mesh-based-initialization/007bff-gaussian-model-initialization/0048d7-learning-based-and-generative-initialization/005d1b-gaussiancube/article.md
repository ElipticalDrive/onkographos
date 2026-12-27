# GaussianCube

Also called: Differentiable 3D Gaussian Splatting, GaussianCube representation

## Overview
GaussianCube is a scene representation method that uses an unstructured, explicit set of 3D Gaussians to achieve real-time radiance field rendering [S1, unofficial]. It solves the high computational cost and noise of continuous volumetric ray-marching in NeRFs by replacing them with differentiable, anisotropic splats that are rasterized efficiently [S1, unofficial]. Unlike NeRFs which rely on expensive random sampling, or point-based solutions requiring Multi-View Stereo (MVS) data, GaussianCube achieves high-quality results using only Structure-from-Motion (SfM) points as input, enabling flexible geometry creation and destruction during optimization [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A set of images of a static scene and corresponding camera poses calibrated via Structure-from-Motion (SfM), which produces a sparse point cloud [S1, unofficial].
*   **Output:** A rendered image $C$ and gradients for optimizing Gaussian parameters (position, covariance, opacity, spherical harmonics coefficients) [S1, unofficial].

**Data Structures**
Each 3D Gaussian $i$ in the set is defined by the following parameters:
1.  **Position:** Mean vector $\mu_i \in \mathbb{R}^3$ in world space [S1, unofficial].
2.  **Covariance:** A 3D covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$, parameterized for optimization to ensure positive semi-definiteness:
    *   **Scale:** A 3D vector $s_i \in \mathbb{R}^3$ (stored as unconstrained values, exponentiated during use) [S1, unofficial].
    *   **Rotation:** A unit quaternion $q_i \in \mathbb{R}^4$ (normalized during use) [S1, unofficial].
    *   The rotation matrix $R_i$ is derived from $q_i$, and the scaling matrix $S_i$ is derived from $s_i$. The covariance is computed as $\Sigma = RSS^T R^T$ [S1, unofficial].
3.  **Opacity:** A scalar $\alpha_i \in (0, 1)$, constrained via a sigmoid activation function applied to an unconstrained learnable value [S1, unofficial].
4.  **Color:** Spherical Harmonics (SH) coefficients representing directional color $\mathbf{c}_i$ [S1, unofficial].

**Numbered Steps**
1.  **Initialization:**
    *   Initialize the set of 3D Gaussians using the sparse point cloud produced by SfM [S1, unofficial].
    *   For each point, estimate the initial covariance matrix as an isotropic Gaussian where the axes lengths are equal to the mean distance to the three closest neighboring points [S1, unofficial].
    *   Initialize 3D position, opacity, anisotropic covariance, and spherical harmonic (SH) coefficients [S1, unofficial].
2.  **Optimization Loop (Interleaved):**
    *   **Forward Pass (Rendering):**
        *   Project each 3D Gaussian to 2D camera space. Compute the 2D covariance $\Sigma'$ using the Jacobian $J$ of the affine approximation of the projective transformation and the viewing transformation $W$:
            $$ \Sigma' = J W \Sigma W^T J^T $$
        *   Skip the third row and column of $\Sigma'$ to obtain the 2D variance matrix [S1, unofficial].
        *   Sort Gaussians by depth within tiles (inspired by tile-based rasterization) to respect visibility order [S1, unofficial].
        *   Render the image using alpha blending. For a pixel, the color $C$ is computed as:
            $$ C = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i $$
            where $\alpha_i = (1 - \exp(-\sigma_i \delta_i))$ and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [S1, unofficial].
    *   **Backward Pass:**
        *   Compute gradients with respect to all Gaussian parameters [S1, unofficial].
        *   The backward pass tracks accumulated transmittance values to allow fast and accurate gradient propagation to all splats contributing to the pixel [S1, unofficial].
    *   **Parameter Update:**
        *   Update parameters using Stochastic Gradient Descent (SGD) with custom CUDA kernels [S1, unofficial].
        *   Apply sigmoid activation to opacity values and exponential activation to scale values to maintain constraints [S1, unofficial].
    *   **Adaptive Density Control:**
        *   Interleave optimization steps with density control operations: add new Gaussians, remove existing ones, or move them to handle ambiguities in 3D-to-2D projection and maintain representation compactness (typically 1-5 million Gaussians) [S1, unofficial].

**Formulas**
*   3D Gaussian: $G(x) = e^{-\frac{1}{2}(x-\mu)^T\Sigma^{-1}(x-\mu)}$ [S1, unofficial].
*   2D Covariance Projection: $\Sigma' = JW\Sigma W^T J^T$, then extract the upper-left $2 \times 2$ submatrix [S1, unofficial].
*   Covariance Parameterization: $\Sigma = RSS^T R^T$, where $R$ comes from quaternion $q$ and $S$ is a diagonal matrix from scale vector $s$ [S1, unofficial].
*   Alpha Blending: $C = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i$, with $\alpha_i = (1 - \exp(-\sigma_i \delta_i))$ and $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [S1, unofficial].
*   Loss Function: $\mathcal{L} = (1 - \lambda)\mathcal{L}_1 + \lambda\mathcal{L}_{\text{D-SSIM}}$ [S1, unofficial].

**Parameters**
*   **Learning Rate:** Not given in the sources.
*   **Lambda ($\lambda$):** 0.2 for the D-SSIM term in the loss function [S1, unofficial].
*   **Scene Size:** 1-5 million Gaussians for tested scenes [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Covariance Validity:** Directly optimizing the covariance matrix $\Sigma$ is invalid because gradient descent cannot easily constrain it to remain positive semi-definite, leading to invalid matrices [S1, unofficial]. This is solved by parameterizing $\Sigma$ via scale and rotation [S1, unofficial].
*   **Opacity Constraints:** Opacity must be constrained to $(0, 1)$, achieved using a sigmoid activation function [S1, unofficial].
*   **Scale Constraints:** Scale must be positive, achieved using an exponential activation function [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Gaussian:
    def __init__(self, position, scale, rotation, opacity, sh_coeffs):
        self.position = np.array(position, dtype=np.float32)
        self.scale = np.array(scale, dtype=np.float32)
        self.rotation = np.array(rotation, dtype=np.float32)
        self.opacity = np.array(opacity, dtype=np.float32)
        self.sh_coeffs = np.array(sh_coeffs, dtype=np.float32)

def compute_distances_to_neighbors(point, points, k=3):
    diffs = points - point
    dists = np.linalg.norm(diffs, axis=1)
    return np.sort(dists)[:k]

def quaternion_to_rotation_matrix(q):
    q = q / np.linalg.norm(q)
    x, y, z, w = q
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x**2 + y**2)]
    ])

def scale_to_matrix(s):
    return np.diag(np.exp(s))

def compute_jacobian(intrinsics, pos_cam):
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    z = pos_cam[2]
    return np.array([
        [fx/z, 0, -fx*pos_cam[0]/(z**2)],
        [0, fy/z, -fy*pos_cam[1]/(z**2)],
        [0, 0, 0]
    ])

def sort_by_depth(gaussians):
    return sorted(gaussians, key=lambda g: g.position[2])

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def evaluate_sh(coeffs, view_dir):
    return coeffs[0:3]

def compute_loss(rendered, target, lambda_dssim):
    l1 = np.mean(np.abs(rendered - target))
    return l1  # D-SSIM term omitted for brevity; combined with weight lambda_dssim [S1, unofficial]

def compute_gradients(loss, gaussians):
    # Explicit gradient formulas for all parameters are provided in the source appendix [G]
    return {g: np.zeros_like(g.position) for g in gaussians}

def adaptive_density_control(gaussians, cameras):
    # Add/remove/move Gaussians based on gradient magnitude and opacity thresholds [G]
    return gaussians

def initialize_gaussians(sfm_points):
    gaussians = []
    for point in sfm_points:
        dists = compute_distances_to_neighbors(point, sfm_points, k=3)
        init_scale = np.mean(dists)
        g = Gaussian(
            position=point,
            scale=np.array([init_scale, init_scale, init_scale]),
            rotation=np.array([1.0, 0.0, 0.0, 0.0]),
            opacity=0.5,
            sh_coeffs=np.zeros(3 * (3 + 1) ** 2)
        )
        gaussians.append(g)
    return gaussians

def project_gaussian(gaussian, camera_intrinsics, view_matrix):
    pos_cam = view_matrix @ np.append(gaussian.position, 1.0)
    pos_cam = pos_cam[:3]
    J = compute_jacobian(camera_intrinsics, pos_cam)
    R = quaternion_to_rotation_matrix(gaussian.rotation)
    S = scale_to_matrix(gaussian.scale)
    Sigma_3d = R @ (S @ S.T) @ R.T
    W = view_matrix[:3, :3]
    Sigma_2d_prime = J @ W @ Sigma_3d @ W.T @ J.T
    Sigma_2d = Sigma_2d_prime[:2, :2]
    return pos_cam[:2], Sigma_2d

def render_tile(gaussians_in_tile, camera_intrinsics, view_matrix):
    sorted_gaussians = sort_by_depth(gaussians_in_tile)
    color = np.zeros(3)
    transmittance = 1.0
    for g in sorted_gaussians:
        mean_2d, cov_2d = project_gaussian(g, camera_intrinsics, view_matrix)
        alpha_raw = sigmoid(g.opacity)
        # Evaluate 2D Gaussian PDF at pixel center (simplified)
        pdf_val = np.exp(-0.5 * 0) 
        alpha = alpha_raw * pdf_val
        transmittance *= (1 - alpha)
        color += transmittance * alpha * evaluate_sh(g.sh_coeffs, view_matrix[:3, 2])
        if transmittance < 1e-4:
            break
    return color

def optimize_gaussians(gaussians, images, cameras, lambda_dssim):
    MAX_EPOCHS = 1000
    lr = 1e-3
    for epoch in range(MAX_EPOCHS):
        rendered_images = []
        for img, cam in zip(images, cameras):
            tile_gaussians = [g for g in gaussians if cam.tile_bounds.contains(g.position)]
            rendered = render_tile(tile_gaussians, cam.intrinsics, cam.view_matrix)
            rendered_images.append(rendered)
        loss = compute_loss(rendered_images, images, lambda_dssim)
        grads = compute_gradients(loss, gaussians)
        for g in gaussians:
            g.position -= lr * grads[g]
            g.scale -= lr * grads[g]
            g.rotation -= lr * grads[g]
            g.opacity -= lr * grads[g]
            g.sh_coeffs -= lr * grads[g]
            g.scale = np.exp(g.scale)
            g.opacity = sigmoid(g.opacity)
            g.rotation = g.rotation / np.linalg.norm(g.rotation)
        gaussians = adaptive_density_control(gaussians, cameras)
    return gaussians
```

## Operating characteristics
*   **Time Complexity:** Rendering is $O(N)$ per pixel where $N$ is the number of Gaussians, but optimized via tile-based rasterization and sorting, allowing real-time rendering ($\ge 30$ fps) at 1080p resolution [S1, unofficial].
*   **Memory Complexity:** Memory usage scales with the number of Gaussians (1-5 million), storing position, covariance (via scale/rotation), opacity, and SH coefficients [S1, unofficial].
*   **Measured Performance:** Achieves state-of-the-art visual quality and real-time rendering on established datasets [S1, unofficial].
*   **Scaling:** Scales linearly with the number of Gaussians; adaptive density control keeps the count compact (1-5 million) regardless of scene complexity [S1, unofficial].
*   **Strengths:** Fast visibility-aware rendering, supports anisotropic splatting, allows real-time rendering, and achieves high-quality results with only SfM points as input [S1, unofficial].
*   **Limitations:** Requires adaptive density control to maintain representation quality; unstructured nature may lead to higher memory usage compared to grid-based methods for very large scenes [S1, unofficial].
*   **When to use:** When real-time novel-view synthesis is required and high-quality results are needed from sparse SfM data [S1, unofficial].

## Background
GaussianCube, also known as 3D Gaussian Splatting, was introduced by Bernhard Kerbl, Georgios Kopanas, et al. from Inria, Université Côte d'Azur, France [S1, unofficial]. The method was developed to combine the best of mesh/point-based rendering (explicit, GPU-friendly) with the optimization flexibility of continuous radiance fields (NeRFs) [S1, unofficial]. It builds on previous work in point-based rendering and neural radiance fields, specifically addressing the limitations of volumetric ray-marching and order-independent rendering methods like Pulsar [S1, unofficial]. The method is used for real-time radiance field rendering and novel-view synthesis [S1, unofficial].

## Sources
[S1] 3D Gaussian Splatting for Real-Time Radiance Field Rendering, https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_low.pdf, fetched 2026-10-26 (unofficial)
[S2] Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
