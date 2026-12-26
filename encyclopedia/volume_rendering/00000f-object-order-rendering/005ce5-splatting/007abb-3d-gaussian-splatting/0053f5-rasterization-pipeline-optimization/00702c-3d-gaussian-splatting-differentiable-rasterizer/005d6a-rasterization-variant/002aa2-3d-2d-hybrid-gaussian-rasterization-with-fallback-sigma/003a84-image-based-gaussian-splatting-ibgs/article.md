# Image-Based Gaussian Splatting (IBGS)

Also called: IBGS: Image-Based Gaussian Splatting

## Overview
Image-Based Gaussian Splatting (IBGS) is a novel view synthesis method that augments standard 3D Gaussian Splatting (3DGS) by predicting a color residual from neighboring training images to capture high-frequency details and view-dependent effects that low-degree spherical harmonics cannot represent [S1]. Unlike methods that attach per-Gaussian texture maps (high storage) or global texture maps (poor complex scene handling), IBGS uses a lightweight neural network to learn the difference between the base 3DGS rendering and the actual pixel colors observed in source views, maintaining the original storage footprint while significantly improving rendering quality [S1].

## How it works
IBGS decomposes the final pixel color into a base color rendered via standard 3DGS volume rendering and a learned residual derived from multi-view features [S1]. The method involves feature extraction from source views, residual prediction via a convolutional decoder, and optional exposure correction [S1].

### Inputs and Outputs
*   **Inputs:**
    *   3D Gaussian primitives (centers $\mu_i$, covariances $\Sigma_i$, opacities $o_i$, spherical harmonics coefficients $h_i$) plus an additional learnable normal vector $n_i \in \mathbb{R}^3$ per Gaussian [S1].
    *   Camera poses and intrinsics for the target view and $M$ neighboring source views [S1].
    *   Source images $C^m_{\text{real}}$ for $m \in \{1, \dots, M\}$ [S1].
*   **Outputs:**
    *   Final rendered image $C_{\text{final}} \in \mathbb{R}^{H \times W \times 3}$ [S1].

### Data Structures
*   **Gaussian Attributes:** Each Gaussian $i$ stores center $\mu_i \in \mathbb{R}^3$, covariance $\Sigma_i \in \mathbb{R}^{3 \times 3}$, opacity $o_i \in \mathbb{R}$, SH coefficients $h_i$ (degree $l=2$), and an additional normal vector $n_i \in \mathbb{R}^3$ [S1].
*   **Feature Map:** $F \in \mathbb{R}^{H \times W \times 32}$, containing aggregated multi-view features per pixel [S1].
*   **Base Image:** $C \in \mathbb{R}^{H \times W \times 3}$, the result of standard 3DGS rasterization [S1].
*   **Ray Direction Map:** $D \in \mathbb{R}^{H \times W \times 3}$, containing camera ray directions for each pixel [S1].
*   **Residual Map:** $\Delta C \in \mathbb{R}^{H \times W \times 3}$, predicted by the decoder [S1].

### Parameters
*   $l$: Spherical Harmonics degree. Value: 2 [S1].
*   $K$: Number of median intersection points used for feature extraction. Value: 4 [S1].
*   $M$: Number of visible source views used as input. Value: 3 [S1].
*   $S$: Number of candidate source views (closest views) before visibility filtering. Value: 4 [S1].
*   $\tau$: Depth error threshold for visibility check. Value: 0.001 [S1].
*   $\beta$: Weight for L1 vs SSIM in loss. Value: 0.8 [S1].
*   $\gamma$: Weight balancing base image loss vs final image loss. Initial: 1, decreased to 0.5 in last 20,000 iterations [S1].
*   $\lambda_1, \lambda_2$: Loss weights for photometric and normal consistency. Value: 0 for first 7,000 iterations, then 0.3 and 0.03 respectively [S1].
*   Opacity prune threshold: 0.05 [S1].

### Steps

1.  **Base Color Rendering:** Compute the base color $c(p)$ for each pixel $p$ using standard 3DGS volume rendering [S1]:
    $$ c(p) = \sum_{i=1}^{N} w_i c_i $$
    where $w_i = \alpha_i T_i$, $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$, $\alpha_i = o_i G_{2D}^i(p)$, and $c_i = \Psi_l(h_i, v_i)$ is the color of Gaussian $i$ evaluated at ray direction $v_i$ using SH degree $l$ [S1].

2.  **Median Intersection Selection:** To filter out floating Gaussians, select $K$ intersection points $\{x_k(p)\}_{k=1}^K$ where the accumulated transmittance $T_i$ is closest to 0.5 [S1].

3.  **Warping to Source Views:** For each selected intersection point $x_k(p)$ and each candidate source view $m$:
    *   Project $x_k(p)$ to the source view image plane using projection function $\pi_m$:
        $$ \text{coord}_{m} = \pi_m(x_k(p)) $$
    *   Bilinearly interpolate the color from the source image $C^m_{\text{real}}$:
        $$ c^{warp}_{k,m}(p) = B(\text{coord}_{m}, C^m_{\text{real}}) $$
        where $B(\cdot)$ is bilinear interpolation [S1].

4.  **Visibility Filtering:** Select the $M$ visible source views from the $S$ candidates by computing the depth error between the target view geometry and each candidate view, keeping only those with depth error below threshold $\tau$ [S1].

5.  **Per-Pixel Feature Extraction:** For each visible source view $m \in \{1, \dots, M\}$:
    *   Compute the weighted average warped color:
        $$ c^{warp}_m(p) = \frac{\sum_{k=1}^K w_k c^{warp}_{k,m}(p)}{\sum_{k=1}^K w_k} $$
    *   Compute the appearance feature deviation:
        $$ \Delta c_m(p) = c^{warp}_m(p) - c(p) $$
    *   Define the camera feature $\Delta d_m(p) \in \mathbb{R}^4$ extracted from the $m$-th source view [S1].
    *   Process features through encoder $E$ (two linear layers, 32 output dim, ReLU):
        $$ f_m(p) = E(\Delta c_m(p), \Delta d_m(p)) $$
    *   Apply max-pooling across all $M$ views to get aggregated feature $\bar{f}(p) \in \mathbb{R}^{32}$ [S1].
    *   Assemble feature map $F \in \mathbb{R}^{H \times W \times 32}$ [S1].

6.  **Exposure Correction (Optional):** If applied (e.g., on Tanks and Temples), estimate an affine transformation $A^*$ from the nearest source view and correct the base color:
    $$ c^{expo}(p) = A^* c(p) $$
    If used, replace $c(p)$ with $c^{expo}(p)$ in subsequent steps [S1].

7.  **Residual Prediction:** Feed the base image $C$ (or $C^{expo}$), ray direction map $D$, and feature map $F$ into a nine-layer convolutional decoder $D(\cdot)$ with $3 \times 3$ kernels to predict the residual map $\Delta C$:
    $$ \Delta C = D(C, D, F) $$
    [S1].

8.  **Final Rendering:** Add the residual to the base image:
    $$ C_{\text{final}} = C + \Delta C $$
    [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def spherical_harmonics_eval(sh_coeffs, degree, ray_dir):
    """Evaluate spherical harmonics of given degree at ray direction [G]."""
    return np.dot(sh_coeffs, ray_dir)

def standard_3dgs_rasterize(gaussians, camera, l):
    """Compute base color C, transmittance T, ray directions D, and weights W [G]."""
    H, W = camera.height, camera.width
    C = np.zeros((H, W, 3))
    T = np.ones((H, W))
    ray_dirs = np.zeros((H, W, 3))
    W_out = np.zeros((H, W, len(gaussians)))
    depths = np.array([camera.depth(g.center) for g in gaussians])
    sorted_idx = np.argsort(depths)
    for idx in sorted_idx:
        g = gaussians[idx]
        alpha = g.opacity * camera.gaussian_2d_pdf(g.center, g.cov)
        alpha = np.clip(alpha, 0, 0.99)
        color = spherical_harmonics_eval(g.sh_coeffs, l, camera.ray_dir_at_pixel())
        T_prev = T
        T = T * (1 - alpha)
        W_out[:, :, idx] = alpha * T_prev
        C += color * alpha * T_prev
        ray_dirs += camera.ray_dir_at_pixel() * alpha * T_prev
    ray_dirs /= (np.sum(W_out, axis=-1, keepdims=True) + 1e-8)
    return C, T, ray_dirs, W_out

def project_to_image_plane(intersections, view_pose, view_intrinsics):
    """Project 3D points to 2D image coordinates [G]."""
    X_c = view_pose.R @ intersections.T + view_pose.t
    coords = view_intrinsics.K @ X_c
    return (coords[:2, :] / (coords[2, :] + 1e-8)).T

def bilinear_interpolate(image, coords):
    """Sample image at float coordinates [G]."""
    h, w, _ = image.shape
    u = np.clip(coords[:, 0], 0, w - 1)
    v = np.clip(coords[:, 1], 0, h - 1)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    u1, v1 = np.clip(u0 + 1, 0, w - 1), np.clip(v0 + 1, 0, h - 1)
    w_u, w_v = u - u0, v - v0
    return ((1 - w_u) * (1 - w_v) * image[v0, u0] +
            w_u * (1 - w_v) * image[v0, u1] +
            (1 - w_u) * w_v * image[v1, u0] +
            w_u * w_v * image[v1, u1])

def select_median_indices(transmittance, K):
    """Select K indices per pixel where transmittance is closest to 0.5 [S1]."""
    diff = np.abs(transmittance - 0.5)
    return np.argpartition(diff, K, axis=-1)[:, :, :K]

def filter_visibility(candidate_views, gaussians, camera, tau):
    """Keep views with depth error below threshold tau [S1]."""
    visible = []
    for m in candidate_views:
        depth_err = np.abs(camera.depths(gaussians.centers) - m.camera.depths(gaussians.centers))
        if np.max(depth_err) < tau:
            visible.append(m)
    return visible[:3]

def relu(x):
    return np.maximum(x, 0)

def conv2d_relu(input_tensor, weight, bias, padding=1):
    """2D convolution with ReLU activation [G]."""
    H, W, C_in = input_tensor.shape
    kH, kW, _, C_out = weight.shape
    out = np.zeros((H + 2*padding - kH + 1, W + 2*padding - kW + 1, C_out))
    for i in range(H + 2*padding - kH + 1):
        for j in range(W + 2*padding - kW + 1):
            for c in range(C_out):
                patch = input_tensor[i:i+kH, j:j+kW, :]
                out[i, j, c] = np.sum(patch * weight[:, :, :, c]) + bias[c]
    return relu(out)

class IBGS:
    def __init__(self, K=4, M=3, S=4, tau=0.001, l=2, exposure_correction_enabled=False):
        self.K = K
        self.M = M
        self.S = S
        self.tau = tau
        self.l = l
        self.exposure_correction_enabled = exposure_correction_enabled
        self.encoder_W1 = np.random.randn(7, 32)
        self.encoder_b1 = np.zeros(32)
        self.encoder_W2 = np.random.randn(32, 32)
        self.encoder_b2 = np.zeros(32)
        self.decoder_weights = [np.random.randn(3, 3, 38, 32)] + \
                               [np.random.randn(3, 3, 32, 32) for _ in range(8)]
        self.decoder_bias = [np.zeros(32) for _ in range(9)]
        self.decoder_out_W = np.random.randn(3, 3, 32, 3)
        self.decoder_out_b = np.zeros(3)

    def encoder_forward(self, x):
        x = relu(x @ self.encoder_W1 + self.encoder_b1)
        return relu(x @ self.encoder_W2 + self.encoder_b2)

    def decoder_forward(self, x):
        for i in range(9):
            x = conv2d_relu(x, self.decoder_weights[i], self.decoder_bias[i])
        return conv2d_relu(x, self.decoder_out_W, self.decoder_out_b)

    def render(self, gaussians, camera, source_views):
        C, T, ray_dirs, W = standard_3dgs_rasterize(gaussians, camera, self.l)
        median_indices = select_median_indices(T, self.K)
        candidate_views = sorted(source_views, key=lambda v: np.linalg.norm(v.camera.center - camera.center))[:self.S]
        visible_views = filter_visibility(candidate_views, gaussians, camera, self.tau)
        warped_colors = []
        for m in visible_views:
            coords = project_to_image_plane(gaussians.centers[median_indices], m.camera.pose, m.camera.intrinsics)
            colors = bilinear_interpolate(m.image, coords)
            warped_colors.append(colors)
        warped_colors = np.stack(warped_colors, axis=2)
        features = []
        for m in range(self.M):
            w_k = W[:, median_indices].reshape(W.shape[0], W.shape[1], self.K, 1)
            avg_warped = np.sum(warped_colors[:, :, m, :, :] * w_k, axis=3) / (np.sum(w_k, axis=3) + 1e-8)
            delta_c = avg_warped - C
            delta_d = np.zeros_like(delta_c)[:, :, :4]
            f_m = self.encoder_forward(np.concatenate([delta_c, delta_d], axis=-1))
            features.append(f_m)
        F = np.max(np.stack(features, axis=2), axis=2)
        if self.exposure_correction_enabled:
            A_star = np.eye(4)
            C = (A_star[:3, :3] @ C.reshape(-1, 3).T + A_star[:3, 3]).T.reshape(C.shape)
        D_map = ray_dirs
        input_tensor = np.concatenate([C, D_map, F], axis=-1)
        delta_C = self.decoder_forward(input_tensor)
        C_final = C + delta_C
        return C_final, C, delta_C
```

## Operating characteristics
*   **Time Complexity:** Dominated by the standard 3DGS rasterization and the lightweight 9-layer CNN decoder [S1]. The feature extraction involves projecting $K$ points to $M$ views, which is negligible compared to rasterization for typical $K=4, M=3$ [S1].
*   **Memory Complexity:** Storage footprint does not increase compared to standard 3DGS [S1]. The method avoids per-Gaussian texture maps, relying instead on a shared lightweight network [S1].
*   **Performance:** Significantly outperforms prior Gaussian Splatting approaches in rendering quality (PSNR, SSIM) on benchmarks like Tanks and Temples, Deep Blending, and Mip-NeRF360, without increasing storage [S1].
*   **Strengths:** Captures high-frequency details and view-dependent effects (specular highlights, reflections) that low-degree SH ($l \le 3$) misses, without the storage overhead of per-Gaussian textures [S1].
*   **Limitations:** Requires access to neighboring training images for feature extraction [S1]. Performance depends on the quality of multi-view correspondences [S1]. Auto-exposure settings in cameras can cause inconsistent brightness across views, introducing noise into Gaussian optimization if uncorrected [S1].
*   **When to use:** When high-fidelity novel view synthesis is required, especially for scenes with complex lighting or fine textures, and storage is constrained [S1].
*   **When not to use:** If source views are not available or have poor overlap/visibility with the target view [S1].

## Background
IBGS was proposed by Hoang Chuong Nguyen, Wei Mao, Jose M. Alvarez, and Miaomiao Liu from the Australian National University and NVIDIA [S1]. It was published on arXiv in November 2025 [S1]. The method addresses the limitations of 3DGS, which uses low-degree spherical harmonics to model view-dependent color, limiting its ability to capture spatially varying color and effects like specular highlights [S1]. Previous attempts to augment Gaussians with texture maps either struggled with complex scenes (global maps) or introduced high storage overhead (per-Gaussian maps) [S1]. IBGS leverages image-based rendering principles to "borrow" pixels from source views, modeling the residual color to supplement the base 3DGS rendering [S1].

## Sources
[S1] IBGS: Image-Based Gaussian Splatting, https://arxiv.org/abs/2511.14357v1, fetched 2026-10-26
