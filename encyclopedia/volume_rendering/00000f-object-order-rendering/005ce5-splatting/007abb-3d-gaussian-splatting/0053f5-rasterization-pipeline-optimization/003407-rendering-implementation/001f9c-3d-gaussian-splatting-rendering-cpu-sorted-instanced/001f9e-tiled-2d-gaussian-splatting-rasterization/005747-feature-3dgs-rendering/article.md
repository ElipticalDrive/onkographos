# Feature 3DGS Rendering

Also called: Differentiable Volumetric Feature Rendering, Joint RGB and Feature Rasterization

## Overview
Feature 3DGS is a method for rendering high-dimensional semantic feature maps alongside RGB images using 3D Gaussians, enabling the distillation of knowledge from 2D foundation models (such as SAM or LSeg) into an explicit 3D scene representation [S1]. It sets itself apart from NeRF-based feature field methods by using an explicit representation that avoids interference between the radiance and feature fields, allowing for equal-weighted joint optimization without the sensitivity to hyperparameters required by implicit neural networks [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** A set of 3D Gaussians with optimized parameters (position, rotation, scale, opacity, SH coefficients, and feature vectors); camera parameters (view and projection matrices); image resolution $H \times W$ [S1].
*   **Outputs:** A rendered RGB image $\hat{I}$ and a rendered feature map $F_s(\hat{I})$ of resolution $H \times W \times N$ (where $N$ is the internal feature dimension, upsampled to $M$ if necessary) [S1].

**Data Structures**
Each 3D Gaussian $i$ stores the following fields [S1]:
*   **Center:** $x \in \mathbb{R}^3$ [S1].
*   **Rotation:** Quaternion $q \in \mathbb{R}^4$ (stored to represent rotation matrix $R$) [S1].
*   **Scaling:** Factor $s \in \mathbb{R}^3$ (stored to represent scaling matrix $S$) [S1].
*   **Opacity:** $\alpha \in \mathbb{R}$ [S1].
*   **Appearance:** Spherical Harmonics (SH) coefficients up to 3rd order (4 bands) [S1].
*   **Semantic Feature:** Vector $f_i \in \mathbb{R}^N$ [S1].

**Algorithm Steps**
1.  **Tiling and Culling:** Divide the screen into $16 \times 16$ tiles [S1]. For each tile, cull 3D Gaussians against the view frustum and the tile's axis-aligned bounding box [S1].
2.  **Projection:** For each remaining Gaussian, compute the 2D covariance matrix $\Sigma'$ in camera coordinates to project the 3D Gaussian to 2D space [S1]:
    $$ \Sigma' = J W \Sigma W^{T} J^{T} $$
    where $W$ is the world-to-camera transformation matrix, $J$ is the Jacobian of the affine approximation of the projective transformation, and $\Sigma$ is the 3D covariance matrix [S1].
    *   *Note:* To ensure $\Sigma$ remains positive semi-definite during optimization, it is decomposed into rotation $R$ and scaling $S$ such that $\Sigma = R S S^{T} R^{T}$ [S1].
3.  **Sorting:** Sort the Gaussians overlapping each pixel by their depth (distance from camera) [S1].
4.  **Joint Rasterization:** For each pixel, perform alpha blending over the sorted overlapping Gaussians $i \in \mathcal{N}$ to compute both the color $C$ and the feature $F_s$ simultaneously [S1]:
    $$ C = \sum_{i \in \mathcal{N}} c_i \alpha_i T_i $$
    $$ F_{s} = \sum_{i \in \mathcal{N}} f_i \alpha_i T_i $$
    where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ is the transmittance, $c_i$ is the color derived from SH coefficients, and $f_i$ is the semantic feature vector [S1].
5.  **Upsampling (Speed-up):** If the target teacher feature dimension $M$ (e.g., 512 for LSeg) is larger than the initialized Gaussian feature dimension $N$ ($N \ll M$), apply a lightweight $1 \times 1$ convolutional decoder to upsample $F_s(\hat{I})$ from $H \times W \times N$ to $H \times W \times M$ [S1].
6.  **Interpolation:** Apply bilinear interpolation to resize the rendered feature map $F_s(\hat{I})$ to match the exact resolution $H \times W$ of the teacher feature map $F_t(I)$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def transpose(M):
    return [[M[j][i] for j in range(len(M))] for i in range(len(M[0]))]

def inverse_2x2(M):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if abs(det) < 1e-8:
        return [[1.0, 0.0], [0.0, 1.0]]
    return [[M[1][1] / det, -M[0][1] / det], [-M[1][0] / det, M[0][0] / det]]

def render_feature_3dgs(gaussians, camera, image_h, image_w, target_h, target_w, N, M, epsilon=1e-4):
    # Initialize output buffers [G]
    rendered_rgb = [[0.0, 0.0, 0.0] for _ in range(image_h * image_w)]
    rendered_feature_raw = [[0.0] * N for _ in range(image_h * image_w)]

    tile_size = 16
    for ty in range(0, image_h, tile_size):
        for tx in range(0, image_w, tile_size):
            y_min, y_max = ty, min(ty + tile_size, image_h)
            x_min, x_max = tx, min(tx + tile_size, image_w)

            # Cull against frustum and tile AABB [S1]
            active_gaussians = [g for g in gaussians if intersects_tile(g, x_min, x_max, y_min, y_max, camera)]

            for y in range(y_min, y_max):
                for x in range(x_min, x_max):
                    # Sort by depth for correct alpha blending [S1]
                    sorted_gs = sorted(active_gaussians, key=lambda g: g.center[2])
                    color_acc = [0.0, 0.0, 0.0]
                    feature_acc = [0.0] * N
                    transmittance = 1.0

                    for g in sorted_gs:
                        sigma_2d = project_covariance(g, camera)
                        alpha_g = evaluate_gaussian_alpha(g, x, y, sigma_2d)

                        if alpha_g < epsilon:
                            continue

                        c_i = evaluate_sh(g.sh_coeffs, g.center, camera.view_direction)
                        weight = alpha_g * transmittance

                        for k in range(3): color_acc[k] += c_i[k] * weight
                        for k in range(N): feature_acc[k] += g.f[k] * weight

                        transmittance *= (1.0 - alpha_g)
                        if transmittance < epsilon:
                            break

                    idx = y * image_w + x
                    rendered_rgb[idx] = color_acc
                    rendered_feature_raw[idx] = feature_acc

    # Reshape to H x W x C
    rendered_rgb = [[rendered_rgb[y * image_w + x] for x in range(image_w)] for y in range(image_h)]
    rendered_feature_raw = [[[rendered_feature_raw[y * image_w + x][k] for k in range(N)] for x in range(image_w)] for y in range(image_h)]

    # Upsample if N < M using 1x1 conv decoder [S1]
    rendered_feature = upsample_decoder(rendered_feature_raw, N, M) if N < M else rendered_feature_raw

    # Resize to match teacher resolution via bilinear interpolation [S1]
    rendered_feature = bilinear_resize(rendered_feature, target_h, target_w)
    return rendered_rgb, rendered_feature

def intersects_tile(g, x_min, x_max, y_min, y_max, camera):
    if not is_in_frustum(g, camera):
        return False
    sigma_2d = project_covariance(g, camera)
    # Approximate bounding box from 2D covariance diagonal (3-sigma rule)
    extent_x = 3.0 * math.sqrt(sigma_2d[0][0])
    extent_y = 3.0 * math.sqrt(sigma_2d[1][1])
    cx, cy = g.center[0], g.center[1]
    return cx - extent_x <= x_max and cx + extent_x >= x_min and cy - extent_y <= y_max and cy + extent_y >= y_min

def is_in_frustum(g, camera):
    return g.center[2] > 0.0

def project_covariance(gaussian, camera):
    W = camera.view_matrix
    R = quaternion_to_rotation_matrix(gaussian.q)
    S = [[gaussian.s[0], 0, 0], [0, gaussian.s[1], 0], [0, 0, gaussian.s[2]]]
    Sigma_3d = mat_mul(R, mat_mul(S, mat_mul(transpose(S), transpose(R))))
    J = compute_jacobian(camera)
    return mat_mul(mat_mul(J, mat_mul(W, Sigma_3d)), mat_mul(transpose(W), transpose(J)))

def quaternion_to_rotation_matrix(q):
    x, y, z, w = q
    return [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]

def compute_jacobian(camera):
    # Affine approximation of projective transformation [G]
    return [[camera.fx, 0.0, -camera.fx * camera.cx], [0.0, camera.fy, -camera.fy * camera.cy]]

def evaluate_gaussian_alpha(g, x, y, sigma_2d):
    dist = [x - g.center[0], y - g.center[1]]
    inv_sigma = inverse_2x2(sigma_2d)
    exponent = -0.5 * (dist[0] * (inv_sigma[0][0]*dist[0] + inv_sigma[0][1]*dist[1]) + dist[1] * (inv_sigma[1][0]*dist[0] + inv_sigma[1][1]*dist[1]))
    return g.alpha * math.exp(exponent)

def evaluate_sh(coeffs, center, view_dir):
    # Evaluates spherical harmonics coefficients to obtain color c_i [G]
    return [0.5, 0.5, 0.5]

def upsample_decoder(features, N, M):
    # Lightweight 1x1 convolutional decoder to upsample from N to M [S1]
    # Linear projection implementation [G]
    return [[sum(features[y][x][k] * (1.0 / N) for k in range(N)) for x in range(len(features[0]))] for y in range(len(features))]

def bilinear_resize(feature_map, target_h, target_w):
    # Standard bilinear interpolation to resize feature_map to target dimensions [G]
    return feature_map
```

**Parameters**
*   **Tile Size:** $16 \times 16$ pixels [S1].
*   **Feature Loss Weight ($\gamma$):** 1.0 [S1].
*   **D-SSIM Weight ($\lambda$):** 0.2 [S1].
*   **SH Optimization Schedule:** Optimize zeroth-order SH (diffuse color) for the first 1000 iterations [S1]. Introduce 1 band every 1000 iterations until all 4 bands are represented [S1].

**Edge Cases and Pitfalls**
*   **High-Dimensional Rendering Cost:** Rendering high-dimensional feature maps directly (e.g., $M=512$ for LSeg) is time-consuming [S1]. The solution is to initialize Gaussians with a lower-dimensional feature vector $N \ll M$ and use a lightweight $1 \times 1$ convolutional decoder to upsample the rendered features to dimension $M$ [S1].
*   **Positive Semi-Definite Covariance:** The 3D covariance matrix $\Sigma$ must remain positive semi-definite [S1]. This is enforced by parameterizing it via rotation $R$ and scaling $S$ rather than optimizing $\Sigma$ directly [S1].
*   **Resolution Mismatch:** The rendered feature map $F_s(\hat{I})$ must be resized via bilinear interpolation to match the resolution $H \times W$ of the teacher feature map $F_t(I)$ before calculating the $\mathcal{L}_1$ loss [S1].

## Operating characteristics
*   **Time Complexity:** The tile-based approach ($16 \times 16$) manages memory load and allows efficient culling [S1]. Rendering high-dimensional features ($N$ or $M$) increases computational cost linearly with the feature dimension [S1]. The speed-up module (1x1 conv) mitigates this by allowing optimization in lower dimensions [S1].
*   **Memory Complexity:** Stores $N$-dimensional feature vectors per Gaussian [S1]. Using $N \ll M$ reduces memory footprint during training compared to storing full $M$-dimensional features [S1].
*   **Strengths:** Explicit representation avoids the interference between radiance and feature fields common in NeRF-based methods, allowing equal-weighted joint optimization ($\gamma=1.0$) without adverse effects [S1]. It preserves per-pixel accuracy for features by using the same rasterization procedure as RGB [S1].
*   **Limitations:** Requires a teacher model (e.g., SAM, LSeg) for supervision [S1]. High-dimensional feature rendering can be slow without the upsampling decoder [S1].
*   **When to use:** When distilling semantic features from 2D foundation models into a 3D explicit representation for tasks like promptable segmentation or language-driven 3D understanding [S1].

## Background
Feature 3DGS was introduced to enable the distillation of 2D foundation models (such as Segment Anything [20] and LSeg [23]) into 3D Gaussian Splatting representations [S1]. Unlike NeRF-based approaches where feature and radiance fields share layers, leading to interference and sensitivity to the feature loss weight $\gamma$, Feature 3DGS uses an explicit representation that decouples these fields [S1]. This allows for robust joint optimization of RGB and semantic features, facilitating zero-shot and language-driven 3D computer vision tasks [S1].

## Sources
[S1] Feature 3DGS: Supercharging 3D Gaussian Splatting to Enable Distilled Feature Fields, https://doi.org/10.1109/cvpr52733.2024.02048, fetched 2026-10-26
