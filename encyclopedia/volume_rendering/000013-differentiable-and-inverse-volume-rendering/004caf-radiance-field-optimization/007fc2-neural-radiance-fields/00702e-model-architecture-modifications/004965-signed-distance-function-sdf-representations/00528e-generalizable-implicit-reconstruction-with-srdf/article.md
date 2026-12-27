# Generalizable Implicit Reconstruction with SRDF

Also called: VolRecon, Volume Rendering of Signed Ray Distance Functions for Generalizable Multi-View Reconstruction

## Overview
VolRecon is a generalizable implicit reconstruction method that uses Signed Ray Distance Functions (SRDF) to reconstruct scenes with fine details and little noise by combining projection features aggregated from multi-view features and volume features interpolated from a coarse global feature volume [S1]. It sets itself apart from siblings like [SparseNeuS](15321-rs-recon.md) by incorporating local projection features and a ray transformer to aggregate features along the ray, whereas SparseNeuS relies solely on global feature volumes and an MLP, often leading to over-smoothed surfaces [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of source images $I = \{I_1, \dots, I_N\}$ where $I_i \in \mathbb{R}^{H \times W \times 3}$, representing $N$ views of a scene [S1].
*   **Scene Bounds:** The scene is bounded by a known bounding volume used for voxel grid construction [S1].
*   **Output:** A reconstructed 3D surface (via SRDF zero-level set), rendered color images, and depth maps for novel viewpoints [S1].

**Data Structures:**
1.  **Feature Maps:** Extracted from source images using a Feature Pyramid Network (FPN) [S1]. Layout: $\{F_i\}_{i=1}^N \in \mathbb{R}^{\frac{H}{4} \times \frac{W}{4} \times C}$, where $C$ is the channel dimension [S1].
2.  **Global Feature Volume ($F_v$):** A 3D grid of $K^3$ voxels [S1]. Each voxel stores features aggregated from multi-view projections [S1]. Layout: $\mathbb{R}^{K \times K \times K \times C}$ [S1].
3.  **Learnable Aggregation Token ($f_0$):** A vector used in the view transformer [S1].

**Parameters:**
*   $N$: Number of source views. Reconstruction quality improves with more images [S1].
*   $M$: Number of sampled points on a ray [S1].
*   $K$: Dimension of the global feature volume grid ($K^3$ voxels) [S1].
*   $C$: Channel dimension of FPN features [S1].

**Formulas:**
The Signed Ray Distance Function (SRDF) $\tilde{d}_\Omega(p, v)$ defines the distance to the nearest surface $M$ along a ray direction $v$ ($\|v\|_2 = 1$) [S1]:
$$
\tilde{d}_\Omega(p, v) = (-1)^{1_\Omega(p)} \min_{p^* \in M, p^* = p + t v, t > 0} \|p - p^*\|_2
$$
where $1_\Omega(p) = 1$ if $p \in \Omega$ (inside) and $0$ if $p \notin \Omega$ (outside) [S1].

The standard Signed Distance Function (SDF) $d_\Omega(p)$ is derived from the SRDF by taking the minimum absolute value over all directions $v$ [S1]:
$$
d_\Omega(p) = (-1)^{1_\Omega(p)} \min_v (|\tilde{d}_\Omega(p, v)|) = (-1)^{1_\Omega(p)} \min_{p^* \in M} \|p - p^*\|_2
$$
The surface is defined as the zero-level set $\{p \mid d_\Omega(p) = 0\}$ [G].

**Steps:**

1.  **Feature Extraction:**
    For each source image $I_i$, extract feature maps $F_i$ using a Feature Pyramid Network [S1].

2.  **Global Feature Volume Construction:**
    a. Divide the scene bounding volume into $K^3$ voxels [S1].
    b. For each voxel center, project it onto the feature map $F_i$ of each source view $i=1 \dots N$ [S1].
    c. Extract features using bilinear interpolation [S1].
    d. Compute the mean and variance of the $N$ projected features and concatenate them to form initial voxel features [S1].
    e. Pass the voxel features through a 3D U-Net to regularize and aggregate information, resulting in the global feature volume $F_v$ [S1].

3.  **Ray Sampling:**
    For a pixel in the reference view, define a ray $p(t) = o + tv$ for $t \ge 0$ [S1]. Sample $M$ points $\{p_m\}_{m=1}^M$ along this ray [S1].

4.  **Projection Feature Extraction:**
    For each sampled point $p_m$:
    a. Project $p_m$ onto the feature map $F_i$ of each source view $i=1 \dots N$ [S1].
    b. Extract colors $\{c_{m,i}\}_{i=1}^N$ and features $\{f_{m,i}\}_{i=1}^N$ using bilinear interpolation [S1].

5.  **View Transformer:**
    Aggregate multi-view features for point $p_m$ into a single projection feature $f_{p,m}$:
    a. Initialize input with a learnable aggregation token $f_0$ and the multi-view features $\{f_{m,i}\}_{i=1}^N$ [S1].
    b. Apply a self-attention transformer with linear attention. Do not use positional encoding as no order of source views is assumed [S1].
    c. Compute:
       $$
       f_{p,m}, \{f'_{m,i}\}_{i=1}^N = \text{ViewTrans}(f_0, \{f_{m,i}\}_{i=1}^N)
       $$
    d. The output $f_{p,m}$ is the projection feature for point $p_m$ [S1].

6.  **Ray Transformer:**
    a. For each point $p_m$ on the ray, obtain its volume feature $f_{v,m}$ by trilinear interpolation from the global feature volume $F_v$ at position $p_m$ [S1].
    b. Concatenate the projection feature $f_{p,m}$ and volume feature $f_{v,m}$ for all $M$ points [S1].
    c. Apply a ray transformer to the sequence of concatenated features. This allows each point to attend to features of other points on the ray [S1].
    d. The ray transformer outputs the SRDF values $\tilde{d}_m$ for each sampled point $p_m$ [S1].

7.  **Volume Rendering:**
    Model the density function $\sigma(p_m)$ using the SRDF values $\tilde{d}_m$ and the distance between adjacent samples, following the NeuS formulation [S1, G]. Render the final color $C$ and depth $D$ for the pixel using standard volume rendering integrals [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def bilinear_interpolate(feature_map, u, v):
    """Bilinear interpolation for 2D feature map at normalized coordinates u, v in [-1, 1]."""
    h, w, c = len(feature_map), len(feature_map[0]), len(feature_map[0][0])
    u_idx = (u + 1) * (w - 1) / 2
    v_idx = (v + 1) * (h - 1) / 2
    u0, v0 = math.floor(u_idx), math.floor(v_idx)
    u1, v1 = min(u0 + 1, w - 1), min(v0 + 1, h - 1)
    du, dv = u_idx - u0, v_idx - v0
    result = [0.0] * c
    for ch in range(c):
        val = (1 - du) * (1 - dv) * feature_map[v0][u0][ch] + \
              du * (1 - dv) * feature_map[v0][u1][ch] + \
              (1 - du) * dv * feature_map[v1][u0][ch] + \
              du * dv * feature_map[v1][u1][ch]
        result[ch] = val
    return result

def project_to_2d(point_3d, intrinsics, extrinsics):
    """Projects 3D point to 2D image coordinates using camera matrices."""
    pts_hom = point_3d + (1.0,)
    pts_cam = [sum(extrinsics[i][j] * pts_hom[j] for j in range(4)) for i in range(3)]
    pts_2d = [sum(intrinsics[i][j] * pts_cam[j] for j in range(3)) for i in range(3)]
    return pts_2d[0] / pts_2d[2], pts_2d[1] / pts_2d[2]

def trilinear_interpolate(volume, point_3d):
    """Trilinear interpolation for 3D volume at point_3d in [-1, 1]."""
    # Implementation follows standard trilinear interpolation on KxKxK grid [G]
    # Returns feature vector of size C
    pass  # Standard grid_sample equivalent [G]

class VolRecon:
    def __init__(self, N, K, C, M):
        self.N = N
        self.K = K
        self.C = C
        self.M = M
        self.f0 = [0.0] * C  # Learnable aggregation token [S1]
        # FPN, 3D U-Net, View Transformer, Ray Transformer, SRDF MLP are implemented per source architecture [S1]

    def extract_features(self, images):
        # images: list of N images (H, W, 3)
        # Returns list of N feature maps (H/4, W/4, C)
        return [self.fpn(img) for img in images]  # FPN implementation omitted per source [S1]

    def build_global_volume(self, feature_maps, voxel_centers, cam_intrinsics, cam_extrinsics):
        all_voxel_feats = []
        for center in voxel_centers:
            voxel_feats = []
            for i in range(self.N):
                u, v = project_to_2d(center, cam_intrinsics[i], cam_extrinsics[i])
                feat = bilinear_interpolate(feature_maps[i], u, v)
                voxel_feats.append(feat)
            mean_feat = [sum(f[j] for f in voxel_feats) / self.N for j in range(self.C)]
            var_feat = [sum((f[j] - mean_feat[j])**2 for f in voxel_feats) / self.N for j in range(self.C)]
            all_voxel_feats.append(mean_feat + var_feat)
        # Pass through 3D U-Net [S1]
        return self.global_volume_net(all_voxel_feats)

    def get_projection_features(self, points, feature_maps, cam_intrinsics, cam_extrinsics, F_v):
        M = len(points)
        multi_view_features = []
        for i in range(self.N):
            feats = []
            for p in points:
                u, v = project_to_2d(p, cam_intrinsics[i], cam_extrinsics[i])
                feats.append(bilinear_interpolate(feature_maps[i], u, v))
            multi_view_features.append(feats)
        # View Transformer [S1]
        # Correctly prepend f0 to multi-view features without overwriting
        input_seq = [self.f0] + multi_view_features[0]
        f_p = self.view_transformer(input_seq)[0]
        # Volume features via trilinear interpolation [S1]
        f_v = trilinear_interpolate(F_v, points[0])
        return f_p, f_v

    def predict_srdf(self, points, feature_maps, cam_intrinsics, cam_extrinsics, F_v):
        f_p, f_v = self.get_projection_features(points, feature_maps, cam_intrinsics, cam_extrinsics, F_v)
        concat_features = f_p + f_v
        ray_out = self.ray_transformer([concat_features] * self.M)
        srdf_values = [self.srdf_mlp(x)[0] for x in ray_out]
        return srdf_values

    def volume_render(self, points, srdf_values, step_size, colors, t_values):
        densities = [max(-srdf / step_size, 0.0) for srdf in srdf_values]
        alpha = [1.0 - math.exp(-d * step_size) for d in densities]
        T = [1.0]
        for a in alpha[:-1]:
            T.append(T[-1] * (1.0 - a))
        weights = [a * t for a, t in zip(alpha, T)]
        rendered_color = [sum(w * c for w, c in zip(weights, colors[j])) for j in range(len(colors[0]))]
        rendered_depth = sum(w * t for w, t in zip(weights, t_values))
        return rendered_color, rendered_depth
```

## Operating characteristics
*   **Time Complexity:** Rendering is slow. It takes approximately 30 seconds to render an image and depth map with resolution $800 \times 600$ [S1]. This is attributed to the transformer operations and volume rendering integration [S1].
*   **Memory Complexity:** Memory usage is dominated by the global feature volume ($K^3$ voxels) and the feature maps [S1]. Increasing the resolution of the global feature volume increases memory consumption [S1].
*   **Performance:** On the DTU dataset, VolRecon outperforms SparseNeuS by about 30% in sparse view reconstruction (Chamfer distance 1.38 vs 1.79 for N=3) and 22% in full view reconstruction (Chamfer distance 0.60 vs 0.66) [S1]. It achieves comparable accuracy to MVSNet in full view reconstruction and performs better in depth evaluation [S1]. Novel View Synthesis on DTU yields PSNR 15.37, MSE 0.04, SSIM 0.56 using 4 source views [S1].
*   **Strengths:** Combines local projection features and global volume features to reconstruct fine details with less noise than methods using only global volumes (like SparseNeuS) [S1]. Good generalization to large-scale scenes (ETH3D) without fine-tuning [S1].
*   **Limitations:** Rendering efficiency is limited, taking ~30s per 800×600 image [S1]. The authors note that the current model is not suitable for reconstructing very large-scale scenes due to the fixed resolution of the global feature volume, which results in decreased representation performance when the scale of the scene increases [S1].

## Background
VolRecon was introduced in 2023 by researchers from IVRL [S1]. It addresses the lack of generalizability in existing neural implicit reconstruction methods that optimize per-scene parameters [S1]. It builds on [SparseNeuS](15321-rs-recon.md), extending it with SRDF and transformer-based feature aggregation [S1]. The method is designed for generalizable multi-view reconstruction, producing detailed surfaces and depth maps from input images [S1].

## Sources
[S1] VolRecon: Volume Rendering of Signed Ray Distance Functions for Generalizable Multi-View Reconstruction, https://doi.org/10.1109/cvpr52729.2023.01601, fetched 2026-10-26
