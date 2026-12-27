# Depth and Normal Estimation


## Overview
Depth and Normal Estimation in 3D Gaussian Splatting derives per-pixel surface geometry (depth and normals) directly from the geometric properties of the 3D Gaussians during the rasterization process, enabling differentiable supervision for geometric accuracy [S1][S2, unofficial]. Unlike standard color-only rasterization, this family extends the accumulation pipeline to include geometric attributes, allowing gradients to flow from depth or normal losses back to Gaussian parameters (position, scale, rotation) [S1][S2, unofficial]. It sets itself apart from post-hoc depth gradient methods by computing normals via alpha-compositing of the Gaussians' intrinsic shortest-axis orientations, ensuring that updates to rotation and scale directly influence the normal estimate [S1].

## Shared principles
The core mechanism relies on approximating the surface normal of each 3D Gaussian as the axis with the minimum scaling coefficient, under the assumption that Gaussians converge to flat, disc-like surfels during optimization [S1].

**Normal Extraction:**
For each Gaussian $i$ with rotation matrix $\mathbf{R}_i$ (derived from quaternion $q_i$) and scaling coefficients $\boldsymbol{s}_i = (s_1, s_2, s_3)$, the geometric normal $\hat{\boldsymbol{n}}_i$ is the column of $\mathbf{R}_i$ corresponding to the minimum scale: [S1]
$$
\hat{\boldsymbol{n}}_i = \mathbf{R}_i \cdot \text{OneHot}(\arg\min(s_1, s_2, s_3))
$$
where $\text{OneHot}(k)$ is a unit vector with 1 at index $k$ and 0 elsewhere [S1]. The rotation matrix $\mathbf{R}_i$ from quaternion $q_i=(w,x,y,z)^\top$ is: [S1]
$$
\mathbf{R}_i = \begin{bmatrix} 1 - 2(y^2+z^2) & 2(xy-wz) & 2(xz+wy) \\ 2(xy+wz) & 1 - 2(x^2+z^2) & 2(yz-wx) \\ 2(xz-wy) & 2(yz+wx) & 1 - 2(x^2+y^2) \end{bmatrix}
$$

**Orientation Correction:**
Normals are transformed into camera space using the camera rotation matrix $\mathbf{R}_{cam}$: $\boldsymbol{n}_i^{cam} = \mathbf{R}_{cam} \hat{\boldsymbol{n}}_i$ [G]. To ensure consistent orientation, if the dot product with the camera viewing direction $\boldsymbol{v} = (0, 0, 1)^\top$ is negative ($\boldsymbol{v} \cdot \boldsymbol{n}_i^{cam} < 0$), the normal is flipped: $\boldsymbol{n}_i^{cam} \leftarrow -\boldsymbol{n}_i^{cam}$ [G].

**Alpha Compositing:**
Geometric attributes are accumulated per pixel using alpha compositing, similar to color accumulation [G]. For a pixel with sorted contributing Gaussians $i \in N$ (front-to-back), let $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ be the transmittance [G]. The accumulated normal $\hat{\boldsymbol{N}}$ and depth numerator $\hat{D}_{num}$ are: [S1][S2, unofficial]
$$
\hat{\boldsymbol{N}} = \sum_{i \in N} \boldsymbol{n}_i^{cam} \alpha_i T_i, \quad \hat{D}_{num} = \sum_{i \in N} d_i \alpha_i T_i
$$
The accumulated opacity is $\alpha_{pix} = \sum_{i \in N} \alpha_i T_i$ [G].

**Normalization:**
The final normal is normalized to unit length: $\hat{\boldsymbol{N}}_{final} = \hat{\boldsymbol{N}} / (\|\hat{\boldsymbol{N}}\| + \epsilon)$ [G]. If $\|\hat{\boldsymbol{N}}\| < \epsilon$, it defaults to $(0,0,1)^\top$ [G]. The final depth is normalized by accumulated opacity: $\hat{D}_{final} = \hat{D}_{num} / (\alpha_{pix} + \epsilon)$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def depth_normal_forward(gaussians, camera_rot, image_h, image_w):
    """
    Computes per-pixel normals and depth via alpha-compositing of Gaussian geometry.
    """
    eps = 1e-6
    normals = np.zeros((image_h, image_w, 3))
    depths = np.zeros((image_h, image_w))
    n_gaussians = len(gaussians)
    normals_cam = np.zeros((n_gaussians, 3))
    
    for i, g in enumerate(gaussians):
        w, x, y, z = g['quat']
        R = np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
        ])
        s = g['scale']
        min_idx = int(np.argmin(s))
        n_world = R[:, min_idx]
        n_cam = camera_rot @ n_world
        if np.dot(n_cam, np.array([0.0, 0.0, 1.0])) < 0:
            n_cam = -n_cam
        normals_cam[i] = n_cam

    for y in range(image_h):
        for x in range(image_w):
            contributing_indices = [] # Not given in the sources; provided by the parent rasterizer.
            if not contributing_indices:
                continue
            T = 1.0
            acc_normal = np.zeros(3)
            acc_depth_num = 0.0
            acc_alpha = 0.0
            for idx in contributing_indices:
                g = gaussians[idx]
                n_cam = normals_cam[idx]
                alpha = g['alpha']
                depth = g['depth']
                weight = alpha * T
                acc_normal += n_cam * weight
                acc_depth_num += depth * weight
                acc_alpha += weight
                T *= (1.0 - alpha)
            norm_val = np.linalg.norm(acc_normal)
            if norm_val > eps:
                normals[y, x] = acc_normal / (norm_val + eps)
            else:
                normals[y, x] = np.array([0.0, 0.0, 1.0])
            if acc_alpha > eps:
                depths[y, x] = acc_depth_num / acc_alpha
            else:
                depths[y, x] = 0.0
    return normals, depths
```

## Subtopics

### [Gaussian Normal Estimation](13447-gaussian-normal-estimation.md)
Derives per-pixel surface normals directly from Gaussian geometry during rasterization, providing a differentiable normal map for supervision without additional learnable parameters. It differs from post-hoc methods by computing normals via alpha-compositing of the shortest-axis orientation, ensuring rotation/scale updates directly influence the estimate. Choose this when differentiable normal supervision is required for geometric regularization.

### [Differentiable Gaussian Rasterization with Plane/Depth Output](19257-differentiable-gaussian-rasterization-with-plane-depth-outpu.md)
Extends the rasterizer to output differentiable plane depth and normal maps alongside color. It differs from standard rasterization by maintaining additional per-pixel accumulators for geometry attributes, accumulated via alpha compositing. Choose this when explicit depth/normal tensor outputs are needed for downstream tasks or loss computation.

### [Normal Consistency Regularization](24529-normal-consistency-regularization.md)
A geometric constraint ensuring oriented 2D Gaussian surface elements align with underlying scene geometry by penalizing the angular difference between the splat's normal and the estimated surface normal derived from depth map gradients. Unlike sibling methods focusing on rasterization outputs, this explicitly enforces local surface alignment during optimization. Choose this to resolve misaligned splats in geometrically accurate radiance fields.

### Normal Prediction from Gaussians
**Definition:** Approximating the normal direction of a Gaussian using the axis with the minimum scaling coefficient, assuming Gaussians become flat, disc-like during optimization [S1].
**Formula:** Geometric normal for Gaussian $i$: $\hat{\boldsymbol{n}}_i = R \cdot \text{OneHot}(\arg\min(s_1, s_2, s_3))$, where $R \in SO(3)$ is the rotation matrix from quaternion $q$, and $s \in \mathbb{R}^3$ are scaling coefficients [S1]. Rotation matrix $R$ from quaternion $q=(w,x,y,z)^\top$: $R = \begin{bmatrix} 1 - 2(y^2+z^2) & 2(xy-wz) & 2(xz+wy) \\ 2(xy+wz) & 1 - 2(x^2+z^2) & 2(yz-wx) \\ 2(xz-wy) & 2(yz+wx) & 1 - 2(x^2+y^2) \end{bmatrix}$ [S1].

### Depth-aware Gaussian Rasterization
**Definition:** Rasterizes Gaussians while computing depth, discriminants, and group indices for depth-based rendering [S2, unofficial].
**Step:** 1. Pack args (omits `flag_max_count`, includes `culling`) [S2, unofficial]. 2. Call `_C.rasterize_gaussians_depth(*args)` [S2, unofficial]. 3. Return dict with keys: render, out_pts, rendered_depth, discriminants, gidx, accum_alpha [S2, unofficial].

## Background
The concept of using Gaussians as surfels with normals derived from their covariance structure originates from the foundational 3D Gaussian Splatting paper [G]. The specific application of normal prediction via minimum scaling axes and normal consistency regularization for geometric refinement was introduced in "DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing" [S1].

## Sources
[S1] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
[S2] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
