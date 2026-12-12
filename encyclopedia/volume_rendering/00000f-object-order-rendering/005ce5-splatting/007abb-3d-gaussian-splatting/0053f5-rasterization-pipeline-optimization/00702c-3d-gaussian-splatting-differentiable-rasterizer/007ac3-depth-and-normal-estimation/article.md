# Depth and Normal Estimation


## Overview
Depth and Normal Estimation extracts geometric information (surface normals and depth) from the learned 3D Gaussian representation by treating Gaussians as surfels with associated depth and normal attributes, which are accumulated via alpha compositing [S1]. Unlike standard color-only rasterization, this method maintains additional per-pixel accumulators for depth and normals, and unlike triangle-based reconstruction, it operates directly on the continuous Gaussian field without explicit mesh extraction during the forward pass [S2, unofficial]. It differs from post-hoc depth-gradient methods by computing normals directly from the geometric properties of the Gaussians during rasterization, ensuring that updates to the Gaussian's rotation and scale directly influence the normal estimate [S1].

## Shared principles
The core mechanism relies on approximating the surface normal of each 3D Gaussian by its shortest axis, under the assumption that Gaussians become flat, disc-like surfels during optimization [S1]. This normal is alpha-composited along with depth values to produce per-pixel estimates [S1].

**Normal Extraction:**
For each Gaussian $i$, the geometric normal $\hat{\boldsymbol{n}}_i$ is derived from the rotation matrix $\mathbf{R}_i$ and scaling coefficients $\boldsymbol{s}_i = (s_1, s_2, s_3)$ [S1]. The normal corresponds to the column of $\mathbf{R}_i$ associated with the minimum scaling coefficient [S1]:
$$
\hat{\boldsymbol{n}}_i = \mathbf{R}_i \cdot \text{OneHot}(\arg\min(s_1, s_2, s_3))
$$
where $\text{OneHot}(k)$ is a unit vector with 1 at index $k$ and 0 elsewhere [G]. The rotation matrix $\mathbf{R}_i$ is computed from the quaternion $q_i=(w,x,y,z)^\top$ as [S1]:
$$
\mathbf{R}_i = \begin{bmatrix} 1 - 2(y^2+z^2) & 2(xy-wz) & 2(xz+wy) \\ 2(xy+wz) & 1 - 2(x^2+z^2) & 2(yz-wx) \\ 2(xz-wy) & 2(yz+wx) & 1 - 2(x^2+y^2) \end{bmatrix}
$$

**Orientation Correction:**
The normal is transformed into camera space using the camera rotation matrix $\mathbf{R}_{cam}$:
$$
\boldsymbol{n}_i^{cam} = \mathbf{R}_{cam} \hat{\boldsymbol{n}}_i
$$
The orientation is corrected relative to the camera viewing direction $\boldsymbol{v} = (0, 0, 1)^\top$ in camera space [S1]. If $\boldsymbol{v} \cdot \boldsymbol{n}_i^{cam} < 0$, the normal is flipped to ensure it faces the camera [S1]:
$$
\text{if } \boldsymbol{v} \cdot \boldsymbol{n}_i^{cam} < 0: \quad \boldsymbol{n}_i^{cam} \leftarrow -\boldsymbol{n}_i^{cam}
$$

**Alpha Compositing:**
For each pixel, Gaussians are sorted front-to-back [G]. Let $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ be the transmittance [G]. The per-pixel normal $\hat{\boldsymbol{N}}$ and depth numerator $\hat{D}_{num}$ are accumulated as [S1]:
$$
\hat{\boldsymbol{N}} = \sum_{i \in N} \boldsymbol{n}_i^{cam} \alpha_i T_i
$$
$$
\hat{D}_{num} = \sum_{i \in N} d_i \alpha_i T_i
$$
where $d_i$ is the depth of the Gaussian center along the camera viewing axis [S1]. The accumulated opacity is $\alpha_{pix} = \sum_{i \in N} \alpha_i T_i$ [S1].

**Normalization:**
The final normal is normalized to unit length [G]. If the accumulated normal magnitude is below a threshold $\epsilon$, it defaults to the view direction [G]:
$$
\hat{\boldsymbol{N}}_{final} = \begin{cases} \frac{\hat{\boldsymbol{N}}}{\|\hat{\boldsymbol{N}}\| + \epsilon} & \text{if } \|\hat{\boldsymbol{N}}\| > \epsilon \\ (0, 0, 1)^\top & \text{otherwise} \end{cases}
$$
The final depth is normalized by the accumulated opacity to handle transparency [G]:
$$
\hat{D}_{final} = \begin{cases} \frac{\hat{D}_{num}}{\alpha_{pix}} & \text{if } \alpha_{pix} > \epsilon \\ 0 & \text{otherwise} \end{cases}
$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gaussian_normal_estimation(gaussians, camera_rot, image_h, image_w):
    normals = np.zeros((image_h, image_w, 3))
    depths = np.zeros((image_h, image_w))
    eps = 1e-6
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
            # Not given in the sources; provided by the parent rasterizer.
            contributing_indices = []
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
Derives per-pixel surface normals directly from the geometric properties of 3D Gaussians during rasterization, providing a differentiable normal map for supervision without requiring additional learnable parameters. It computes normals by alpha-compositing the shortest-axis orientation, ensuring updates to rotation and scale influence the estimate. Choose this when differentiable normal supervision is needed for regularization or meshing.

### [Differentiable Gaussian Rasterization with Plane/Depth Output](19257-differentiable-gaussian-rasterization-with-plane-depth-outpu.md)
Extends the standard rasterizer to output differentiable plane depth and normal maps alongside color. It solves the problem of extracting geometric information by maintaining additional per-pixel accumulators. Choose this when full geometry maps (depth and normals) are required alongside color for downstream tasks like mesh extraction or depth-based rendering.

### Normal Prediction from Gaussians
**Definition:** Approximating the normal direction of a Gaussian using the axis with the minimum scaling coefficient, assuming Gaussians become flat, disc-like during optimization [S1].
**Formula:** Geometric normal for Gaussian $i$: $\hat{\boldsymbol{n}}_i = R \cdot \text{OneHot}(\arg\min(s_1, s_2, s_3))$, where $R \in SO(3)$ is the rotation matrix from quaternion $q$, and $s \in \mathbb{R}^3$ are scaling coefficients [S1]. Rotation matrix $R$ from quaternion $q=(w,x,y,z)^\top$: $R = \begin{bmatrix} 1 - 2(y^2+z^2) & 2(xy-wz) & 2(xz+wy) \\ 2(xy+wz) & 1 - 2(x^2+z^2) & 2(yz-wx) \\ 2(xz-wy) & 2(yz+wx) & 1 - 2(x^2+y^2) \end{bmatrix}$ [S1].

### Depth-aware Gaussian Rasterization
**Definition:** Rasterizes Gaussians while computing depth, discriminants, and group indices for depth-based rendering [S2, unofficial].
**Steps:** 1. Pack args (omits `flag_max_count`, includes `culling`) [S2, unofficial]. 2. Call `_C.rasterize_gaussians_depth(*args)` [S2, unofficial]. 3. Return dict with keys: render, out_pts, rendered_depth, discriminants, gidx, accum_alpha [S2, unofficial].

## Background
The method of estimating normals from the shortest axis of 3D Gaussians was introduced in "DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing" [S1]. The authors observed that during optimization, Gaussians tend to become flat, disc-like surfels, making the smallest scaling axis a reliable proxy for the surface normal [S1]. This approach allows for the computation of differentiable normal maps that can be used for regularization losses (e.g., total variation smoothness) and depth/normal priors [S1]. The technique is integrated into the differentiable rasterization pipeline, allowing gradients to flow back to the Gaussian parameters [S1]. Variants such as depth-aware rasterization have been implemented in repositories like EGGS [S2, unofficial] to support depth-based rendering and grouping.

## Sources
[S1] DN-Splatter: Depth and Normal Priors for Gaussian Splatting and Meshing, https://doi.org/10.1109/wacv61041.2025.00241, fetched 2026-10-26
[S2] Ingyu-Jeong/EGGS, https://github.com/Ingyu-Jeong/EGGS, fetched 2026-10-26 (unofficial)
