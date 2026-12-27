# Differentiable Gaussian Rasterization with Plane/Depth Output

Also called: GaussianRasterizer, diff-plane-rasterization

## Overview
Extends the 3D Gaussian Splatting rasterizer to output differentiable plane depth and normal maps alongside color [S1, unofficial]. The method adds geometry accumulators to the standard forward and backward CUDA kernels [S1, unofficial].

## How it works
**Inputs and Outputs:**
Inputs include `means3D`, `scales`, `rotations`, `opacities`, `colors_precomp`, `all_maps`, and `raster_settings` containing `viewmatrix`, `projmatrix`, `tanfovx`, `tanfovy`, `image_height`, `image_width`, `campos`, `bg`, and `render_geo` [S1, unofficial]. Outputs are `color`, `radii`, `out_observe`, `out_all_map`, and `out_plane_depth` [S1, unofficial].

**Data Structures:**
The implementation relies on a C++/CUDA backend [S1, unofficial]. Key buffers include `geomBuffer` for Gaussian indices, `binningBuffer` for pixel-to-Gaussian mapping, and `imgBuffer` for intermediate per-pixel accumulation [S1, unofficial].

**Method Steps:**
1. **Normal Extraction:** Compute the rotation matrix $\mathbf{R}_i$ from quaternion $q=(w,x,y,z)^\top$ [G]. Derive the geometric normal $\hat{\boldsymbol{n}}_i$ as the column of $\mathbf{R}_i$ corresponding to the minimum scale coefficient:
   $$
   \hat{\boldsymbol{n}}_i = \mathbf{R}_i \cdot \text{OneHot}(\arg\min(s_1, s_2, s_3))
   $$
   [S1, unofficial]. Transform $\hat{\boldsymbol{n}}_i$ and the Gaussian center into camera space using the view matrix [G].
2. **Orientation Correction:** Check the dot product of the camera-space normal $\boldsymbol{n}_i^{cam}$ and the camera viewing direction $\boldsymbol{v} = (0, 0, 1)^\top$ [G]. If $\boldsymbol{v} \cdot \boldsymbol{n}_i^{cam} < 0$, flip the normal: $\boldsymbol{n}_i^{cam} \leftarrow -\boldsymbol{n}_i^{cam}$ [G].
3. **Alpha Compositing:** Project Gaussians to 2D, sort contributing Gaussians per pixel front-to-back, and accumulate attributes [G]. For a pixel with sorted Gaussians $i \in N$, compute transmittance $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [G]. Accumulate normal $\hat{\boldsymbol{N}} = \sum_{i \in N} \boldsymbol{n}_i^{cam} \alpha_i T_i$ and depth numerator $\hat{D}_{num} = \sum_{i \in N} d_i \alpha_i T_i$ [S1, unofficial]. Accumulate opacity $\alpha_{pix} = \sum_{i \in N} \alpha_i T_i$ [G].
4. **Normalization:** Normalize the normal to unit length: $\hat{\boldsymbol{N}}_{final} = \hat{\boldsymbol{N}} / (\|\hat{\boldsymbol{N}}\| + \epsilon)$ [G]. If $\|\hat{\boldsymbol{N}}\| < \epsilon$, default the normal to $(0,0,1)^\top$ [G]. Normalize depth by accumulated opacity: $\hat{D}_{final} = \hat{D}_{num} / (\alpha_{pix} + \epsilon)$ [G].
5. **Backward Pass:** Restore saved tensors (`out_all_map`, `colors_precomp`, `all_maps`, `means3D`, `scales`, `rotations`, `cov3Ds_precomp`, `radii`, `sh`, `geomBuffer`, `binningBuffer`, `imgBuffer`) [S1, unofficial]. Invoke the backward kernel with gradients `grad_out_color`, `grad_out_all_map`, `grad_out_plane_depth` [S1, unofficial]. Return gradients for `means3D`, `means2D`, `means2D_abs`, `colors_precomp`, `opacities`, `scales`, `rotations`, `cov3Ds_precomp`, `sh`, and `grad_all_map` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def diff_gaussian_rasterize_forward(gaussians, camera_rot, image_h, image_w):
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

**Parameters:**
`render_geo` enables geometry output [S1, unofficial]. `bg_color` sets the background color tensor [S1, unofficial]. `epsilon` prevents division by zero during normalization [G].

**Edge Cases and Pitfalls:**
Debug mode copies tensors to CPU before calling the C++ rasterizer to prevent corruption during exceptions [S1, unofficial]. Snapshots `snapshot_fw.dump` or `snapshot_bw.dump` are saved for debugging [S1, unofficial]. Zero accumulation defaults the normal to $(0, 0, 1)$ and depth to $0$ [G]. Floating-point precision issues may arise in the accumulation of transmittance $T_i$ for deep scenes [G].

## Operating characteristics
Time complexity is not given in the sources. Memory complexity is not given in the sources. Strengths include differentiable end-to-end optimization and fast rasterization via CUDA [S1, unofficial]. Limitations include geometry quality depending on the Gaussian representation and the need for post-processing like TSDF fusion for mesh extraction [S1, unofficial].

## Background
This method extends the 3D Gaussian Splatting rasterizer implementation found in the PGSR repository [S1, unofficial]. It adds geometry output flags to the standard forward and backward CUDA kernels [S1, unofficial].

## Sources
[S1] zju3dv/PGSR, https://github.com/zju3dv/PGSR, fetched 2026-10-27 (unofficial)
