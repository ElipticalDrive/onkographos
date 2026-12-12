# Differentiable Gaussian Rasterization with Plane/Depth Output

Also called: GaussianRasterizer, diff-plane-rasterization

## Overview
Extends the 3D Gaussian Splatting rasterizer to output differentiable plane depth and normal maps alongside color [S1, unofficial]. It differs from standard color-only rasterization by maintaining additional per-pixel accumulators for geometry attributes, which are accumulated via alpha compositing [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** `means3D` $(N, 3)$, `scales` $(N, 3)$, `rotations` $(N, 4)$ quaternions, `opacities` $(N, 1)$, `colors_precomp` $(N, C)$, `all_maps` $(N, K)$ for plane depth and normals, and `raster_settings` containing `viewmatrix`, `projmatrix`, `tanfovx`, `tanfovy`, `image_height`, `image_width`, `campos`, `bg`, and `render_geo` [S1, unofficial].
*   **Outputs:** `color` $(H, W, C)$, `radii` $(N)$ visibility mask, `out_observe`, `out_all_map` $(H, W, K)$ geometry maps, and `out_plane_depth` $(H, W)$ [S1, unofficial].

**Data Structures:**
The implementation relies on a CUDA/C++ backend [S1, unofficial]. Key buffers include `geomBuffer` for Gaussian indices and bounding boxes, `binningBuffer` for pixel-to-Gaussian mapping, and `imgBuffer` for intermediate per-pixel accumulation [S1, unofficial].

**Method Steps:**

1.  **Normal Extraction & Transformation:** Compute the rotation matrix $\mathbf{R}_i$ from quaternion $q=(w,x,y,z)^\top$ [G]. Derive the geometric normal $\hat{\boldsymbol{n}}_i$ as the column of $\mathbf{R}_i$ corresponding to the minimum scale coefficient:
    $$
    \hat{\boldsymbol{n}}_i = \mathbf{R}_i \cdot \text{OneHot}(\arg\min(s_1, s_2, s_3))
    $$
    [S1, unofficial]. Transform $\hat{\boldsymbol{n}}_i$ and the Gaussian center into camera space using the view matrix [G].

2.  **Orientation Correction:** Check the dot product of the camera-space normal $\boldsymbol{n}_i$ and the camera viewing direction $\boldsymbol{v} = (0, 0, 1)^\top$. If $\boldsymbol{v} \cdot \boldsymbol{n}_i < 0$, flip the normal: $\boldsymbol{n}_i \leftarrow -\boldsymbol{n}_i$ [S1, unofficial].

3.  **Alpha Compositing:** Project Gaussians to 2D, sort contributing Gaussians per pixel front-to-back, and accumulate attributes. For a pixel with sorted Gaussians $i \in N$, compute transmittance $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [G]. Accumulate normal $\boldsymbol{N}_{\text{acc}} = \sum_{i \in N} \boldsymbol{n}_i \alpha_i T_i$, depth $D_{\text{acc}} = \sum_{i \in N} d_i \alpha_i T_i$, and color $C_{\text{acc}} = \sum_{i \in N} c_i \alpha_i T_i$ [S1, unofficial]. Normalize the normal: $\hat{\boldsymbol{N}} = \boldsymbol{N}_{\text{acc}} / (\|\boldsymbol{N}_{\text{acc}}\| + \epsilon)$ [G]. Normalize depth by accumulated opacity: $D = D_{\text{acc}} / (\sum_{i \in N} \alpha_i T_i + \epsilon)$ [G].

4.  **Backward Pass:** Restore saved tensors (`out_all_map`, `colors_precomp`, `all_maps`, `means3D`, `scales`, `rotations`, `cov3Ds_precomp`, `radii`, `sh`, `geomBuffer`, `binningBuffer`, `imgBuffer`) [S1, unofficial]. Invoke the backward kernel with gradients `grad_out_color`, `grad_out_all_map`, `grad_out_plane_depth` [S1, unofficial]. Return gradients for `means3D`, `means2D`, `sh`, `colors_precomp`, `opacities`, `scales`, `rotations`, `cov3Ds_precomp`, and `grad_all_map` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def diff_gaussian_rasterize_forward(means3D, scales, rotations, opacities, colors_precomp, all_maps,
                                    viewmatrix, projmatrix, tanfovx, tanfovy, image_height, image_width,
                                    campos, bg_color, render_geo=True):
    # 1. Compute normals from rotation matrices and minimum scale axes
    # R_i is computed from quaternion q=(w,x,y,z)
    # n_i = R_i[:, argmin(s_i)]
    # Transform n_i and means3D to camera space using viewmatrix

    # 2. Orientation correction: flip n_i if dot(n_i, (0,0,1)) < 0

    # 3. Project to 2D, sort front-to-back per pixel, and accumulate
    # The CUDA/C++ backend handles spatial hashing, projection, sorting,
    # and alpha compositing in a single kernel.
    # Inputs to the backend match the forward args tuple.
    # color, radii, out_observe, out_all_map, out_plane_depth = backend_kernel(...)

    # Return placeholders to satisfy Python syntax requirements
    color = torch.zeros(image_height, image_width, 3)
    radii = torch.zeros(len(means3D), dtype=torch.int32)
    out_observe = torch.zeros(image_height, image_width, dtype=torch.bool)
    out_all_map = torch.zeros(image_height, image_width, 4)
    out_plane_depth = torch.zeros(image_height, image_width)

    return color, radii, out_observe, out_all_map, out_plane_depth

def diff_gaussian_rasterize_backward(
    grad_color, grad_all_map, grad_plane_depth,
    means3D, scales, rotations, opacities, colors_precomp, all_maps,
    viewmatrix, projmatrix, tanfovx, tanfovy, image_height, image_width,
    campos, geomBuffer, binningBuffer, imgBuffer, radii, render_geo
):
    # Restore saved tensors from forward pass context
    # Invoke backward kernel with accumulated gradients
    # grad_means2D, grad_means2D_abs, grad_colors_precomp, grad_opacities, \
    # grad_means3D, grad_cov3Ds_precomp, grad_sh, grad_scales, grad_rotations, \
    # grad_all_map = backend_kernel_backward(...)

    # Return gradients for optimization
    return grad_means3D, grad_scales, grad_rotations, grad_opacities, grad_colors_precomp, grad_all_map
```

**Parameters:**
*   `render_geo`: Boolean flag to enable geometry output [S1, unofficial].
*   `bg_color`: Background color tensor [S1, unofficial].
*   `epsilon`: Small constant for normalization to prevent division by zero [G].

**Edge Cases and Pitfalls:**
*   **Debug Mode:** If debug mode is enabled, tensors are copied to CPU before calling the C++ rasterizer to prevent corruption during exceptions. Snapshots `snapshot_fw.dump` or `snapshot_bw.dump` are saved [S1, unofficial].
*   **Zero Accumulation:** If a pixel has no contributing Gaussians, the normal defaults to $(0, 0, 1)$ and depth to $0$ [G].
*   **Precision:** Floating-point precision issues may arise in the accumulation of transmittance $T_i$ for deep scenes [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Differentiable end-to-end, allowing joint optimization of geometry and appearance. Fast rasterization via CUDA [S1, unofficial].
*   **Limitations:** Geometry quality depends on the Gaussian representation; thin structures may be lost. Mesh extraction requires post-processing (e.g., TSDF fusion) [S1, unofficial].
*   **When to use:** When differentiable geometry extraction is needed for downstream tasks like mesh reconstruction or normal supervision [S1, unofficial].
*   **When not to use:** When high-precision, watertight meshes are required directly from the rasterizer [S1, unofficial].

## Background
This method is part of the 3D Gaussian Splatting ecosystem, specifically the implementation found in the PGSR repository [S1, unofficial]. It extends the original 3DGS rasterizer to support geometry outputs, enabling applications like real-time normal estimation and depth prediction from learned Gaussian fields [S1, unofficial]. The approach leverages the assumption that Gaussians approximate surfels, allowing normals to be derived from the covariance matrix's principal axes [S1, unofficial].

## Sources
[S1] zju3dv/PGSR, https://github.com/zju3dv/PGSR, fetched 2026-10-27 (unofficial)
