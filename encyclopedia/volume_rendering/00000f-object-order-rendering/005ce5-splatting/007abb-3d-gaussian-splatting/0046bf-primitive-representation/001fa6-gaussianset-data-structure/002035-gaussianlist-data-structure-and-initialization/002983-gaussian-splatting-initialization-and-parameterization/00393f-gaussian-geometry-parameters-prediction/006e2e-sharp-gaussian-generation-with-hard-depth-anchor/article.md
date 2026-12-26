# SHARP Gaussian Generation with Hard Depth Anchor

Also called: Hard-depth SHARP, SplatMend SHARP generation

## Overview
This method generates SHARP Gaussians for hole filling in 3D Gaussian Splatting by bypassing the learned Alignment UNet of the original SHARP pipeline and using completed camera-Z depth as the primary anchor [S1, unofficial]. It maintains the five-channel decoder contract by feeding SHARP's monocular relative gap as the second channel [S1, unofficial].

## How it works
**Inputs:** Input image, depth map, hole mask, camera JSON (intrinsics/extrinsics), SHARP model checkpoint, base Gaussian PLY [S1, unofficial].
**Outputs:** Generated Gaussian PLY with filled holes [S1, unofficial].

**Data Structures:**
*   `GaussianSet`: Fields include `mean_vectors`, `singular_values`, `quaternions` with shape `(B, C, H, W, D)` and `opacities` with shape `(B, C, H, W)` [S1, unofficial].

**Steps:**
1.  **Preparation:** Load SHARP predictor and inputs (image, depth, hole mask, camera JSON, checkpoint) [S1, unofficial].
2.  **Validation:** Check that `gsplat` CUDA backend loads; raise `RuntimeError` if unavailable [S1, unofficial]. Verify camera is not orthographic and all per-Gaussian transforms are zero; raise `RuntimeError` otherwise [S1, unofficial].
3.  **Flattening:** Permute `mean_vectors`, `singular_values`, `quaternions` from `(B, C, H, W, D)` to `(B, H*W, D)` and flatten `opacities` to `(B, H*W)` [S1, unofficial].
4.  **Depth Channel Construction:** Channel 1 is completed camera-Z depth; Channel 2 is SHARP's monocular relative gap; Channels 3-5 are unspecified [S1, unofficial].
5.  **Quantile Computation:** Calculate tensor quantiles $p_{01}, p_{10}, \text{median}, p_{90}, p_{99}$ from flattened tensor values [S1, unofficial].
6.  **Tangent Estimation:** Compute forward/backward edges via finite-difference surface along axis [S1, unofficial]. Compute norms, cosine similarity, and norm ratio [S1, unofficial]. Mark consistent if cosine similarity $> 0.25$ and norm ratio $< 3.0$ [S1, unofficial]. Set tangent to average of forward/backward if consistent, else the shorter vector [S1, unofficial]. Clamp tangent norm to $[0.5 \times \text{baseline}, \text{max\_stretch} \times \text{baseline}]$ [S1, unofficial].
7.  **Covariance Calculation:** Compute surface Jacobian covariance from surface points, layer size, focal length, image dimensions, tangent sigma, normal ratios, and max stretch [S1, unofficial].
8.  **Generation:** Pass channels through SHARP decoder to generate Gaussian parameters [S1, unofficial].
9.  **Post-processing:** Crop and blend a six-ring patch, append to base PLY, and validate [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def generate_sharp_gaussians(image, depth, hole_mask, camera_json, checkpoint, base_gaussians):
    # 1. Validation
    # Source requires gsplat CUDA backend; raises RuntimeError if unavailable [S1, unofficial]
    # Source requires non-orthographic camera; raises RuntimeError if ortho [S1, unofficial]
    # Source requires all per-Gaussian transforms to be zero; raises RuntimeError otherwise [S1, unofficial]
    if camera_json.is_orthographic:
        raise RuntimeError("Orthographic cameras not supported")
    if torch.any(base_gaussians.transforms != 0):
        raise RuntimeError("Per-Gaussian transforms not supported")

    # 2. Flatten Gaussians
    B, C, H, W, D = base_gaussians.mean_vectors.shape
    mean_flat = base_gaussians.mean_vectors.permute(0, 2, 3, 4, 1).reshape(B, H * W, D)
    sing_flat = base_gaussians.singular_values.permute(0, 2, 3, 4, 1).reshape(B, H * W, D)
    quat_flat = base_gaussians.quaternions.permute(0, 2, 3, 4, 1).reshape(B, H * W, D)
    opac_flat = base_gaussians.opacities.reshape(B, H * W)

    # 3. Depth Channels
    # Channel 1: Completed camera-Z depth [S1, unofficial]
    depth_ch1 = depth
    # Channel 2: SHARP monocular relative gap [S1, unofficial]
    # Exact computation for the relative gap is not given in the sources [G]
    depth_ch2 = torch.zeros_like(depth_ch1)
    # Channels 3-5: Not given in the sources [S1, unofficial]
    depth_ch3 = torch.zeros_like(depth_ch1)
    depth_ch4 = torch.zeros_like(depth_ch1)
    depth_ch5 = torch.zeros_like(depth_ch1)

    # 4. Quantiles
    p01 = torch.quantile(mean_flat, 0.01, dim=1)
    p10 = torch.quantile(mean_flat, 0.10, dim=1)
    median = torch.quantile(mean_flat, 0.50, dim=1)
    p90 = torch.quantile(mean_flat, 0.90, dim=1)
    p99 = torch.quantile(mean_flat, 0.99, dim=1)

    # 5. Tangent Estimation
    # Finite-difference surface along axis [S1, unofficial]
    forward_edges = depth_ch1[:, 1:, :] - depth_ch1[:, :-1, :]
    backward_edges = depth_ch1[:, :-1, :] - depth_ch1[:, 1:, :]
    forward_norm = torch.norm(forward_edges, dim=-1, keepdim=True)
    backward_norm = torch.norm(backward_edges, dim=-1, keepdim=True)
    cosine_sim = torch.sum(forward_edges * backward_edges, dim=-1, keepdim=True) / (forward_norm * backward_norm + 1e-8)
    norm_ratio = forward_norm / (backward_norm + 1e-8)

    # Consistent if cosine > 0.25 and norm_ratio < 3.0 [S1, unofficial]
    consistent = (cosine_sim > 0.25) & (norm_ratio < 3.0)
    # Tangent is average of forward/backward if consistent, else shorter vector [S1, unofficial]
    tangent = torch.where(consistent, (forward_edges + backward_edges) / 2.0,
                          torch.where(forward_norm < backward_norm, forward_edges, backward_edges))

    # Clamp norm to [0.5*baseline, max_stretch*baseline] [S1, unofficial]
    # baseline and max_stretch values are not given in the sources [G]
    baseline = 1.0
    max_stretch = 2.0
    tangent_norm = torch.clamp(torch.norm(tangent, dim=-1, keepdim=True), 0.5 * baseline, max_stretch * baseline)
    tangent = tangent / (torch.norm(tangent, dim=-1, keepdim=True) + 1e-8) * tangent_norm

    # 6. Covariance
    # Compute surface Jacobian covariance from surface points, layer size, focal length, image dimensions, tangent sigma, normal ratios, and max stretch [S1, unofficial]
    # Exact formula is not given in the sources [G]
    covariance = torch.zeros_like(tangent)

    # 7. SHARP Decoder
    # Pass channels through SHARP decoder to generate Gaussian parameters [S1, unofficial]
    # Exact decoder implementation is not given in the sources [G]
    gaussians = torch.zeros_like(mean_flat)

    # 8. Post-processing
    # Crop and blend a six-ring patch, append to base PLY, and validate [S1, unofficial]
    # Exact crop/blend logic is not given in the sources [G]
    final_ply = base_gaussians
    return final_ply
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Performance:** Validated on Windows, RTX 5070 Ti (`sm_120`), CUDA Toolkit 12.8 [S1, unofficial].
*   **Strengths:** Bypasses learned Alignment UNet, reducing reliance on complex alignment networks [S1, unofficial].
*   **Limitations:** Requires specific CUDA backend (`gsplat`); does not support orthographic cameras or per-Gaussian transforms [S1, unofficial].
*   **When to use:** Hole filling in 3DGS where explicit depth anchoring is preferred over learned alignment [S1, unofficial].
*   **When not to use:** Orthographic camera setups or when per-Gaussian transforms are required [S1, unofficial].

## Background
Originated from the SplatMend project by zjllllllllll [S1, unofficial]. It adapts Apple's SHARP model for 3DGS hole filling by modifying the input pipeline to use hard depth anchors instead of learned alignment [S1, unofficial]. The method is part of a six-step depth-anchored pipeline for repairing 3DGS scenes [S1, unofficial].

## Sources
[S1] zjllllllllll/SplatMend, https://github.com/zjllllllllll/SplatMend, fetched 2026-10-27 (unofficial)
