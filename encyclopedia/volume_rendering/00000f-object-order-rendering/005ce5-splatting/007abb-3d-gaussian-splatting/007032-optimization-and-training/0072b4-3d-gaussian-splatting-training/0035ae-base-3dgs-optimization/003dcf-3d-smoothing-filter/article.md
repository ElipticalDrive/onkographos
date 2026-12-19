# 3D Smoothing Filter

Also called: Maximal sampling rate filter, Mip-Splatting 3D filter

## Overview
The 3D Smoothing Filter prevents 3D Gaussian primitives from becoming smaller than the maximal sampling frequency induced by the training images, thereby mitigating aliasing artifacts during rendering at varying sampling rates [S1, unofficial]. It differs from its siblings, [iVR-GS Training](7578-ivr-gs-training.md) and [Two-stage Gaussian-Surfel (GES) Optimization](23119-two-stage-gaussian-surfel-ges-optimization.md), by explicitly constraining the Gaussian scale based on camera geometry rather than relying on separate shading attribute optimization or surfel-specific regularization [S1, unofficial].

## How it works
**Inputs:**
- $\mathbf{s}_k$: Scale vector of the $k$-th Gaussian.
- $o_k$: Opacity of the $k$-th Gaussian.
- $\mu_k$: 3D center position of the $k$-th Gaussian.
- $\{f_n, \text{extrinsics}_n\}_{n=1}^N$: Focal length in pixels and camera extrinsics for $N$ training views.
- $\kappa_{3D}$: Hyperparameter controlling variance (default 0.2) [S1, unofficial].

**Outputs:**
- $\hat{\mathbf{s}}_k$: Filtered scale vector.
- $\hat{o}_k$: Filtered opacity (optional; omitted in the simplified implementation) [S1, unofficial].

**Data Structures:**
- No persistent data structures are required beyond standard Gaussian attributes; $\hat{\nu}_k$ is computed on-the-fly or cached for periodic updates [S1, unofficial].

**Steps:**

1. **Compute Maximal Sampling Rate ($\hat{\nu}_k$):** For each Gaussian $k$, calculate the maximum sampling rate across all $N$ training images:
   $$\hat{\nu}_k = \max \left( \left\{ \mathbb{1}_n(\mu_k) \cdot \frac{f_n}{d_n} \right\}_{n=1}^N \right)$$
   where $\mathbb{1}_n(\mu_k)$ is an indicator function returning 1 if $\mu_k$ is visible in view $n$ and 0 otherwise, $f_n$ is the focal length in pixels, and $d_n$ is the z-depth of $\mu_k$ in the camera frame [S1, unofficial].

2. **Apply Filter (Standard Version):** Update scale and opacity to incorporate the Gaussian low-pass filter:
   $$\hat{\mathbf{s}}_k = \sqrt{\mathbf{s}_k^2 + \frac{\kappa_{3D}}{\hat{\nu}_k^2}} \quad \text{and} \quad \hat{o}_k = \sqrt{\frac{|\text{diag}(\mathbf{s}_k^2)|}{|\text{diag}(\mathbf{s}_k^2 + \frac{\kappa_{3D}}{\hat{\nu}_k})|}} o_k$$
   where $\text{diag}(\cdot)$ extracts the diagonal elements of the scale covariance matrix [S1, unofficial].

3. **Apply Filter (Simplified Version):** In-place clip scales from below after each optimizer step to avoid opacity modification and gradient overhead:
   $$\mathbf{s}_k = \max\left(\mathbf{s}_k, \frac{\sqrt{\kappa_{3D}}}{\hat{\nu}_k}\right)$$
   This retains the anti-aliasing benefits while being significantly cheaper [S1, unofficial].

4. **Update Frequency:** Recompute $\hat{\nu}_k$ for all Gaussians every 100 training iterations, as $\mu_k$ changes during optimization [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def project_z_depth(point, extrinsics):
    # extrinsics: 3x4 matrix [R|t]
    R = extrinsics[:, :3]
    t = extrinsics[:, 3]
    cam_point = R.T @ (point - t)
    return cam_point[2]

def compute_max_sampling_rate(centers, views):
    # centers: (N, 3) list of lists, views: list of dicts with 'focal_length' and 'extrinsics'
    N = len(centers)
    max_nu = [0.0] * N
    for i in range(N):
        for view in views:
            depth = project_z_depth(centers[i], view['extrinsics'])
            if depth > 0:
                nu = view['focal_length'] / depth
                if nu > max_nu[i]:
                    max_nu[i] = nu
    return max_nu

def apply_3d_smoothing_filter(scales, centers, views, iteration, kappa_3d=0.2):
    # scales: (N, 3) list of lists, centers: (N, 3) list of lists
    # Recompute maximal sampling rate every 100 iterations
    if iteration % 100 == 0:
        max_nu = compute_max_sampling_rate(centers, views)
    # Apply simplified in-place clipping to prevent division by zero and enforce minimum scale
    s_min = math.sqrt(kappa_3d)
    for i in range(len(scales)):
        threshold = s_min / max_nu[i] if max_nu[i] > 0 else 1e-6
        for j in range(3):
            if scales[i][j] < threshold:
                scales[i][j] = threshold
    return scales
```

**Edge Cases and Pitfalls:**
- **Visibility:** If a Gaussian is occluded in all views, $\hat{\nu}_k$ evaluates to zero, requiring a guard to prevent division by zero [G].
- **Depth Approximation:** For 4D Gaussians, $d_n(t)$ is approximated using the primitive center $p_k(t)$ to avoid the high computational cost of tracking exact deformation trajectories [S2, unofficial].
- **Opacity Adjustment:** The opacity formula in the standard version is complex and often unnecessary; the simplified in-place clipping is preferred for performance [S1, unofficial].

## Subtopics

### [Adaptive Anisotropic Spatial Low-Pass Filter](20042-adaptive-anisotropic-spatial-low-pass-filter.md)
This filter prevents artifacts such as holes caused by undersampling of high-frequency features in Gaussian radiance fields during deformation. It differs from fixed isotropic low-pass filters by adapting to varying spatial sampling intervals, thereby reducing blurring and preserving high-frequency signals.

### Max Sampling for 4D Gaussian
A method to compute the maximum sampling frequency $\hat{\nu}_k$ for a 4D Gaussian primitive to determine the appropriate filtering scale [S2, unofficial]. It determines $\hat{\nu}_k$ by evaluating $\mathbb{1}_n(p_k(t)) \cdot \frac{f_n(t)}{d_n(t)}$ across $N$ cameras, where $f_n(t)$ is typically fixed at a constant interval and $d_n(t)$ is approximated using the primitive center $p_k(t)$ to reduce computational cost [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Recomputing $\hat{\nu}_k$ for all Gaussians takes $O(N \cdot M)$ per iteration, where $N$ is the number of Gaussians and $M$ is the number of training views, performed every 100 iterations [S1, unofficial].
- **Memory Complexity:** Requires storing $\hat{\nu}_k$ or $s_{\min}$ for each Gaussian, $O(N)$ [S1, unofficial].
- **Performance:** The simplified in-place clipping is significantly cheaper than the full opacity/scale update and is independent of gradient computations [S1, unofficial]. A fused CUDA implementation by Hahlbohm et al. can accelerate the computation of $\hat{\nu}_k$ [S1, unofficial].
- **Strengths:** Effectively prevents aliasing artifacts when rendering at different sampling rates (e.g., zooming or changing focal length) [S1, unofficial].
- **Limitations:** Does not address aliasing caused by 2D projection gaps (handled by the 2D Mip filter) [S1, unofficial].

## Background
The 3D Smoothing Filter was introduced by Yu et al. in Mip-Splatting [S1, unofficial]. It was designed to extend the original 3D Gaussian Splatting method by preventing Gaussians from becoming smaller than the maximal sampling frequency induced by the training images, thus mitigating aliasing artifacts during rendering at varying sampling rates [S1, unofficial]. The method has been further adapted for 4D Gaussian Splatting to handle temporal variations in camera parameters and primitive positions [S2, unofficial].

## Sources
[S1] Faster-GS: Analyzing and Improving Gaussian Splatting Optimization, https://arxiv.org/abs/2602.09999v1, fetched 2026-10-26 (unofficial)
[S2] Alias-free 4D Gaussian Splatting, https://arxiv.org/abs/2511.18367v1, fetched 2026-10-26 (unofficial)
