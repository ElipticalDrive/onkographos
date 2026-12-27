# BAD-NeRF

Also called: Bundle Adjusted Deblur Neural Radiance Fields

## Overview
BAD-NeRF is a method for reconstructing 3D scenes and synthesizing sharp novel views from a collection of motion-blurred images [S1, S2, S3]. It solves the problem that standard Neural Radiance Fields (NeRF) assume infinitesimal exposure times and require accurate, sharp camera poses, both of which are violated by severe motion blur [S2]. Unlike methods that fix camera poses or estimate single timestamps, BAD-NeRF jointly optimizes the NeRF parameters and the continuous camera motion trajectory (start and end poses) for each image, explicitly modeling the physical image formation process of motion blur by averaging virtual sharp images rendered along the trajectory [S1, S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $M$ motion-blurred images $\{B_m\}_{m=1}^M$, their initial camera poses (typically initialized via COLMAP [S2]), and camera intrinsic parameters $K$ [S2].
*   **Outputs:** A trained NeRF model $F_\theta$ representing the 3D scene, and the optimized camera motion trajectories for each input image [S2].

**Data Structures:**
*   **NeRF ($F_\theta$):** A Multi-Layer Perceptron (MLP) parameterized by $\theta$, taking a 3D point $X_w$ and viewing direction as input, outputting volume density $\sigma$ and view-dependent color $c$ [S2].
*   **Camera Pose Trajectory:** For each image $m$, the trajectory is parameterized by two poses in SE(3): $T_{start}^{(m)}$ and $T_{end}^{(m)}$ [S2]. These are represented as 6D vectors corresponding to their Lie algebras [S2].
*   **Ray Sampling:** Points are sampled along rays defined by the camera poses [S2].

**Numbered Steps:**

1.  **Ray Definition:** For a pixel location $x$ in image $m$, compute the ray direction $d_c$ in the camera coordinate frame using the inverse intrinsic matrix $K^{-1}$ [S2]:
    $$
    d_c = K^{-1} \begin{bmatrix} x \\ 1 \end{bmatrix}
    $$
    The ray origin and direction in the world frame are determined by the current camera pose $T_t$ (see Step 2) [S2].

2.  **Trajectory Interpolation:** BAD-NeRF assumes linear motion in the Lie algebra of SE(3) during the exposure time $\tau$ [S2]. For a given image $m$, the virtual camera pose $T_t$ at time $t \in [0, \tau]$ is interpolated between $T_{start}^{(m)}$ and $T_{end}^{(m)}$ [S2]:
    $$
    T_t = T_{start}^{(m)} \cdot \exp\left( \frac{t}{\tau} \cdot \log\left( (T_{start}^{(m)})^{-1} \cdot T_{end}^{(m)} \right) \right)
    $$
    where $\exp$ and $\log$ are the exponential and logarithmic maps on SE(3) [S2].

3.  **Virtual Sharp Image Rendering:** Render $n$ virtual sharp images $\{I_i(x)\}_{i=0}^{n-1}$ along the trajectory [S2]. The time $t_i$ for the $i$-th sample is $t_i = \frac{i}{n-1} \tau$ for $i=0 \dots n-1$ [S2]. For each virtual pose $T_i$, render $I_i(x)$ using standard volume rendering [S2]:
    $$
    I_i(x) = \sum_{k=1}^{n_s} T_i^k (1 - \exp(-\sigma_k \delta_k)) c_k
    $$
    where $n_s$ is the number of 3D points sampled along the ray (typically 128 [S2]), $\sigma_k$ and $c_k$ are the density and color predicted by $F_\theta$ at the $k$-th point, $\delta_k$ is the distance between adjacent points, and $T_i^k = \exp(-\sum_{j=1}^{k-1} \sigma_j \delta_j)$ is the transmittance [S2].

4.  **Blur Synthesis:** Synthesize the blurred image $B(x)$ by averaging the $n$ virtual sharp images [S2]:
    $$
    B(x) \approx \frac{1}{n} \sum_{i=0}^{n-1} I_i(x)
    $$
    where $n$ is the number of interpolated virtual poses (typically 7 [S2]).

5.  **Loss Computation:** Compute the photometric loss $L$ between the synthesized blurred image $B(x)$ and the observed blurred image $B_{obs}(x)$ [S2].

6.  **Gradient Backpropagation:** Compute gradients with respect to NeRF parameters $\theta$, start pose $T_{start}$, and end pose $T_{end}$ [S2]:
    $$
    \frac{\partial L}{\partial \theta} = \sum_{k=0}^{K-1} \frac{\partial L}{\partial B_k(x)} \cdot \frac{1}{n} \sum_{i=0}^{n-1} \frac{\partial B_k(x)}{\partial I_i(x)} \cdot \frac{\partial I_i(x)}{\partial \theta}
    $$
    $$
    \frac{\partial L}{\partial T_{start}} = \sum_{k=0}^{K-1} \frac{\partial L}{\partial B_k(x)} \cdot \frac{1}{n} \sum_{i=0}^{n-1} \frac{\partial B_k(x)}{\partial I_i(x)} \cdot \frac{\partial I_i(x)}{\partial T_{start}}
    $$
    $$
    \frac{\partial L}{\partial T_{end}} = \sum_{k=0}^{K-1} \frac{\partial L}{\partial B_k(x)} \cdot \frac{1}{n} \sum_{i=0}^{n-1} \frac{\partial B_k(x)}{\partial I_i(x)} \cdot \frac{\partial I_i(x)}{\partial T_{end}}
    $$
    where $K$ is the number of pixels (or batch size) [S2]. The derivatives $\frac{\partial I_i(x)}{\partial T_{start}}$ and $\frac{\partial I_i(x)}{\partial T_{end}}$ are derived via the chain rule through the interpolation formula [S2].

7.  **Optimization:** Update $\theta$, $T_{start}$, and $T_{end}$ using the Adam optimizer [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn

def generate_rays(K_inv, H, W, T_c2w):
    """Generate ray origins and directions for a grid of pixels given a camera pose."""
    u, v = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='ij')
    ones = torch.ones_like(u)
    cam_coords = torch.stack([u, v, ones], dim=-1).float() @ K_inv.T
    cam_dirs = cam_coords / torch.norm(cam_coords, dim=-1, keepdim=True)
    origins = T_c2w[:3, 3].expand(H, W, 3)
    dirs = (T_c2w[:3, :3] @ cam_dirs.permute(2, 0, 1)).permute(1, 2, 0)
    return origins, dirs

def volume_render(origins, dirs, nerf_mlp, n_points=128):
    """Standard NeRF volume rendering loop."""
    t_vals = torch.linspace(0.0, 1.0, n_points).to(origins.device)
    points = origins[..., None, :] + dirs[..., None, :] * t_vals[None, None, None, :]
    # Query NeRF for density and color [G]
    # Standard volume rendering accumulation [G]
    # Returns rendered image [H, W, 3]
    pass

def bad_nerf_step(blurry_images, nerf_mlp, K_inv, T_starts, T_ends, exposure_times, n_samples=7, n_points=128):
    """One training step for BAD-NeRF."""
    B, H, W, _ = blurry_images.shape
    total_loss = 0.0
    for b in range(B):
        T_start = T_starts[b]
        T_end = T_ends[b]
        tau = exposure_times[b]
        virtual_images = []
        for i in range(n_samples):
            t = (i / (n_samples - 1)) * tau if n_samples > 1 else 0.0
            # Linear interpolation in SE(3) Lie algebra [G]
            delta = torch.inverse(T_start) @ T_end
            log_delta = se3_log(delta) # Standard Lie algebra logarithm [G]
            T_t = T_start @ se3_exp((t / tau) * log_delta) # Standard Lie algebra exponential [G]
            origins, dirs = generate_rays(K_inv, H, W, T_t)
            sharp_img = volume_render(origins, dirs, nerf_mlp, n_points)
            virtual_images.append(sharp_img)
        synthesized_blur = torch.mean(torch.stack(virtual_images), dim=0)
        loss = torch.mean((synthesized_blur - blurry_images[b])**2)
        total_loss += loss
    total_loss = total_loss / B
    total_loss.backward()
    return total_loss
```

**Parameters:**
*   $n$: Number of interpolated virtual poses/samples. Typical value: 7 [S2].
*   $\tau$: Exposure time of the captured image [S2].
*   $n_s$: Number of points sampled per ray. Typical value: 128 [S2].
*   Learning rate for NeRF optimizer: Exponentially decays from $5 \times 10^{-4}$ to $5 \times 10^{-5}$ [S2].
*   Learning rate for pose optimizer: Exponentially decays from $1 \times 10^{-3}$ to $1 \times 10^{-5}$ [S2].
*   Training iterations: 200K [S2].
*   Optimizer: Adam [S2].

**Edge Cases and Pitfalls:**
*   NeRF assumes infinitesimal exposure time, which is violated by motion blur [S2].
*   Accurate camera poses are difficult to obtain from blurred images because they encode motion trajectory information [S2].
*   Directly optimizing $N$ individual camera poses loses ordering information and performs worse than trajectory-based methods (linear or spline) [S2].
*   Linear interpolation is chosen for simplicity and slightly better performance on Deblur-NeRF datasets compared to cubic B-Spline, though both perform comparably for short exposure times [S2].

## Subtopics

### [Vanilla RS-NeRF](16883-vanilla-rs-nerf.md)
Vanilla RS-NeRF is a method that reconstructs a Neural Radiance Field (NeRF) from rolling shutter (RS) images by explicitly modeling the camera's motion trajectory during exposure and jointly optimizing NeRF parameters and camera extrinsics for each image row. It differs from standard NeRF training by replacing a single static camera pose per image with a row-wise continuous pose trajectory, allowing it to handle severe motion blur and geometric distortions inherent to RS sensors.

## Operating characteristics
*   **Time Complexity:** Scales linearly with the number of interpolated poses $n$ and points per ray [S2].
*   **Memory Complexity:** Increases proportionally to store intermediate virtual poses and rendered images for backpropagation [S2].
*   **Measured Performance:** Evaluated on synthetic datasets from Deblur-NeRF (Cozy2room, Factory, Pool, Tanabata, Trolley) and MBA-VO (ArchViz-low, ArchViz-high) [S2]. BAD-NeRF surpasses earlier studies in artificial and actual datasets, particularly in intense motion blur cases [S3]. It achieves superior performance compared to prior state-of-the-art works like SRN-Deblur and Deblur-NeRF [S2].
*   **Scaling:** Training takes 200K iterations on an NVIDIA RTX 3090 GPU [S2].
*   **Strengths:** Explicitly models the physical image formation process of motion blur, leading to sharper results and improved pose accuracy under severe motion blur compared to compact approximations like DeblurNeRF [S1]. Robust to inaccurate initialized camera poses [S2].
*   **Limitations:** Higher computational complexity than methods that do not model blur explicitly [S1]. Relies on the assumption of linear motion in SE(3) during exposure, which may not hold for very complex motions or long exposure times, though linear interpolation performs comparably to cubic B-Spline for short exposures [S2].

## Background
Published in November 2022 [S1], and cited as introduced in 2023 in later reviews [S3]. It addresses the limitations of standard NeRF training pipelines when applied to motion-blurred images, which violate the assumption of sharp images and accurate poses [S2]. It builds on the concept of bundle adjustment by jointly optimizing scene representation and camera motion trajectories [S2]. It is used on synthetic datasets from Deblur-NeRF and MBA-VO [S2].

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] BAD-NeRF: Bundle Adjusted Deblur Neural Radiance Fields, https://arxiv.org/abs/2211.12853v2, fetched 2026-10-26
[S3] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
