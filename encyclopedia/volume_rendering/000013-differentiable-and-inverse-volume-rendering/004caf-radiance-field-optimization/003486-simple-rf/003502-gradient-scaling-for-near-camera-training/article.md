# Gradient Scaling for Near-Camera Training

Also called: $s_{\nabla p}$, Clamped Gradient Scaling, Clamped Quadratic Scaling, Proposed Scaling, Radiance Field Gradient Scaling

## Overview
Gradient scaling is a technique for differentiable volume rendering optimization that prevents background collapse and near-camera floaters by counter-balancing the sampling density imbalance close to cameras [S1]. It sets itself apart from alternatives like near-plane clipping or occlusion losses by addressing the root cause (gradient magnitude imbalance) directly during backpropagation, rather than imposing priors on density distribution or restricting ray origins [S1].

## How it works
**Inputs and Outputs:**
The method takes per-point gradients for color, density, and ray distance from the loss function, along with per-point distances from the camera origin [S1]. It outputs scaled gradients for color, density, and ray distance passed to the optimizer [S1].

**Data Structures:**
The method operates on per-point tensors for color, density, and ray distance [S1].

**Parameters:**
*   $\sigma$: The typical distance between the camera and captured content (scene scale), assumed to be 1 unit in standard experiments [S1].
*   $\delta_{ip}$: The Euclidean distance between the sample point $p$ and the camera ray origin $c_i$ [S1].

**Algorithm:**
The scaling factor $s_{\nabla p}$ is computed for each sample based on its distance from the camera [S1]. The gradients are then multiplied by this factor [S1].
1. Compute the squared distance: $d^2 = \delta_{ip}^2$ [S1].
2. Compute the scaling factor:
   $$ s_{\nabla p} = \min\left(1, \frac{\delta_{ip}^2}{\sigma^2}\right) $$
   If $\sigma=1$, this simplifies to $s_{\nabla p} = \min(1, \delta_{ip}^2)$ [S1].
3. Scale the gradients:
   $$ \nabla c' = \nabla c \times s_{\nabla p} $$
   $$ \nabla \sigma' = \nabla \sigma \times s_{\nabla p} $$
   $$ \nabla d' = \nabla d \times s_{\nabla p} $$

**Pseudocode:**
The following PyTorch implementation defines a custom autograd function [S1]. It must be inserted after the data structure (MLP, hash-grid, voxels) has been sampled and just before point integration along the ray [S1].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

class GradientScaler(torch.autograd.Function):
    @staticmethod
    def forward(ctx, colors, sigmas, ray_dist):
        ctx.save_for_backward(ray_dist)
        return colors, sigmas, ray_dist

    @staticmethod
    def backward(ctx, grad_output_colors, grad_output_sigmas, grad_output_ray_dist):
        (ray_dist,) = ctx.saved_tensors
        # Assumes σ = 1; for other scales, scale ray_dist by 1/σ before squaring.
        scaling = torch.square(ray_dist).clamp(0, 1)
        return grad_output_colors * scaling.unsqueeze(-1), grad_output_sigmas * scaling, grad_output_ray_dist
```

**Edge Cases and Pitfalls:**
*   **Uncapped Quadratic Scaling:** Using pure quadratic scaling ($s_{\nabla p} = \delta_{ip}^2$) without the $\min(1, \dots)$ clamp leads to very strong gradients far from the camera, preventing correct surface learning and causing a bias toward far density [S1].
*   **Near Plane Zero:** Setting the near plane to zero allocates slightly fewer samples to the center of the scene, which can have a slightly negative impact on reconstruction when there is no near-camera geometry [S1].
*   **Scene Scale:** If the scene scale is significantly different from 1 unit, the default formula fails and $\sigma$ must be adjusted based on camera calibration [S1].

## Subtopics

### Clamped Quadratic Scaling
The specific variant using $\min(1, \delta_{ip}^2)$ [S1]. It sets itself apart from pure quadratic scaling by preventing far-density bias [S1]. It is chosen when standard scene scale assumptions hold [S1]. See [Simple-RF](7279-simple-rf.md).

### Scene Scale Adaptation
The variant using $\sigma$ to adjust for non-unit scenes [S1]. It sets itself apart by accommodating different camera-to-content distances [S1]. It is chosen when camera calibration data is available to estimate the scene scale [S1]. See [Simple-RF](7279-simple-rf.md).

## Operating characteristics
**Time and Memory Complexity:**
The operation induces an overhead of 100µs in the backward pass for 300k points, which is negligible compared to ~50ms iteration times [S1].

**Measured Performance:**
*   **DVGOv2, TensoRF, Instant NGP:** The method drastically reduces near-camera floaters and prevents density buildup near cameras, leading to more coherent depth and better geometry reconstruction compared to "No Scaling" [S1].
*   **MipNeRF360 'Stump':** With $L_{dist}$, near plane $np=0$, and scaling $s_{\nabla p}$, the PSNR is 26.62 [S1].
*   **Comparison to Alternatives:**
    *   vs. **No Scaling:** The method reduces floaters and prevents background collapse [S1].
    *   vs. **Quadratic Scaling (uncapped):** The method correctly reconstructs geometry early and prevents near-camera density buildup, whereas uncapped scaling leads to bad reconstruction of far density [S1].
    *   vs. **$L_{dist}$ Loss:** $L_{dist}$ forces density to concentrate around a single point, which can harm semi-transparent surfaces, while gradient scaling does not impose such priors [S1].
    *   vs. **FreeNeRF Occlusion Loss:** FreeNeRF penalizes density near the camera, imposing a prior, while gradient scaling addresses the root cause (gradient imbalance) without imposing density priors [S1].

**Strengths and Limitations:**
*   **Strengths:** The method is compatible with most NeRF implementations (MLP, voxel hash-grid, tensor decomposition, plain voxels), removes the need for near planes, requires a lightweight implementation, and improves visual quality and quantitative metrics (PSNR, SSIM) [S1].
*   **Limitations:** Quantitative metrics like PSNR may not fully reflect visual quality improvements if floaters are only visible in sparse test views [S1]. Setting near plane to zero can slightly reduce sample density in the scene center [S1].

## Background
**Origin:**
The method was proposed by J. Philip and V. Deschaintre in the paper "Floaters No More: Radiance Field Gradient Scaling for Improved Near-Camera Training" [S1].

**History and Development:**
NeRF-based methods typically require careful choice of near planes to avoid background collapse, where density builds up close to the cameras, creating floating artifacts [S1]. The authors identified that this is caused by a higher density of samples in regions near cameras due to the $1/\delta_{ip}^2$ visibility decay, leading to disproportionate gradients [S1]. The method was demonstrated on DVGOv2, TensoRF, Instant NGP, and MipNeRF 360 [S1].

**Usage:**
It is used in various neural radiance field optimization pipelines to improve training stability and visual quality, particularly in unbounded scenes or when near-plane constraints are undesirable [S1].

## Sources
[S1] Floaters No More: Radiance Field Gradient Scaling for Improved Near-Camera Training, https://doi.org/10.2312/sr.20231122, fetched 2026-10-29
