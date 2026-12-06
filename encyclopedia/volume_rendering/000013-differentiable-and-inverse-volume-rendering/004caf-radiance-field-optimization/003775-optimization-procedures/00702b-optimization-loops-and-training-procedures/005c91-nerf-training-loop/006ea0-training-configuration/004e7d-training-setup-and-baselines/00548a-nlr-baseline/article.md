# NLR Baseline


## Overview
NLR Baseline is a differentiable volume rendering method that optimizes neural lumigraph representations for novel view synthesis [S1, unofficial]. It serves as the foundational architecture for MetaNLR, which wraps the NLR implementation with an outer meta-learning loop to learn network initializations [S1, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of training images with known camera poses (intrinsics and extrinsics) [S1, unofficial].
- **Outputs:** Trained shape and color networks capable of rendering novel views [S1, unofficial].

**Data Structures:**
The method relies on two primary neural networks [G]:
1. **Shape Network:** Predicts the signed distance function (SDF) or occupancy for 3D points [G].
2. **Color Network:** Predicts view-dependent color (radiance) given 3D coordinates, surface normals, and viewing direction [G].

**Numbered Steps:**
1. **Initialization:** Initialize the shape and color networks [G]. For MetaNLR, an outer loop learns the initialization of these networks using Reptile [S1, unofficial].
2. **Ray Casting & Sampling:** For each training image, cast rays through pixels and sample points along each ray [G].
3. **Network Evaluation:** Evaluate the shape network at sampled points to obtain SDF values, compute surface normals via the SDF gradient, and evaluate the color network using coordinates, normals, and viewing directions [G].
4. **Volume Rendering:** Composite colors and opacities along the ray using the standard volume rendering integral [G]:
   $$ C(r) = \sum_{i=1}^{N} T_i \alpha_i c_i $$
   where $T_i = \exp(-\sum_{j=1}^{i-1} \sigma_j \delta_j)$ is transmittance, $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ is opacity, $\sigma_i$ is density derived from the SDF, $\delta_i$ is sample spacing, and $c_i$ is color [G].
5. **Loss & Optimization:** Compute the loss between rendered and ground truth images, then update parameters via gradient descent [G]. In MetaNLR, inner-loop steps adapt the networks to a specific scene, followed by an outer-loop meta-update that averages the parameter differences to refine the initial weights [S1, unofficial].

**Parameters:**
- **Meta-learning rate:** $5 \times 10^{-2}$ [S1, unofficial].
- **Resolution:** Training and testing views at 800×600 resolution [S1, unofficial].
- **Inner loop steps:** Matches the primary method's configuration [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision & Performance:** NLR iterations are computationally expensive, taking 2.21 seconds per iteration compared to 0.40 seconds for NeRF and 0.2 seconds for IDR [S1, unofficial].
- **Boundaries:** The method requires accurate camera poses; inaccurate poses degrade reconstruction quality [G].
- **Degenerate Input:** Requires a complete set of input images with known poses to converge [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import copy

def cast_rays(image, pose):
    # Projects pixels to 3D rays using camera intrinsics/extrinsics [G]
    return torch.zeros(1, 1, 3), torch.zeros(1, 1, 3)

def sample_along_rays(rays, num_samples=128):
    # Samples points uniformly along ray segments [G]
    return torch.zeros(num_samples, 3)

def compute_normals(sdf, points):
    # Computes gradient of SDF w.r.t. points
    with torch.enable_grad():
        points.requires_grad_(True)
        grad = torch.autograd.grad(sdf.sum(), points, create_graph=True)[0]
    return grad

def density_from_sdf(sdf, temperature=0.1):
    # Converts SDF to density using a sigmoid function [G]
    return torch.sigmoid(-sdf / temperature)

def volume_render(rays, densities, colors):
    # Standard volume rendering composite matching the formula
    deltas = torch.diff(torch.cat([rays.origins, rays.origins + rays.dirs * 10.0], dim=1), dim=1)
    alphas = 1.0 - torch.exp(-densities * deltas)
    transmittance = torch.cumprod(1.0 - alphas + 1e-10, dim=0)
    return torch.sum(transmittance * alphas * colors, dim=0)

def l1_loss(rendered, target):
    return torch.mean(torch.abs(rendered - target))

def nlr_baseline_training(input_images, camera_poses, shape_net, color_net, meta_lr=0.05, inner_steps=10, num_meta_iters=100):
    optimizer = torch.optim.Adam(list(shape_net.parameters()) + list(color_net.parameters()), lr=meta_lr)
    for meta_iter in range(num_meta_iters):
        if meta_iter == 0:
            # Standard NLR training step
            for img, pose in zip(input_images, camera_poses):
                rays = cast_rays(img, pose)
                points = sample_along_rays(rays)
                sdf = shape_net(points)
                normals = compute_normals(sdf, points)
                colors = color_net(points, normals, rays.dirs)
                densities = density_from_sdf(sdf)
                rendered = volume_render(rays, densities, colors)
                loss = l1_loss(rendered, img)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        else:
            # MetaNLR Reptile-style meta-update
            meta_grads_shape = []
            meta_grads_color = []
            for scene_idx in range(len(input_images)):
                temp_shape = copy.deepcopy(shape_net)
                temp_color = copy.deepcopy(color_net)
                inner_opt = torch.optim.Adam(list(temp_shape.parameters()) + list(temp_color.parameters()), lr=meta_lr)
                for step in range(inner_steps):
                    rays = cast_rays(input_images[scene_idx], camera_poses[scene_idx])
                    points = sample_along_rays(rays)
                    sdf = temp_shape(points)
                    normals = compute_normals(sdf, points)
                    colors = temp_color(points, normals, rays.dirs)
                    densities = density_from_sdf(sdf)
                    rendered = volume_render(rays, densities, colors)
                    loss = l1_loss(rendered, input_images[scene_idx])
                    inner_opt.zero_grad()
                    loss.backward()
                    inner_opt.step()
                grad_shape = [p - q for p, q in zip(temp_shape.parameters(), shape_net.parameters())]
                grad_color = [p - q for p, q in zip(temp_color.parameters(), color_net.parameters())]
                meta_grads_shape.append(grad_shape)
                meta_grads_color.append(grad_color)
            avg_grad_shape = [sum(g) / len(meta_grads_shape) for g in zip(*meta_grads_shape)]
            avg_grad_color = [sum(g) / len(meta_grads_color) for g in zip(*meta_grads_color)]
            for p, g in zip(shape_net.parameters(), avg_grad_shape):
                p.data -= meta_lr * g
            for p, g in zip(color_net.parameters(), avg_grad_color):
                p.data -= meta_lr * g
```

## Subtopics

### MetaNLR Baseline
MetaNLR is a variant of NLR that uses meta-learning (specifically Reptile) to learn an initialization for the shape and color networks that can be rapidly adapted to new scenes [S1, unofficial]. It is distinguished by its ability to specialize to test scenes using only a few inner loop steps [S1, unofficial]. It is chosen when rapid adaptation to new scenes is required [S1, unofficial].

## Operating characteristics
- **Time Complexity:** 2.21 seconds per iteration [S1, unofficial]. Rendering time is 0.025 seconds per frame [S1, unofficial].
- **Memory Complexity:** Not given in the sources. [G]
- **Measured Performance:** Not given in the sources for NLR specifically. [G]
- **Scaling:** Iteration times are longer than NeRF (0.40 sec) and IDR (0.2 sec) because MetaNLR optimizes multiple entire images instead of randomly selected rays, resulting in larger ray-batch sizes [S1, unofficial].
- **Strengths:** Structured light field representation; enables rapid scene adaptation via meta-learning initialization [S1, unofficial].
- **Limitations:** High computational cost per iteration [S1, unofficial].
- **When to use:** When high-quality novel view synthesis is required and computational resources are available, or when rapid adaptation to new scenes is needed via MetaNLR [S1, unofficial].
- **When not:** When real-time performance is critical or computational resources are limited [G].

## Background
NLR is referenced as a baseline method in meta-learning frameworks for neural lumigraph representations [S1, unofficial]. The MetaNLR variant wraps the NLR implementation with an outer loop that learns the initialization of shape and color networks using the Reptile algorithm [S1, unofficial]. The method builds on the core differentiable volume rendering pipeline [G].

## Sources
[S1] Fast Training of Neural Lumigraph Representations using Meta Learning, https://doi.org/10.48550/arxiv.2106.14942, fetched 2026-10-26 (unofficial)
