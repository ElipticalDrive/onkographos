# H-NeRF Training Configuration

Also called: H-NeRF Optimization Setup

## Overview
H-NeRF training configuration defines the hyperparameters, loss weights, and computational constraints for optimizing the H-NeRF model, which combines a neural radiance field with the imGHUM parametric human model [S1, unofficial]. It addresses memory bottlenecks from imGHUM warping by limiting query points to a 3D bounding box and refining pose/shape parameters [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Monocular or multi-view images of humans, initial imGHUM pose/shape parameters (from HUND), and a 3D bounding box $B$ [S1, unofficial].
*   **Outputs:** Optimized radiance field $F_\omega$, displacement field $\Delta H_\omega$, and refined imGHUM pose and shape parameters [S1, unofficial].

**Data Structures and Constraints:**
*   **Query Point Limit:** Maximum 643 query points per batch due to imGHUM warping memory constraints, corresponding to 1024 rays with 128 coarse and 128 fine samples each [S1, unofficial].
*   **Bounding Box Logic:** Points inside bounding box $B$ are queried via imGHUM; exterior points (static background or free space) use original position coordinates and a constant distance value of 1.0 as input features [S1, unofficial].

**Loss Function:**
The total loss $\mathcal{L}$ is a weighted sum of terms:
$$ \mathcal{L} = \lambda_{rec}\mathcal{L}_{rec} + \lambda_{mask}\mathcal{L}_{mask} + \lambda_{blend}\mathcal{L}_{blend} + \lambda_{geom}\mathcal{L}_{geom} + \lambda_{seg}\mathcal{L}_{seg} + \lambda_{reg}\mathcal{L}_{reg} + \lambda_{eik}\mathcal{L}_{eik} + \lambda_{fit}\mathcal{L}_{fit} + \lambda_{inc}\mathcal{L}_{inc} $$

**Parameters:**
*   $\lambda_{rec}=1.0, \lambda_{mask}=1.0, \lambda_{blend}=0.1, \lambda_{geom}=0.02, \lambda_{seg}=0.02, \lambda_{reg}=0.0005, \lambda_{eik}=10^{-6}, \lambda_{fit}=1.0, \lambda_{inc}=0.02$ [S1, unofficial].
*   $\sigma_h=50, \gamma=200$ [S1, unofficial].
*   $\eta=1.0$ for RenderPeople and GHS3D; $\eta=0.25$ for PeopleSnapshot and Human3.6M [S1, unofficial].

**Training Steps:**
1.  **Initialization:** Fit imGHUM parameters to input images using HUND and initialize $F_\omega$ and $\Delta H_\omega$ [S1, unofficial].
2.  **Ray Sampling:** For each batch, sample 1024 rays, each containing 128 coarse and 128 fine points [S1, unofficial].
3.  **Point Classification:** Check if each query point lies within the 3D bounding box $B$ [S1, unofficial].
    *   If inside $B$: Query imGHUM to warp the point and compute features [S1, unofficial].
    *   If outside $B$: Use original position and constant distance 1.0 as input [S1, unofficial].
4.  **Network Forward Pass:** Pass features through $F_\omega$ to predict color and density [S1, unofficial].
5.  **Volume Rendering:** Compute rendered color and alpha using standard volume rendering integration [G].
6.  **Loss Computation:** Calculate $\mathcal{L}_{rec}, \mathcal{L}_{mask}, \mathcal{L}_{blend}, \mathcal{L}_{geom}, \mathcal{L}_{seg}, \mathcal{L}_{reg}, \mathcal{L}_{eik}, \mathcal{L}_{fit}, \mathcal{L}_{inc}$ and combine them with the specified weights [S1, unofficial].
7.  **Optimization:** Update model parameters using gradient descent for 10,000 iterations [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_step(batch_images, bounding_box_B, imghum_model, nerf_model, optimizer, params):
    # 1. Ray sampling: 1024 rays, 128 coarse + 128 fine samples per ray
    rays = sample_rays(batch_images, num_rays=1024, coarse_samples=128, fine_samples=128)
    
    query_points = []
    query_features = []
    
    # 2. Point classification & feature extraction
    for ray in rays:
        for sample in ray.samples:
            point = sample.position
            if is_inside(point, bounding_box_B):
                features = imghum_model.warp_and_extract(point)
            else:
                features = [point.x, point.y, point.z, 1.0]
            query_points.append(point)
            query_features.append(features)
            
    # 3. Network forward pass
    colors, densities = nerf_model.forward(query_features)
    
    # 4. Volume rendering (standard integration) [G]
    rendered_colors = []
    rendered_alphas = []
    for ray in rays:
        c, a = [], []
        T = 1.0
        for i in range(len(ray.samples)):
            sigma = densities[i]
            alpha = 1.0 - torch.exp(-sigma * ray.step_size)
            T *= (1.0 - alpha)
            c.append(alpha * colors[i])
            a.append(T + alpha)
        rendered_colors.append(torch.sum(torch.stack(c), dim=0))
        rendered_alphas.append(T)
        
    # 5. Loss computation
    loss_rec = torch.mean((rendered_colors - batch_images) ** 2)
    loss_mask = torch.mean((rendered_alphas - batch_masks) ** 2)
    loss_blend = compute_blend_loss(rendered_colors, batch_images) # [G]
    loss_geom = compute_geometry_loss(densities, params.sigma_h, params.gamma) # [G]
    loss_seg = compute_segmentation_loss(rendered_colors, batch_segmentation) # [G]
    loss_reg = torch.mean(nerf_model.weights ** 2) # [G]
    loss_eik = torch.mean(torch.norm(torch.autograd.grad(densities, query_points, create_graph=True)[0], dim=1) ** 2) # [G]
    loss_fit = compute_fitting_loss(imghum_model, batch_images) # [G]
    loss_inc = compute_incremental_loss(imghum_model) # [G]
    
    total_loss = (params.lambda_rec * loss_rec +
                  params.lambda_mask * loss_mask +
                  params.lambda_blend * loss_blend +
                  params.lambda_geom * loss_geom +
                  params.lambda_seg * loss_seg +
                  params.lambda_reg * loss_reg +
                  params.lambda_eik * loss_eik +
                  params.lambda_fit * loss_fit +
                  params.lambda_inc * loss_inc)
    
    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
```

## Subtopics

### [Fine-tuning imGHUM Pose and Shape](21754-fine-tuning-imghum-pose-and-shape.md)
Refines pose and shape parameters during training to improve geometric fit, addressing errors in initial imGHUM fitting.

## Operating characteristics
*   **Time Complexity:** Training takes 6-8 hours per dynamic sequence on 8 Nvidia V100 GPUs [S1, unofficial].
*   **Memory Complexity:** Limited by imGHUM warping; max 643 query points per batch [S1, unofficial].
*   **Inference Speed:** 9.1 seconds per 512×512 image on a single Nvidia V100 GPU [S1, unofficial]. This is slower than original NeRF (6.5 seconds) due to imGHUM warping overhead [S1, unofficial].
*   **Strengths:** Reduces imGHUM query points by 90% via bounding box culling, alleviating memory constraints [S1, unofficial].
*   **Limitations:** Inference is slower than standard NeRF; performance drops if $\mathcal{L}_{seg}$ is omitted [S1, unofficial].

## Background
H-NeRF was introduced to address the challenges of rendering humans in motion by combining neural radiance fields with the imGHUM parametric model [S1, unofficial]. The training configuration was developed to handle the specific memory and geometric constraints of warping human meshes, as detailed in the H-NeRF paper [S1, unofficial].

## Sources
[S1] H-NeRF: Neural Radiance Fields for Rendering and Temporal Reconstruction of Humans in Motion, https://doi.org/10.48550/arxiv.2110.13746, fetched 2026-10-26 (unofficial)
