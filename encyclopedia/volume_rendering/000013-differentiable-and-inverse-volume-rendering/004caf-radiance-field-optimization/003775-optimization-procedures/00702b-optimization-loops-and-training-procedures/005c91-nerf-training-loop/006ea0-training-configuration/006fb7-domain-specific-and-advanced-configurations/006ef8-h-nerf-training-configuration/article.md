# H-NeRF Training Configuration

Also called: H-NeRF Optimization Setup

## Overview
H-NeRF training configuration defines the hyperparameters, loss weights, and computational constraints for optimizing the H-NeRF model, which combines a neural radiance field with the imGHUM parametric human model [S1, unofficial]. It addresses the memory bottlenecks and geometric inaccuracies inherent in warping human meshes into 3D space by limiting query points to a bounding box and refining pose/shape parameters [S1, unofficial]. Unlike standard NeRF training, this configuration explicitly manages the overhead of imGHUM warping and integrates specific geometric and segmentation losses to maintain temporal consistency [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Monocular or multi-view images of humans, initial imGHUM pose/shape parameters (from HUND [S1, unofficial]), 3D bounding box $B$ of the scene.
*   **Outputs:** Optimized radiance field $F_\omega$, displacement field $\Delta H_\omega$, refined imGHUM pose and shape parameters.

**Data Structures and Constraints:**
*   **Query Point Limit:** Maximum 643 query points per batch due to imGHUM warping memory constraints [S1, unofficial].
*   **Ray Sampling:** 1024 rays per batch, consisting of 128 coarse samples and 128 fine samples per ray [S1, unofficial].
*   **Bounding Box Logic:** Points inside bounding box $B$ are queried via imGHUM. Points outside $B$ (static background/free space) use original position coordinates and a constant distance value of 1.0 as input features [S1, unofficial].

**Loss Function:**
The total loss $\mathcal{L}$ is a weighted sum of terms:
$$ \mathcal{L} = \lambda_{rec}\mathcal{L}_{rec} + \lambda_{mask}\mathcal{L}_{mask} + \lambda_{blend}\mathcal{L}_{blend} + \lambda_{geom}\mathcal{L}_{geom} + \lambda_{seg}\mathcal{L}_{seg} + \lambda_{reg}\mathcal{L}_{reg} + \lambda_{eik}\mathcal{L}_{eik} + \lambda_{fit}\mathcal{L}_{fit} + \lambda_{inc}\mathcal{L}_{inc} $$

**Parameters:**
*   $\lambda_{rec}=1.0, \lambda_{mask}=1.0, \lambda_{blend}=0.1, \lambda_{geom}=0.02, \lambda_{seg}=0.02, \lambda_{reg}=0.0005, \lambda_{eik}=10^{-6}, \lambda_{fit}=1.0, \lambda_{inc}=0.02$ [S1, unofficial].
*   $\sigma_h=50, \gamma=200$ [S1, unofficial].
*   $\eta=1.0$ for RenderPeople and GHS3D; $\eta=0.25$ for PeopleSnapshot and Human3.6M [S1, unofficial].

**Training Steps:**
1.  **Initialization:** Fit imGHUM parameters to input images using HUND [S1, unofficial]. Initialize $F_\omega$ and $\Delta H_\omega$.
2.  **Ray Sampling:** For each batch of 1024 rays, sample 128 coarse and 128 fine points along each ray [S1, unofficial].
3.  **Point Classification:** Check if each query point lies within the 3D bounding box $B$.
    *   If inside $B$: Query imGHUM to warp the point and compute features [S1, unofficial].
    *   If outside $B$: Use original position and constant distance 1.0 as input [S1, unofficial].
4.  **Network Forward Pass:** Pass features through $F_\omega$ to predict color and density.
5.  **Volume Rendering:** Compute rendered color and alpha using standard volume rendering integration [S1, unofficial].
6.  **Loss Computation:** Calculate $\mathcal{L}_{rec}, \mathcal{L}_{mask}, \mathcal{L}_{blend}, \mathcal{L}_{geom}, \mathcal{L}_{seg}, \mathcal{L}_{reg}, \mathcal{L}_{eik}, \mathcal{L}_{fit}, \mathcal{L}_{inc}$ [S1, unofficial].
7.  **Optimization:** Update model parameters using gradient descent for 10,000 iterations [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# H-NeRF Training Step
def train_step(batch_images, bounding_box_B, imghum_model, nerf_model, params):
    # 1. Sample rays
    rays = sample_rays(batch_images, num_rays=1024, coarse_samples=128, fine_samples=128)
    
    # 2. Initialize query points
    query_points = []
    query_features = []
    
    for ray in rays:
        for sample in ray.samples:
            point = sample.position
            if is_inside(point, bounding_box_B):
                # Query imGHUM for warped features
                features = imghum_model.warp_and_extract(point)
            else:
                # Use original position and constant distance for exterior
                features = [point.x, point.y, point.z, 1.0]
            query_points.append(point)
            query_features.append(features)
            
    # 3. Forward pass through NeRF
    colors, densities = nerf_model.forward(query_features)
    
    # 4. Volume rendering
    rendered_colors, rendered_alphas = volume_render(rays, colors, densities)
    
    # 5. Compute losses
    loss_rec = compute_reconstruction_loss(rendered_colors, batch_images)
    loss_mask = compute_mask_loss(rendered_alphas, batch_masks)
    loss_blend = compute_blend_loss(rendered_colors, batch_images)
    loss_geom = compute_geometry_loss(densities, params.sigma_h, params.gamma)
    loss_seg = compute_segmentation_loss(rendered_colors, batch_segmentation)
    loss_reg = compute_regularization_loss(nerf_model)
    loss_eik = compute_eikonal_loss(densities)
    loss_fit = compute_fitting_loss(imghum_model, batch_images)
    loss_inc = compute_incremental_loss(imghum_model)
    
    total_loss = (params.lambda_rec * loss_rec +
                  params.lambda_mask * loss_mask +
                  params.lambda_blend * loss_blend +
                  params.lambda_geom * loss_geom +
                  params.lambda_seg * loss_seg +
                  params.lambda_reg * loss_reg +
                  params.lambda_eik * loss_eik +
                  params.lambda_fit * loss_fit +
                  params.lambda_inc * loss_inc)
                  
    # 6. Backpropagate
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
