# Inpainting and Object Removal


## Overview
This family encompasses methods for removing unwanted objects or filling occluded regions in a pre-trained Neural Radiance Field (NeRF) by optimizing its parameters to align with external 2D priors or geometric constraints [G]. Unlike standard NeRF training which reconstructs the entire scene, these methods focus on modifying specific regions defined by user masks while preserving the integrity of the unmasked background [G]. They distinguish themselves from siblings like [Progressive Inpainting-and-Erasing](8658-progressive-inpainting-and-erasing.md) and [Deceptive-NeRF/3DGS Pipeline](11860-deceptive-nerf-3dgs-pipeline.md) by their reliance on joint optimization of the NeRF parameters against multi-view consistency constraints, rather than iterative erasing or explicit geometry reconstruction pipelines [G].

## Shared principles
All methods in this family operate on a pre-trained NeRF representation $f_\theta: (\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$, where $\mathbf{x}$ is a 3D coordinate, $\mathbf{d}$ is the viewing direction, $\sigma$ is volume density, and $\mathbf{c}$ is color [G]. The core mechanism involves an optimization loop that minimizes a loss function $L$ to update the NeRF parameters $\theta$ (or a subset thereof) [G].

The general optimization objective is:
$$
L = L_{render} + \lambda_{guidance} L_{guidance} + \lambda_{reg} L_{reg}
$$
where $L_{render}$ is the standard photometric reconstruction loss on visible pixels, $L_{guidance}$ incorporates external priors (e.g., 2D inpainted images, diffusion model gradients, or semantic features), and $L_{reg}$ prevents artifacts or overfitting [G].

Key shared components include:
1. **Masking/Selection:** A binary or probabilistic mask $M$ or selection field identifies the region of interest (ROI) or occluded areas, typically user-defined via sketching or language instructions [G].
2. **External Priors:** Methods rely on 2D priors to guide 3D changes, commonly using diffusion guidance (e.g., Score Distillation Sampling from text-to-image models) or semantic/text features (e.g., CLIP or LSeg) to align rendered features with prompts [G].
3. **View Consistency Enforcement:** To prevent inconsistencies across views, methods enforce multi-view constraints through implicit geometrical and photometric priors embodied by the neural network, which automatically propagates single-view edits to all views [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch

def sample_rays(scene_bounds):
    """Sample rays through the scene bounds."""
    pass

def volume_render(nerf_model, rays):
    """Volume render rays to get colors and transmittances."""
    pass

def edit_nerf(nerf_model, mask, guidance_priors, target_images, optimizer, epochs, lambda_guidance=1.0, lambda_reg=0.01):
    """
    General optimization loop for NeRF editing.
    """
    for epoch in range(epochs):
        optimizer.zero_grad()
        total_loss = 0.0
        rays = sample_rays(nerf_model.scene_bounds)
        rendered_colors, transmittances = volume_render(nerf_model, rays)
        loss_render = torch.sum((rendered_colors - target_images)**2 * (1 - mask))
        total_loss += loss_render
        loss_guidance = torch.sum((rendered_colors - guidance_priors)**2 * mask)
        total_loss += lambda_guidance * loss_guidance
        loss_reg = torch.sum(nerf_model.parameters**2)
        total_loss += lambda_reg * loss_reg
        total_loss.backward()
        optimizer.step()
    return nerf_model
```

## Subtopics

### [NeRF-In Inpainting Optimization](12372-nerf-in-inpainting-optimization.md)
NeRF-In is a framework for removing unwanted objects or retouching undesired regions in a 3D scene represented by a pre-trained Neural Radiance Field (NeRF) without requiring category-specific training data or procedures. It solves the problem of intuitive 3D editing by optimizing the NeRF parameters $\Theta$ based on user-provided masks and RGB-D priors derived from 2D images. Unlike methods that rely on diffusion models or semantic features, NeRF-In uses explicit color and depth guidance generated from 2D inpainting and depth completion techniques to jointly inpaint image content across multiple views. It sets itself apart from siblings like [Adaptive View Selection for Inpainting](12405-adaptive-view-selection-for-inpainting.md) by relying on a fixed trajectory of sampled views and explicit RGB-D losses rather than adaptive view weighting or reference images.

### [Adaptive View Selection for Inpainting](12405-adaptive-view-selection-for-inpainting.md)
Adaptive View Selection for Inpainting addresses the inconsistency artifacts inherent in applying 2D inpainting priors to occluded regions in Neural Radiance Fields (NeRFs) by dynamically selecting which training views contribute to the optimization of the occluded area. Unlike standard NeRF editing that applies uniform guidance, it employs a regional average gradient metric to determine whether the occluded region should rely on the appearance prior from a pretrained 2D inpainter or on supplementary geometric and photometric information from other visible views. This ensures multi-view consistency while preserving texture details in complex occluded areas.

### [Reference-guided Controllable Inpainting of NeRFs](13952-reference-guided-controllable-inpainting-of-nerfs.md)
Reference-guided Controllable Inpainting of NeRFs is a 3D inpainting method that uses a single inpainted reference view to guide the geometry and appearance of a Neural Radiance Field (NeRF), ensuring view consistency and generating view-dependent effects [G]. It solves the problem of view inconsistencies and lack of view-dependent effects (VDEs) in 3D scene editing by avoiding the need for multi-view inpainted inputs [G]. Unlike methods that inpaint all views independently, this approach leverages a single user-provided 2D inpainting to propagate consistent geometry and appearance to all novel views [G].

### Interactive Nerflets Editing
#### step
- [S1] Select individual objects using instance labels. Manipulate the nerflet structure directly (e.g., copy-and-paste for duplication, deletion for removal).
#### parameter
- [S1] Rendering resolution for interactive preview: up to 320 × 240 pixels. Supports real-time volume-rendered RGB or depth images while adjusting object bounding boxes.
#### pitfall
- [S1] When deleting objects, empty scene regions will not carry any density after deletion, as there is nothing there to evaluate.
#### number
- [S1] Performance benchmark: 320 × 240 resolution, 192 samples/pixel, 31 FPS on 4 A100 GPUs with 64 nerflets, achieving 457 million sample evaluations per second.

## Background
The problem of 3D scene editing and inpainting has evolved from simple 2D texture projection to complex differentiable optimization [G]. Early approaches often suffered from multi-view inconsistencies because they treated each view independently [G]. The introduction of NeRF [G] enabled view-consistent editing by optimizing the underlying continuous representation [G]. Recent works have refined this by incorporating explicit depth guidance and reference-based constraints to handle complex occlusions and view-dependent effects [NeRF-In Inpainting Optimization](12372-nerf-in-inpainting-optimization.md) and [Reference-guided Controllable Inpainting of NeRFs](13952-reference-guided-controllable-inpainting-of-nerfs.md). The Nerflets approach [S1] represents a shift towards explicit, structure-aware representations that allow for direct manipulation without optimization, offering a different paradigm for object removal.

## Sources
[S1] Nerflets: Local Radiance Fields for Efficient Structure-Aware 3D Scene Representation from 2D Supervision, https://doi.org/10.1109/cvpr52729.2023.00800, fetched 2026-10-26
