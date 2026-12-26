# NeRF Editing and Inpainting Procedures


## Overview
NeRF Editing and Inpainting Procedures modify a pre-trained Neural Radiance Field (NeRF) to achieve visual changes such as object removal, colorization, geometric transformation, or stylization by optimizing its parameters to align with external 2D priors or geometric constraints [G]. Unlike standard NeRF training which reconstructs the entire scene from scratch, these methods focus on modifying specific regions defined by user masks or prompts while preserving the integrity of the unmasked background [G]. They distinguish themselves from siblings like [Progressive Inpainting-and-Erasing](8658-progressive-inpainting-and-erasing.md) and [Deceptive-NeRF/3DGS Pipeline](11860-deceptive-nerf-3dgs-pipeline.md) by their reliance on joint optimization of the NeRF parameters against multi-view consistency constraints, rather than iterative erasing or explicit geometry reconstruction pipelines [G].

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
import math
import random

def sample_rays(scene_bounds, num_rays):
    """Sample rays uniformly through scene bounds."""
    rays = []
    min_x, max_x, min_y, max_y, min_z, max_z = scene_bounds
    for _ in range(num_rays):
        ox = random.uniform(min_x, max_x)
        oy = random.uniform(min_y, max_y)
        oz = random.uniform(min_z, max_z)
        dx, dy, dz = random.random(), random.random(), random.random()
        norm = math.sqrt(dx*dx + dy*dy + dz*dz)
        rays.append(((ox, oy, oz), (dx/norm, dy/norm, dz/norm)))
    return rays

def volume_render(nerf_model, rays, num_samples, step_size):
    """Volume render rays to get colors and transmittances."""
    rendered_colors = []
    transmittances = []
    for origin, direction in rays:
        color = [0.0, 0.0, 0.0]
        T = 1.0
        for i in range(num_samples):
            t = i * step_size
            x = (origin[0] + t * direction[0], 
                 origin[1] + t * direction[1], 
                 origin[2] + t * direction[2])
            sigma, c = nerf_model.query(x, direction)
            alpha = 1.0 - math.exp(-sigma * step_size)
            color[0] += T * alpha * c[0]
            color[1] += T * alpha * c[1]
            color[2] += T * alpha * c[2]
            T *= (1.0 - alpha)
            if T < 1e-4:
                break
        rendered_colors.append(color)
        transmittances.append(T)
    return rendered_colors, transmittances

def edit_nerf(nerf_model, mask, guidance_priors, target_images, optimizer, epochs, lambda_guidance=1.0, lambda_reg=0.01, num_rays=256, num_samples=64, step_size=0.5):
    """
    General optimization loop for NeRF editing.
    """
    for epoch in range(epochs):
        optimizer.zero_grad()
        total_loss = 0.0
        rays = sample_rays(nerf_model.scene_bounds, num_rays)
        rendered_colors, transmittances = volume_render(nerf_model, rays, num_samples, step_size)
        
        # Compute photometric loss on masked pixels
        loss_render = sum((c - t)**2 for c, t in zip(rendered_colors, target_images)) * (1 - mask)
        total_loss += loss_render
        
        # Compute guidance loss
        loss_guidance = sum((c - g)**2 for c, g in zip(rendered_colors, guidance_priors)) * mask
        total_loss += lambda_guidance * loss_guidance
        
        # Compute regularization loss
        loss_reg = sum(p**2 for p in nerf_model.parameters())
        total_loss += lambda_reg * loss_reg
        
        total_loss.backward()
        optimizer.step()
    return nerf_model
```

## Subtopics

### [Progressive Inpainting-and-Erasing](8658-progressive-inpainting-and-erasing.md)
Progressive Inpainting-and-Erasing (PERF) reconstructs a panoramic Neural Radiance Field (NeRF) from a single input panorama by iteratively synthesizing novel views and refining the 3D geometry. It solves the problem of geometry conflicts that arise when inpainting invisible regions with 2D priors, which often violate the depth consistency of already learned visible regions. Unlike standard single-view NeRF methods that may produce inconsistent geometry, PERF explicitly detects and erases conflicted regions from the training supervision, ensuring view-consistent 3D reconstruction.

### [Deceptive-NeRF/3DGS Pipeline](11860-deceptive-nerf-3dgs-pipeline.md)
Deceptive-NeRF/3DGS is a sparse-view reconstruction method that enhances NeRF or 3D Gaussian Splatting representations by continuously densifying input observations with synthetic pseudo-observations generated by a diffusion model during training. It sets itself apart from sibling methods by acquiring uncertainty through correspondence matching (reprojecting real input views to novel views) rather than ensemble learning or variational inference, thereby enforcing epipolar constraints with minimal extra computation.

### [Blended-NeRF](12273-blended-nerf.md)
Blended-NeRF is a framework for editing a specific region of interest (ROI) in an existing Neural Radiance Field (NeRF) scene based on text prompts and a user-defined 3D ROI box. It solves the problem of local 3D editing by synthesizing a new object inside the ROI and blending it seamlessly with the original scene using volumetric blending, without requiring semantic decomposition or 2D masks. Unlike methods that synthesize objects from scratch (e.g., Dream Fields) or require complex segmentation masks (e.g., Volumetric Disentanglement), Blended-NeRF initializes a generator NeRF with the original scene's weights and blends the radiance fields of the original and generator models along view rays.

### [NeRF Editing Procedure](12491-nerf-editing-procedure.md)
The NeRF Editing Procedure modifies a pre-trained Neural Radiance Field (NeRF) to achieve visual changes such as object removal, colorization, or geometric transformation by applying selection-based transforms directly during ray marching. It distinguishes itself from standard NeRF training by querying an auxiliary selection field (e.g., a Distilled Feature Field) to identify a region of interest, then applying direct density or color modifications before volume rendering. Unlike methods that rely solely on iterative diffusion distillation, this procedure explicitly defines how ray-marching queries are transformed based on selection probabilities. It builds on [NeRF Editing and Inpainting Procedures](12494-nerf-editing-and-inpainting-procedures.md) for the underlying optimization loop and loss formulation.

### [NeRF-Art](13438-nerf-art.md)
NeRF-Art is a text-guided stylization method that manipulates the appearance and geometry of a pre-trained Neural Radiance Field (NeRF) using a simple text prompt, without requiring mesh guidance. It distinguishes itself from prior approaches by simultaneously altering geometry and texture while maintaining cross-view consistency, addressing the insufficiency of standard CLIP similarity constraints by introducing a hybrid global-local contrastive loss and weight regularization.

### [RePaint-NeRF Limitations](14340-repaint-nerf-limitations.md)
This article documents the specific failure modes, computational bottlenecks, and geometric artifacts inherent to the RePaint-NeRF method. It addresses the problem of understanding why text-guided NeRF editing fails under conditions of drastic shape change, restricted viewing angles, or high-resolution demands.

### [Semantic and Language-Guided Editing](14393-semantic-and-language-guided-editing.md)
Semantic and language-guided editing enables the modification of 3D neural radiance fields (NeRFs) using high-level instructions, such as text prompts or image sketches, to alter specific objects or regions while preserving the rest of the scene. Unlike generic editing methods that rely solely on photometric reconstruction or basic mask blending, this family leverages 2D generative or semantic models to enforce view-consistent, semantically accurate changes, often through Score Distillation Sampling (SDS) or feature distillation.

### [InNeRF360](14845-innerf360.md)
InNeRF360 is a 3D scene editing and inpainting method that generates view-consistent results by combining 2D inpainting priors with 3D diffusion regularization. It solves localized 3D modification by first establishing consistent 2D segmentation and inpainting across multiple views, then training a NeRF on these results and refining it with 3D diffusion priors to eliminate artifacts. It differs from direct field optimization methods by decoupling the editing process into a 2D generation phase and a 3D reconstruction phase.

### [Diffusion-guided editing](15110-diffusion-guided-editing.md)
Diffusion-guided editing methods modify pre-trained NeRF representations by leveraging 2D text-to-image diffusion models as external priors to guide 3D-consistent changes. This family distills 2D inpainting results from diffusion models into a single 3D scene through iterative optimization.

### [Inpainting and Object Removal](17712-inpainting-and-object-removal.md)
This family encompasses methods for removing unwanted objects or filling occluded regions in a pre-trained Neural Radiance Field (NeRF) by optimizing its parameters to align with external 2D priors or geometric constraints. Unlike standard NeRF training which reconstructs the entire scene, these methods focus on modifying specific regions defined by user masks while preserving the integrity of the unmasked background. They distinguish themselves from siblings like [Progressive Inpainting-and-Erasing](8658-progressive-inpainting-and-erasing.md) and [Deceptive-NeRF/3DGS Pipeline](11860-deceptive-nerf-3dgs-pipeline.md) by their reliance on joint optimization of the NeRF parameters against multi-view consistency constraints, rather than iterative erasing or explicit geometry reconstruction pipelines.

### [NeRFshop](18735-nerfshop.md)
NeRFshop is an end-to-end method for the interactive editing of full Neural Radiance Field (NeRF) scenes, specifically designed to allow users to select and deform objects through cage-based transformations. It distinguishes itself from other editing methods by integrating directly into the rendering pipeline of Instant-NGP, enabling real-time interaction via a GPU-friendly two-level interpolation scheme and volumetric membrane correction to minimize artifacts. Unlike methods that rely on external diffusion models or semantic priors for guidance, NeRFshop relies on direct geometric manipulation defined by user-drawn cages and scribbles.

### [NeRF Distillation](18736-nerf-distillation.md)
NeRF Distillation is a post-processing optimization procedure that collapses user-defined spatial edits into the canonical representation of a neural radiance field, specifically the Instant-NGP hashgrid format. Unlike iterative editing methods that maintain a separate deformation field or cage structure, this method re-trains the scene to bake the edits directly into the base hashgrid parameters. It is distinguished from sibling methods like [Progressive Inpainting-and-Erasing](8658-progressive-inpainting-and-erasing.md) by its focus on consolidating arbitrary geometric or appearance edits into a single, static representation without retaining the edit history.

#### Post-Refinement Strategy
- [S1] A strategy employed after the NeRF has been trained on updated data to enhance consistency by generating a more accurate target for each view using the modified Instruct-Pix2Pix with averaging architecture.
- [S1] Use the rendered image as input while continuing to use the mixup image as a condition.

#### Inference
- [S2] 1. Sample an edit code $z$ from the Gaussian distribution. 2. Use the translated NeRF to render the 3D scene conditioned on $z$.

#### NeRF Makeup Migration
- [S3] A makeup migration technique based on dynamic NeRF, capable of seamlessly transitioning makeup styles from a standard image to a facial image in various poses and expressions.
- [S3] Guarantees geometric and appearance consistency during the migration.

#### Conditional NeRF
- [S4, unofficial] A method to alter the color and shape of rigid objects observed in 2D images from manual user edits, enabled by a single NeRF trained on multiple object instances of the same category.
- [S4, unofficial] During editing, the network parameters are adjusted to match the shape and color of a newly observed instance.
- [S4, unofficial] A subset of tunable parameters is found which can successfully propagate user edits for novel view generation, avoiding expensive modifications of the entire network.

## Background
Not given in the sources.

## Sources
[S1] ViCA-NeRF: View-Consistency-Aware 3D Editing of Neural Radiance Fields, https://arxiv.org/abs/2402.00864v1, fetched 2026-10-26
[S2] GenN2N: Generative NeRF2NeRF Translation, https://doi.org/10.1109/CVPR52733.2024.00488, fetched 2026-10-29
[S3] Neural Radiance Field-based Visual Rendering: a Comprehensive Review, https://ieeexplore.ieee.org/abstract/document/11455380, fetched 2026-10-30
[S4] Advances in Neural Rendering, https://doi.org/10.48550/arxiv.2111.05849, fetched 2026-10-26 (unofficial)
