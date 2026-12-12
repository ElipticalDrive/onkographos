# InNeRF360


## Overview
InNeRF360 is a 3D scene editing and inpainting method that generates view-consistent results by combining 2D inpainting priors with 3D diffusion regularization [S1]. It solves localized 3D modification by first establishing consistent 2D segmentation and inpainting across multiple views, then training a NeRF on these results and refining it with 3D diffusion priors to eliminate artifacts [S1]. It differs from direct field optimization methods by decoupling the editing process into a 2D generation phase and a 3D reconstruction phase [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of input images $\{I_i\}$, camera poses $\{P_i\}$, and a user-defined mask $M$ indicating the region to edit or remove [S1].
- **Outputs:** A trained NeRF model $f_\theta$ representing the edited scene [S1].

**Data Structures:**
- **Segmentation Mask:** A binary mask $M_{2D}$ for each view, refined for depth consistency [S1].
- **Inpainted Image:** A set of images $\{I'_i\}$ where masked regions are filled by a 2D inpainter [S1].
- **NeRF Model:** Standard MLP parameters $\theta$ mapping $(\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$ [G].

**Steps:**
1. **Initialization of Segmentations:** Initialize 2D segmentations using the Segment Anything Model (SAM) [S1].
2. **Depth-Warping Refinement:** Apply depth-warping to refine the 2D segmentations, ensuring they are view-consistent across the input images [S1].
3. **Multiview Inpainting:** Use a 2D image inpainter to generate inpainted images $\{I'_i\}$ for the masked regions, using the refined masks [S1].
4. **NeRF Training:** Train a NeRF from the multiview inpainted results $\{I'_i\}$ [S1].
5. **3D Diffusion Fine-tuning:** Finetune the trained NeRF using 3D diffusion priors to eliminate artifacts and ensure 3D consistency [S1].

**Formulas:**
The optimization minimizes a composite loss combining photometric reconstruction on inpainted regions and diffusion-based regularization [S1]. Exact loss weights and the specific Score Distillation Sampling (SDS) formulation are not detailed in the source [S1].

**Parameters:**
- **SAM:** Used for initial segmentation [S1].
- **2D Inpainter:** Used for filling masked regions [S1].
- **3D Diffusion Priors:** Used for fine-tuning [S1].

**Edge Cases and Pitfalls:**
- **View Inconsistency:** Without depth-warping refinement, 2D segmentations may not align across views [S1].
- **Artifacts:** Direct training on inpainted images may result in 3D artifacts, necessitating 3D diffusion fine-tuning [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def innerf360(input_images, camera_poses, mask):
    # Standard operations: segment_anything_model, estimate_depth, warp_mask_to_other_views, 
    # resolve_view_conflicts, fill_masked_region, initialize_mlp, sample_rays, volume_render, 
    # compute_photometric_loss, encode_to_diffusion_space, diffusion_model, compute_diffusion_guidance_loss [G]
    
    # Step 1: Initialize segmentations using SAM
    initial_masks = [segment_anything_model(img) for img in input_images]
    
    # Step 2: Refine masks using depth-warping for view consistency
    refined_masks = []
    for img, pose, m in zip(input_images, camera_poses, initial_masks):
        depth = estimate_depth(img)
        warped = warp_mask_to_other_views(m, pose, camera_poses, depth)
        refined_masks.append(resolve_view_conflicts(warped))
    
    # Step 3: Generate inpainted images using a 2D inpainter
    inpainted_images = [fill_masked_region(img, m) for img, m in zip(input_images, refined_masks)]
    
    # Step 4: Train a NeRF on the inpainted images
    nerf_model = initialize_mlp()
    for epoch in range(epochs):
        rays = sample_rays(scene_bounds)
        rendered_colors = volume_render(nerf_model, rays)
        loss = compute_photometric_loss(rendered_colors, inpainted_images, camera_poses)
        loss.backward()
        optimizer.step()
    
    # Step 5: Finetune the NeRF with 3D diffusion priors
    for epoch in range(epochs):
        rays = sample_rays(scene_bounds)
        rendered_colors = volume_render(nerf_model, rays)
        # Score Distillation Sampling (SDS) loss for 3D consistency
        noise = torch.randn_like(rendered_colors)
        latents = encode_to_diffusion_space(rendered_colors)
        pred_noise = diffusion_model(latents, noise, timestep)
        loss = compute_diffusion_guidance_loss(pred_noise, noise)
        loss.backward()
        optimizer.step()
    return nerf_model
```

## Subtopics

### ViCA-NeRF
ViCA-NeRF is a variant that enhances efficiency and consistency by operating in the latent domain [S1]. It differs from standard NeRF editing by focusing on local editing via latent domain refinement rather than direct field optimization [S1]. It builds upon IN2N with improvements, using a refinement adapter with residual and self-attention mechanisms to iteratively update the training set with edited latents [S1]. It employs a delta module for targeted editing guided by prompts [S1].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** View-consistent segmentation and inpainting; artifact reduction via 3D diffusion [S1].
- **Limitations:** Relies on external models (SAM, 2D inpainter, 3D diffusion) which may introduce dependencies and computational overhead [S1].
- **When to use:** When view-consistent 3D editing is required and external 2D/3D priors are available [S1].
- **When not to use:** When computational resources are limited or external model dependencies are undesirable [S1].

## Background
InNeRF360 was introduced in a survey on 3D editing based on NeRF and 3DGS [S1]. It represents a pipeline approach that leverages advances in 2D inpainting and 3D diffusion models to address the challenges of 3D scene editing [S1].

## Sources
[S1] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
