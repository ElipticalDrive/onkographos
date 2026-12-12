# Diffusion-guided editing
## Overview
Diffusion-guided editing methods modify pre-trained NeRF representations by leveraging 2D text-to-image diffusion models as external priors to guide 3D-consistent changes [S1]. This family distills 2D inpainting results from diffusion models into a single 3D scene through iterative optimization [S1].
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
def edit_nerf(nerf_model, mask, guidance_priors, optimizer, epochs, target_images, lambda_guidance=1.0, lambda_reg=0.1, batch_size=256):
    """
    General optimization loop for NeRF editing.
    """
    for epoch in range(epochs):
        optimizer.zero_grad()
        total_loss = 0.0
        rays = [random_ray(nerf_model.scene_bounds) for _ in range(batch_size)]
        rendered_colors, transmittances = nerf_model.ray_march(rays)
        loss_render = sum((c - t)**2 for c, t in zip(rendered_colors.flatten(), target_images.flatten())) / len(rendered_colors)
        total_loss += loss_render
        loss_guidance = sum((c - g)**2 for c, g in zip(rendered_colors.flatten(), guidance_priors.flatten())) / len(rendered_colors)
        total_loss += lambda_guidance * loss_guidance
        loss_reg = sum(p**2 for p in nerf_model.parameters())
        total_loss += lambda_reg * loss_reg
        total_loss.backward()
        optimizer.step()
    return nerf_model
```

## Subtopics

### [RePaint-NeRF](14365-repaint-nerf.md)
[RePaint-NeRF](14365-repaint-nerf.md) is a framework for editing 3D content in Neural Radiance Fields (NeRF) using text prompts by leveraging a pre-trained diffusion model to guide changes in designated 3D content, ensuring view consistency and scene integrity. It solves the problem of inconsistent edits across viewpoints by iteratively alternating between updating the training dataset images via an image-conditioned diffusion model and retraining the NeRF on these updated images. Unlike [Instruct-NeRF2NeRF Optimization](15089-instruct-nerf2nerf-optimization.md) which uses a single alternating loop for global edits, RePaint-NeRF explicitly separates the process into a semantic mask extraction stage and a text-guided editing stage, using CLIP-based losses to handle "black holes" (unseen regions exposed by smaller target objects).

### [Instruct-NeRF2NeRF Optimization](15089-instruct-nerf2nerf-optimization.md)
[Instruct-NeRF2NeRF Optimization](15089-instruct-nerf2nerf-optimization.md) optimizes a pre-trained NeRF to reflect semantic edits specified by natural language instructions, using a text-to-image diffusion model as a guidance signal. It differs from sibling methods like [RePaint-NeRF](14365-repaint-nerf.md) and [Customize your NeRF](22178-customize-your-nerf.md) by leveraging InstructPix2Pix to apply instruction-based transformations directly to rendered views, rather than relying on mask-based inpainting or style transfer [G]. The method solves the problem of 3D-consistent editing by backpropagating the difference between the diffusion-edited image and the NeRF render, treating the NeRF parameters as the optimization target.

### [Customize your NeRF](22178-customize-your-nerf.md)
[Customize your NeRF](22178-customize-your-nerf.md) enhances editing quality by integrating 2D diffusion models as generative priors to generate highly detailed and stylized textures. It sets itself apart from sibling methods like [RePaint-NeRF](14365-repaint-nerf.md) and [Instruct-NeRF2NeRF Optimization](15089-instruct-nerf2nerf-optimization.md) by explicitly alternating between local region fine-tuning and global scene consistency optimization. The method operates by fine-tuning a local region based on a diffusion-generated image and optimizing the entire scene for global consistency.

#### MALD-NeRF
- **Definition:** A method employing a per-scene customization latent diffusion model to generate inpainted images, iteratively updating the training set [S1].
- **Step:** Incorporates a masked patch-based adversarial training strategy with adversarial loss and discriminator feature matching losses to refine results [S1].
- **Parameter:** Loss function: Pixel-level regression loss for reconstruction [S1].

## Background
Early approaches relied on Score Distillation Sampling (SDS) for 3D generation, which was later adapted for editing by backpropagating diffusion gradients to NeRF parameters [G]. Recent advancements have increasingly focused on exploring inpainting techniques on 3DGS, benefiting from its outstanding rendering efficiency and high-quality scene reconstruction [S1]. Recent advancements have explored integrating depth completion based on diffusion models for accurate initial completion in 3D space [S1].

## Sources
[S1] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
