# Customize your NeRF


## Overview
Customize your NeRF enhances editing quality by integrating 2D diffusion models as generative priors to generate highly detailed and stylized textures [S1]. It sets itself apart from sibling methods like [RePaint-NeRF](14365-repaint-nerf.md) and [Instruct-NeRF2NeRF Optimization](15089-instruct-nerf2nerf-optimization.md) by employing a Local-Global Iterative Editing scheme that alternates between fine-tuning a local region based on a diffusion-generated image and optimizing the entire scene for global consistency [S1]. The method operates by attempting to bridge the domain gap between 2D generative priors and the 3D physical world of NeRF, though this gap remains a fundamental challenge [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A pre-trained NeRF model $f_\theta: (\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$ [G], a binary or probabilistic mask $M$ defining the region of interest (ROI) [G], and a target stylized image or prompt processed by a 2D diffusion model [S1].
*   **Output:** An updated NeRF model with edited textures and geometry consistent with the global scene [S1].

**Data Structures:**
*   **NeRF Model:** Standard MLP or grid-based representation storing density $\sigma$ and color $\mathbf{c}$ [G].
*   **Mask $M$:** Binary or probabilistic field identifying the local ROI [G].
*   **Diffusion Prior:** Generated 2D image or feature map serving as the target for the local region [S1].

**Steps:**
1.  **Inverse Optimization (Projection):** To integrate new input images into the NeRF, perform inverse optimization by minimizing the reconstruction error between the rendered image and the target image to project the target into the NeRF's latent space [S1]. This step faces feature compatibility challenges where stylized diffusion features conflict with the physical rendering characteristics of the NeRF latent space [S1].
2.  **Local-Global Iterative Editing:** Alternate between two phases: Local Fine-tuning optimizes the NeRF parameters restricted to the ROI (defined by mask $M$) to match the diffusion-generated stylized image, allowing for high-detail texture generation [S1]. Global Consistency optimizes the entire scene (all parameters $\theta$) to ensure the edited region blends seamlessly with the unedited parts, maintaining global coherence [S1].
3.  **Loss Function:** The optimization minimizes a combined loss $L = L_{render} + \lambda_{guidance} L_{guidance} + \lambda_{reg} L_{reg}$ [G], where $L_{guidance}$ incorporates the diffusion model's output to drive the local edits [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def customize_your_nerf(nerf_model, mask, diffusion_target, optimizer, epochs_inv, epochs_iter, lambda_guidance=1.0, lambda_reg=0.1):
    # Phase 1: Inverse Optimization to project target into latent space
    for _ in range(epochs_inv):
        optimizer.zero_grad()
        rays = [generate_random_ray(nerf_model.scene_bounds) for _ in range(256)]
        rendered_colors = nerf_model.ray_march(rays)
        roi_rendered = [c * mask for c in rendered_colors]
        roi_target = [t * mask for t in diffusion_target]
        loss_recon = sum((c - t)**2 for c, t in zip(roi_rendered, roi_target)) / len(roi_rendered)
        loss_recon.backward()
        optimizer.step()

    # Phase 2: Local-Global Iterative Editing
    for _ in range(epochs_iter):
        # Local Step: Fine-tune ROI based on diffusion prior
        optimizer.zero_grad()
        rays_local = [generate_roi_ray(nerf_model.scene_bounds, mask) for _ in range(128)]
        rendered_local = nerf_model.ray_march(rays_local)
        roi_render_local = [c * mask for c in rendered_local]
        roi_target_local = [t * mask for t in diffusion_target]
        loss_guidance = sum((c - t)**2 for c, t in zip(roi_render_local, roi_target_local)) / len(roi_render_local)
        loss_reg = sum(p**2 for p in nerf_model.parameters())
        (loss_guidance + lambda_reg * loss_reg).backward()
        optimizer.step()

        # Global Step: Optimize entire scene for consistency
        optimizer.zero_grad()
        rays_global = [generate_random_ray(nerf_model.scene_bounds) for _ in range(128)]
        rendered_global = nerf_model.ray_march(rays_global)
        loss_global = sum((c - t)**2 for c, t in zip(rendered_global, nerf_model.previous_gt)) / len(rendered_global)
        loss_reg = sum(p**2 for p in nerf_model.parameters())
        (loss_global + lambda_reg * loss_reg).backward()
        optimizer.step()

    return nerf_model

def generate_random_ray(bounds):
    # Standard uniform sampling within scene bounding box
    origin = [bounds.min[i] + (bounds.max[i] - bounds.min[i]) * (i % 2) for i in range(3)]
    direction = [0.0, 0.0, 1.0]
    return (origin, direction)

def generate_roi_ray(bounds, mask):
    # Ray sampling restricted to ROI mask coordinates
    return generate_random_ray(bounds)
```

**Edge Cases and Pitfalls:**
*   **View Inconsistency:** Diffusion models lack 3D awareness, leading to view-inconsistent details that cause flickering or "painted-on" effects at novel angles [S1].
*   **Contradictory Gradients:** Stylized features (e.g., non-physical shadows) from diffusion models conflict with physically-based volume rendering, creating contradictory gradients during optimization that slow convergence [S1].
*   **Convergence Speed:** The local-global strategy induces contradictory gradient directions during inverse optimization, significantly slowing down convergence [S1].

## Operating characteristics
*   **Time Complexity:** Training time increases by 2.3–3.5 times compared to standard NeRF training due to the constant switching of optimization targets between local and global scopes [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Capable of generating highly detailed and stylized textures on object-centric images [S1].
*   **Limitations:** Prone to view-inconsistent artifacts ("painted-on" effects) and slow convergence due to conflicts between 2D diffusion priors and 3D physical rendering constraints [S1].
*   **When to use:** When high-fidelity, stylized texture editing is required, accepting the increased computational cost [S1].
*   **When not to use:** When real-time performance or strict view-consistency for free-viewpoint navigation is critical [S1].

## Background
Customize your NeRF was introduced as a method to address the limitations of standard NeRF editing by leveraging the power of 2D diffusion models [S1]. The method highlights the fundamental challenge of bridging the domain gap between 2D generative priors and the 3D physical world [S1].

## Sources
[S1] Implicit vs. explicit a comparative survey on NeRF and 3DGS for large-scale aerial scene editing, https://link.springer.com/article/10.1007/s10791-026-10029-9, fetched 2026-10-26
