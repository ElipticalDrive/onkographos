# Reference-guided Controllable Inpainting of NeRFs

Also called: Reference-guided Inpainting

## Overview
Reference-guided Controllable Inpainting of NeRFs is a 3D inpainting method that uses a single inpainted reference view to guide the geometry and appearance of a Neural Radiance Field (NeRF), ensuring view consistency and generating view-dependent effects [S2]. It solves the problem of view inconsistencies and lack of view-dependent effects (VDEs) in 3D scene editing by avoiding the need for multi-view inpainted inputs [S2]. Unlike methods that inpaint all views independently, this approach leverages a single user-provided 2D inpainting to propagate consistent geometry and appearance to all novel views [S2].

## How it works
**Inputs and Outputs:**
*   **Inputs:** $n$ input images $\{I_i\}_{i=1}^n$, camera transform matrices $\{\Pi_i\}_{i=1}^n$, binary masks $\{M_i\}_{i=1}^n$ delineating unwanted regions, and a single inpainted reference view $I_r$ where $r \in \{1, \dots, N\}$ [S2].
*   **Outputs:** An updated NeRF model $f_\theta: (\mathbf{x}, \mathbf{d}) \to (\sigma, \mathbf{c})$ that represents the scene with the object removed/inpainted [S2].

**Data Structures:**
*   **NeRF Model $f_\theta$:** A multi-layer perceptron (MLP) taking 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$, outputting density $\sigma$ and color $\mathbf{c}$ [S2].
*   **Rays $R$:** Defined by camera parameters. $R_{unmasked}$ is the set of rays corresponding to pixels in $\{I_i(1 - M_i)\}_{i=1}^n$ [S2].
*   **Depth Estimator:** A monocular depth estimation network used to predict depth maps from the reference view [S2].

**Numbered Steps:**

1.  **Initialization:** Initialize the NeRF parameters $\theta$ using the input images and masks.
2.  **Stage 1: Unmasked Supervision:** Supervise $f_\theta$ on unmasked pixels for $N_{depth}$ iterations using the standard NeRF reconstruction loss $L_{rec}^{unmasked}$. This allows the unmasked geometry and appearance to converge while keeping the masked region under-fit, facilitating later alterations [S2].
    $$
    L_{rec}^{unmasked} = \mathbb{E}_{r \sim R_{unmasked}} \| \hat{C}(r) - C_{GT}(r) \|^2
    $$
    where $\hat{C}(r)$ is the rendered color and $C_{GT}(r)$ is the ground truth color [S2].
3.  **Stage 2: Geometry Supervision via Monocular Depth:**
    *   Use a monocular depth estimator to predict the depth map for the inpainted reference view $I_r$ [S2].
    *   Back-project the pixels of $I_r$ to 3D positions using the camera matrix $\Pi_r$ and the predicted depth [S2].
    *   Compute a disparity map (inverse depth) $D(r) = \hat{\zeta}^{-1}(r)$, where $\hat{\zeta}(r)$ is the estimated depth [S2].
    *   Align this disparity map with the current NeRF's predicted depth for rays passing through the masked region of the reference view.
    *   Compute the masked depth loss $L_{depth}^{masked}$ to supervise the geometry of the inpainted region [S2].
4.  **Stage 3: View-Dependent Effects (VDEs) via Bilateral Solver:**
    *   To handle VDEs in non-reference views, use a view-substitution technique [S2].
    *   Render the current NeRF for non-reference views.
    *   Apply a bilateral solver to inpaint the masked regions of these non-reference views, using the reference view's appearance as a guide. This generates target colors $I_{br,t}$ for non-reference views that include VDEs consistent with the reference [S2].
    *   Compute the masked reconstruction loss $L_{rec}^{masked}$ using these target colors [S2].
5.  **Stage 4: Disocclusion Handling:**
    *   For non-reference disoccluded regions (areas visible in other views but not in the reference view), use image inpainters to guide geometry and appearance [S2].
    *   Compute the disocclusion loss $L_{do}$ to ensure consistency in these regions [S2].
6.  **Optimization Loop:**
    *   Combine the losses: $L = L_{rec}^{unmasked} + \gamma_{depth} L_{depth}^{masked} + \gamma_{rec} L_{rec}^{masked} + \gamma_{do} L_{do}$ [S2].
    *   Update $\theta$ using gradient descent.
    *   Losses $L_{depth}$, $L_{rec}$, and $L_{do}$ are computed every $N_{depth}$, $N_{bilateral}$, and $N_{do}$ iterations respectively [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def render_nerf(nerf_model, rays_o, rays_d):
    """
    Standard volumetric rendering of a NeRF.
    Returns rendered color C_hat.
    """
    # Placeholder for standard NeRF rendering logic
    # Assumes nerf_model is an MLP taking (x, d) -> (sigma, c)
    # and rays_o, rays_d are batched origins and directions
    # Returns C_hat of shape (batch_size, 3)
    pass

def monocular_depth_estimate(image):
    """
    Predicts depth map from a single RGB image.
    Returns depth map D of shape (H, W).
    """
    pass

def bilateral_solver_inpaint(reference_view, target_view_mask, current_render):
    """
    Uses a bilateral solver to inpaint masked regions of target_view
    guided by reference_view, preserving VDEs.
    Returns inpainted target view colors.
    """
    pass

def optimize_reference_guided_nerf(nerf_model, images, masks, camera_matrices, 
                                  inpainted_ref_view, num_steps, lr, 
                                  N_depth, N_bilateral, N_do, 
                                  gamma_depth, gamma_rec, gamma_do):
    """
    Optimizes NeRF for reference-guided inpainting.
    """
    optimizer = torch.optim.Adam(nerf_model.parameters(), lr=lr)
    
    # Precompute unmasked rays
    unmasked_rays = []
    for i, (img, mask, cam) in enumerate(zip(images, masks, camera_matrices)):
        # Create rays for unmasked pixels
        # This is a conceptual step; in practice, rays are generated from camera params
        pass
    
    for step in range(num_steps):
        optimizer.zero_grad()
        
        # Stage 1: Unmasked Reconstruction Loss
        # Compute L_rec_unmasked
        # Render unmasked rays
        rendered_unmasked = render_nerf(nerf_model, unmasked_rays_o, unmasked_rays_d)
        gt_unmasked = get_gt_colors(unmasked_rays, images, masks)
        loss_rec_unmasked = torch.mean((rendered_unmasked - gt_unmasked)**2)
        
        total_loss = loss_rec_unmasked
        
        # Stage 2: Geometry Supervision (every N_depth steps)
        if step % N_depth == 0:
            # Estimate depth from inpainted reference view
            ref_depth = monocular_depth_estimate(inpainted_ref_view)
            # Back-project to 3D and compute disparity
            # Align with NeRF depth for masked rays in reference view
            # Compute L_depth_masked
            loss_depth_masked = compute_depth_loss(nerf_model, inpainted_ref_view, ref_depth, masks)
            total_loss += gamma_depth * loss_depth_masked
            
        # Stage 3: VDEs via Bilateral Solver (every N_bilateral steps)
        if step % N_bilateral == 0:
            # For non-reference views, render current NeRF
            # Use bilateral solver to inpaint masked regions guided by reference view
            # Compute L_rec_masked against these target colors
            loss_rec_masked = compute_bilateral_guided_loss(nerf_model, images, masks, inpainted_ref_view)
            total_loss += gamma_rec * loss_rec_masked
            
        # Stage 4: Disocclusion Handling (every N_do steps)
        if step % N_do == 0:
            # Compute L_do for disoccluded regions
            loss_do = compute_disocclusion_loss(nerf_model, images, masks)
            total_loss += gamma_do * loss_do
            
        total_loss.backward()
        optimizer.step()
        
    return nerf_model
```

**Parameters:**
*   $N_{depth}$: Number of iterations for unmasked supervision before depth loss is introduced. Not given in the sources.
*   $N_{bilateral}$: Frequency of bilateral solver updates. Not given in the sources.
*   $N_{do}$: Frequency of disocclusion loss updates. Not given in the sources.
*   $\gamma_{depth}, \gamma_{rec}, \gamma_{do}$: Loss weights. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Disocclusions:** Regions visible in non-reference views but not in the reference view require specific handling ($L_{do}$) to avoid artifacts [S2].
*   **View-Dependent Effects:** Without the bilateral solver, VDEs may be lost or inconsistent [S2].
*   **Under-fitting Masked Region:** Keeping the masked region under-fit in Stage 1 is crucial for allowing alterations in later stages [S2].

## Subtopics

### MVInpainter
MVInpainter is a multi-view consistent inpainting model designed to bridge 2D and 3D scene editing [S1]. It employs domain adapters and motion modules as video priors to enhance cross-view consistency [S1]. It introduces a Reference Key&Value concatenation technique for appearance consistency while incorporating slot attention to aggregate optical flow features for controlling camera movement without explicit pose conditions [S1].

## Operating characteristics
*   **Time Complexity:** Depends on the number of optimization steps and the cost of monocular depth estimation and bilateral solver. Not given in the sources.
*   **Memory Complexity:** Depends on the NeRF size and the storage of intermediate renders and depth maps. Not given in the sources.
*   **Strengths:** Avoids view inconsistencies by using a single reference view; generates view-dependent effects; controllable via a single 2D inpainting [S2].
*   **Limitations:** Relies on the quality of the single inpainted reference view; may struggle with complex geometry and textures in disoccluded regions [S1, S2].
*   **When to use:** When a user wants to inpaint a NeRF with a specific 2D inpainting result and ensure multi-view consistency [S2].
*   **When not to use:** When multi-view inpainted inputs are available and more robust than a single reference [S2].

## Background
Reference-guided Controllable Inpainting of NeRFs was introduced in 2023 [S2]. It addresses limitations of existing scene inpainting methods, such as view inconsistencies and lack of VDEs [S2]. It builds on the concept of using 2D inpainting (e.g., SD or LaMa) on a single reference image and extending it to 3D [S1].

## Sources
[S1] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S2] Reference-guided Controllable Inpainting of Neural Radiance Fields, https://doi.org/10.1109/ICCV51070.2023.01633, fetched 2026-10-29
