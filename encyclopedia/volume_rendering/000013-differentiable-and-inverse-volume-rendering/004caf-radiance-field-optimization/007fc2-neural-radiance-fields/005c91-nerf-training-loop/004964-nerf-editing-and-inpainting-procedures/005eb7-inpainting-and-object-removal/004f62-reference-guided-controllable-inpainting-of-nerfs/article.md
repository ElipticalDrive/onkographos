# Reference-guided Controllable Inpainting of NeRFs

Also called: Reference-guided Inpainting

## Overview
A 3D inpainting algorithm that uses a single inpainted reference view to guide the geometry and appearance of a NeRF, avoiding view inconsistencies and generating view-dependent effects [S2]. It differs from multi-view inpainting methods by requiring only one edited reference image rather than a consistent set of 2D inpainted frames, relying on monocular depth estimation and bilateral solvers to propagate this single view into a coherent 3D scene [S1, S2].

## How it works
**Inputs:** $n$ input images $\{I_i\}_{i=1}^n$, camera transform matrices $\{\Pi_i\}_{i=1}^n$, masks $\{M_i\}_{i=1}^n$ delineating unwanted regions, and a single inpainted reference view $I_r$ where $r \in \{1, ..., N\}$ [S2].

**Data Structures:**
*   **NeRF Model $f_\theta$**: A multi-layer perceptron mapping 3D coordinate $\mathbf{x}$ and viewing direction $\mathbf{d}$ to volume density $\sigma$ and color $\mathbf{c}$ [G].
*   **Ray Set $R$**: Sampled from scene bounds using camera poses [G].
*   **Masked/Unmasked Ray Sets**: $R_{unmasked}$ corresponds to pixels in $\{I_i(1 - M_i)\}_{i=1}^n$; $R_{masked}$ corresponds to pixels in $\{I_i M_i\}_{i=1}^n$ [S2].

**Steps:**
1.  **Initialization**: Initialize $f_\theta$ with input images [G].
2.  **Stage 1: Unmasked Supervision**: Supervise $f_\theta$ on unmasked pixels for $N_{depth}$ iterations using the standard NeRF reconstruction loss $L_{rec}^{unmasked}$ [S2]. This allows unmasked geometry to converge while keeping the masked region under-fit to facilitate later alteration [S2].
3.  **Geometry Supervision (Masked)**: Use a monocular depth estimator to back-project the inpainted reference view $I_r$ to 3D positions [S2]. Compute a disparity map $D(r) = \hat{\zeta}^{-1}(r)$, where $\hat{\zeta}(r)$ is the estimated depth [S2]. Align this with the current NeRF and compute masked depth supervision loss $L_{depth}^{masked}$ [S2].
4.  **View-Dependent Effects (VDEs)**: Use a view-substitution technique followed by bilaterally guided inpainting to obtain target colors $I_{br,t}$ for non-reference views [S2]. These target colors are used to compute the masked reconstruction loss $L_{rec}^{masked}$ [S2].
5.  **Disocclusion Handling**: For non-reference disoccluded regions not supervised by the single reference view, use image inpainters to guide both geometry and appearance via loss $L_{do}$ [S2].
6.  **Optimization Loop**: Minimize the total loss $L$ for the remaining epochs [S2]. The losses $L_{depth}^{masked}$, $L_{rec}^{masked}$, and $L_{do}$ are computed every $N_{depth}$, $N_{bilateral}$, and $N_{do}$ iterations respectively [S2].

**Formulas:**
The total loss is:
$$
L = L_{rec}^{unmasked} + \gamma_{depth} L_{depth}^{masked} + \gamma_{rec} L_{rec}^{masked} + \gamma_{do} L_{do}
$$
where $L_{rec}^{unmasked}$ is defined as [S2]:
$$
L_{rec}^{unmasked} = \mathbb{E}_{r \sim R_{unmasked}} \| \hat{C}(r) - C_{GT}(r) \|^2
$$
$\hat{C}(r)$ is the rendered color, $C_{GT}(r)$ is the ground truth color, and $\gamma$ terms are weighting coefficients [S2]. $L_{depth}^{masked}$ aligns NeRF depth with the reference disparity map, $L_{rec}^{masked}$ matches rendered colors to bilateral targets $I_{br,t}$, and $L_{do}$ guides disoccluded regions using image inpainters [S2].

**Parameters:**
*   $N_{depth}$: Iterations for Stage 1 unmasked supervision.
*   $N_{bilateral}$: Iteration frequency for bilateral solver VDE computation.
*   $N_{do}$: Iteration frequency for disocclusion handling.
*   $\gamma_{depth}, \gamma_{rec}, \gamma_{do}$: Loss weights [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def sample_rays(images, masks, poses, n_rays=1024):
    """Sample rays through scene bounds for given images and masks."""
    # Back-project pixel coordinates using camera poses to get origins and directions
    # Standard ray sampling operation [G]
    pass

def volume_render(nerf_model, origins, directions, near=0.0, far=1.0, N_samples=192):
    """Standard NeRF volume rendering."""
    # Sample points along rays, query MLP for density and color, composite via alpha blending
    # Standard volume rendering operation [G]
    pass

def get_gt_colors(images, masks, origins, directions):
    """Extract ground truth colors for sampled rays."""
    # Map ray indices to image pixels and extract RGB values
    # Standard pixel sampling operation [G]
    pass

def estimate_depth_from_rays(nerf_model, origins, directions, near=0.0, far=1.0, N_samples=192):
    """Estimate depth from NeRF by replacing color with transmittance in rendering equation."""
    # Standard depth estimation from NeRF transmittance [G]
    pass

def get_target_disparities(estimated_disparities, poses, ref_disparity_map):
    """Align estimated disparities with reference view disparity map."""
    # Project 3D points to reference view and sample disparity
    # Standard projection operation [G]
    pass

def find_disoccluded_rays(images, masks, poses, nerf_model):
    """Identify rays in non-reference views that fall into disoccluded regions."""
    # Detect regions not covered by reference view projection
    # Standard disocclusion detection operation [G]
    pass

def reference_guided_inpainting(nerf_model, images, masks, poses, ref_view_idx,
                                ref_inpainting, depth_estimator, bilateral_solver,
                                disocclusion_inpainter, optimizer, epochs,
                                N_depth, N_bilateral, N_do,
                                gamma_depth, gamma_rec, gamma_do):
    # Stage 1: Unmasked supervision for N_depth iterations
    for epoch in range(N_depth):
        optimizer.zero_grad()
        origins, directions = sample_rays(images, masks, poses)
        rendered_colors = volume_render(nerf_model, origins, directions)
        gt_colors = get_gt_colors(images, masks, origins, directions)
        loss_unmasked = torch.mean((rendered_colors - gt_colors) ** 2)
        loss_unmasked.backward()
        optimizer.step()

    # Precompute disparity map from inpainted reference view
    ref_depth = depth_estimator.predict(ref_inpainting)
    disparity_map = 1.0 / (ref_depth + 1e-8)

    # Precompute bilateral target colors for non-reference views
    bilateral_targets = {}
    for i in range(len(images)):
        if i == ref_view_idx:
            continue
        bilateral_targets[i] = bilateral_solver.compute(
            ref_inpainting, disparity_map, poses[i], poses[ref_view_idx]
        )

    # Stage 2: Joint optimization loop
    for epoch in range(N_depth, epochs):
        optimizer.zero_grad()
        total_loss = 0.0

        # 1. Unmasked reconstruction loss (maintains unmasked geometry)
        origins_u, dirs_u = sample_rays(images, masks, poses)
        colors_u = volume_render(nerf_model, origins_u, dirs_u)
        gt_u = get_gt_colors(images, masks, origins_u, dirs_u)
        total_loss += torch.mean((colors_u - gt_u) ** 2)

        # 2. Masked depth supervision (every N_depth iterations)
        if epoch % N_depth == 0:
            origins_m, dirs_m = sample_rays(images, masks, poses)
            depths_m = estimate_depth_from_rays(nerf_model, origins_m, dirs_m)
            disparities_m = 1.0 / (depths_m + 1e-8)
            target_disps = get_target_disparities(disparities_m, poses, disparity_map)
            total_loss += gamma_depth * torch.mean((disparities_m - target_disps) ** 2)

        # 3. Masked reconstruction loss with VDEs (every N_bilateral iterations)
        if epoch % N_bilateral == 0:
            origins_m, dirs_m = sample_rays(images, masks, poses)
            colors_m = volume_render(nerf_model, origins_m, dirs_m)
            targets_m = torch.zeros_like(colors_m)
            for i in range(len(images)):
                if i == ref_view_idx:
                    targets_m[i] = ref_inpainting[masks[i]]
                else:
                    targets_m[i] = bilateral_targets[i][masks[i]]
            total_loss += gamma_rec * torch.mean((colors_m - targets_m) ** 2)

        # 4. Disocclusion handling (every N_do iterations)
        if epoch % N_do == 0:
            origins_d, dirs_d = find_disoccluded_rays(images, masks, poses, nerf_model)
            if len(origins_d) > 0:
                colors_d = volume_render(nerf_model, origins_d, dirs_d)
                targets_d = disocclusion_inpainter.generate(colors_d, images, masks, poses)
                total_loss += gamma_do * torch.mean((colors_d - targets_d) ** 2)

        total_loss.backward()
        optimizer.step()
    return nerf_model
```

## Subtopics

### MVInpainter
A multi-view consistent inpainting model designed to bridge 2D and 3D scene editing [S1]. It employs domain adapters and motion modules as video priors to enhance cross-view consistency [S1]. It introduces a Reference Key&Value concatenation technique for appearance consistency while incorporating slot attention to aggregate optical flow features for controlling camera movement without explicit pose conditions [S1].

## Operating characteristics
*   **Time Complexity**: Depends on the number of optimization epochs and the frequency of bilateral solver and disocclusion handling steps [S2]. The bilateral solver adds significant per-step cost compared to standard NeRF training [S2].
*   **Memory Complexity**: Standard NeRF memory plus storage for the disparity map and bilateral target colors for all views [S2].
*   **Strengths**: Avoids view inconsistencies by using a single reference view; generates view-dependent effects; allows user control via a single inpainted image [S2].
*   **Limitations**: Relies on the quality of the monocular depth estimator and the single reference view; may struggle with large disoccluded regions if the reference view does not cover them well [S2].
*   **When to use**: When a user wants to inpaint an object or region and provide a single example of the desired appearance, and view consistency is critical [S2].
*   **When not to use**: When the reference view is insufficient to cover the geometry of the inpainted region, or when explicit multi-view 2D inpainted frames are available and preferred over single-reference guidance [S2].

## Background
Originated from the need for controllable 3D scene editing tools that avoid the view inconsistencies of naive multi-view inpainting [S2]. The method was proposed to address limitations such as lack of view-dependent effects and disocclusions in previous NeRF inpainting approaches [S2]. It builds on the concept of using 2D priors (like LaMa or Stable Diffusion) for inpainting and extends it to 3D via geometric supervision [S1, S2].

## Sources
[S1] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
[S2] Reference-guided Controllable Inpainting of Neural Radiance Fields, https://doi.org/10.1109/ICCV51070.2023.01633, fetched 2026-10-29
