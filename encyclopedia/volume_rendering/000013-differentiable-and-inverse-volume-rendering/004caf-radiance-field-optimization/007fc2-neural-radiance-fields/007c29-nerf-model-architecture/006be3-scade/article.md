# SCADE

Also called: Space Carving with Ambiguity-Aware Depth Estimates

## Overview
SCADE is a NeRF reconstruction approach that regularizes optimization with multimodal depth estimates from an ambiguity-aware prior, resolving ambiguities via a space carving loss that fuses estimates across views to achieve globally consistent 3D reconstruction [S1]. Unlike Dense Depth Prior (DDP), which uses a unimodal Gaussian prior and 2D supervision on moments, SCADE uses a multimodal prior and 3D supervision on the full distribution [S1]. This distinction allows SCADE to clear "dust" in space by supervising the full distribution of ray termination distances rather than just moments [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of images with known camera poses (obtained via SfM [S1]), and a pretrained ambiguity-aware depth estimation prior [S1].
*   **Outputs:** A NeRF model $\Phi$ outputting volume density $\sigma$ and RGB color $\mathbf{c}$, optimized to be consistent with the multimodal depth priors [S1].

**Data Structures:**
The method integrates $M$ depth estimates per ray from the ambiguity-aware prior [S1].

**Parameters:**
*   $M$: Number of depth estimates used in experiments, set to 20 [S1].
*   Training Dataset for Prior: Taskonomy [S1].
*   Prior Initialization: Weights initialized with the pretrained LeReS model [S1].

**Ambiguity-Aware Prior:**
The prior captures multimodal distributions (e.g., depth through glass, on glass, or a mixture) by exploiting inconsistently labeled training data from Taskonomy [S1]. It uses cIMLE to model multiple possible outputs even with single ground truth labels [S1]. For a given view, the prior outputs $M$ depth estimates [S1].

**Space Carving Loss:**
The core innovation is the space carving loss, which supervises the full distribution of ray termination distances [S1].
1.  For a ray $r$, let the NeRF predict a distribution of termination distances [S1].
2.  Let the prior provide $M$ depth estimates $\{d_1, \dots, d_M\}$ for the corresponding 2D pixel [S1].
3.  The loss enforces that the probability density of points in front of any sample must decrease to move the sample farther in depth [S1].
4.  This effectively "carves" space by ensuring that only depths consistent with the multimodal prior across multiple views are retained [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_scape(nerf_model, images, poses, prior_model, M=20, num_epochs=1000, lr=5e-4):
    params = nerf_model.parameters()
    for epoch in range(num_epochs):
        for image, pose in zip(images, poses):
            rays = generate_rays(image.shape, pose)
            depth_priors = prior_model(image)
            z_vals = sample_z_vals(rays, near_plane=0.0, far_plane=1.0, N_samples=128)
            points = [rays.origins[i] + rays.directions[i] * z_vals[i, j] for i in range(len(rays)) for j in range(len(z_vals[0]))]
            sigma, rgb = nerf_model(points, rays.directions)
            rendered_colors = volume_rendering(rgb, sigma, z_vals, rays.directions)
            rendering_loss = mean_squared_error(rendered_colors, image)
            depth_priors_mapped = map_priors_to_rays(depth_priors, rays)
            space_carving_loss = compute_space_carving_loss(z_vals, sigma, depth_priors_mapped, M)
            total_loss = rendering_loss + space_carving_loss
            update_parameters(params, total_loss, lr)

def compute_space_carving_loss(z_vals, sigma, depth_priors, M):
    loss = 0.0
    count = 0
    for i in range(len(z_vals)):
        weights = compute_rendering_weights(z_vals[i], sigma[i])
        for m in range(M):
            in_front = [j for j in range(len(z_vals[i])) if z_vals[i, j] < depth_priors[i, m]]
            cumulative = sum(weights[j] for j in in_front)
            loss += cumulative
            count += 1
    return loss / count

def compute_rendering_weights(z_vals_ray, sigma_ray):
    deltas = [z_vals_ray[j+1] - z_vals_ray[j] for j in range(len(z_vals_ray)-1)] + [0.0]
    alphas = [1.0 - exp(-sigma_ray[j] * deltas[j]) for j in range(len(sigma_ray))]
    T = [1.0]
    for j in range(1, len(alphas)):
        T.append(T[-1] * (1.0 - alphas[j-1]))
    weights = [alphas[j] * T[j] for j in range(len(alphas))]
    return weights

def generate_rays(image_shape, pose):
    # Standard ray generation from camera intrinsics and pose
    pass # Not given in the sources.

def sample_z_vals(rays, near_plane, far_plane, N_samples):
    # Standard stratified sampling between near and far planes
    pass # Not given in the sources.

def volume_rendering(rgb, sigma, z_vals, directions):
    # Standard volume rendering equation
    pass # Not given in the sources.

def map_priors_to_rays(depth_priors, rays):
    # Standard ray-to-pixel mapping
    pass # Not given in the sources.

def update_parameters(params, loss, lr):
    # Standard gradient descent step
    pass # Not given in the sources.
```

**Edge Cases and Pitfalls:**
*   **Non-opaque surfaces:** Reflective or transparent surfaces (e.g., glass, mirrors) create ambiguous depth estimates [S1]. The ambiguity-aware prior handles this by modeling multiple modes, but the space carving loss must correctly fuse these modes across views [S1].
*   **Sparsity:** The method is robust to sparse views but performance degrades if the average number of visible views per point is too low [S1]. In tests with 18 views (1.87 avg visible), PSNR dropped to 19.35 for DDP and 21.66 for SCADE [S1].

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources.

**Measured Performance:**
*   **ScanNet:** SCADE achieves PSNR 21.54, SSIM 0.732, LPIPS 0.292, outperforming Vanilla NeRF (19.03, 0.670, 0.398), DDP (19.29, 0.695, 0.368), and others [S1].
*   **In-the-Wild (iPhoneX):** SCADE achieves PSNR 22.82, SSIM 0.743, LPIPS 0.347, outperforming Vanilla NeRF (20.46, 0.713, 0.398) and DDP (21.28, 0.727, 0.366) [S1].
*   **Ablation (ScanNet):**
    *   MonoSDF supervision: PSNR 20.13 [S1].
    *   DDP prior single sample: PSNR 20.85 [S1].
    *   DDP prior multiple samples: PSNR 21.00 [S1].
    *   SCADE prior single sample: PSNR 21.22 [S1].
    *   SCADE (Ours): PSNR 21.54 [S1].
*   **Sparsity Test (Scene781 ScanNet):**
    *   18 views (1.87 avg visible): DDP PSNR 19.35, SCADE PSNR 21.66 [S1].
    *   24 views (2.2 avg visible): DDP PSNR 23.56, SCADE PSNR 24.84 [S1].

**Strengths and Limitations:**
*   **Strengths:** Handles non-opaque surfaces better than baselines by recovering objects behind glass [S1]. Robust to out-of-domain priors (trained on Taskonomy, tested on in-the-wild data) [S1]. 3D supervision clears "dust" in space [S1].
*   **Limitations:** Requires a depth estimation prior. Performance is sensitive to the sparsity of input views [S1].

**When to use it:**
Use SCADE when dealing with indoor scenes captured by a modest number of in-the-wild views, especially if non-opaque surfaces (glass, mirrors) are present [S1]. It is superior to DDP when the depth prior is ambiguous or multimodal [S1].

**When not to use it:**
Not given in the sources.

## Background
SCADE was introduced in the paper "SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates" [S1]. It addresses the underconstrained nature of NeRF reconstruction with few views by regularizing optimization with depth estimates [S1]. The key technical contribution is modeling multimodality in depth estimates to capture inherent ambiguities in monocular depth estimation and non-opaque surfaces [S1]. The ambiguity-aware prior is trained on the Taskonomy dataset using cIMLE to handle inconsistently labeled data [S1]. The method was evaluated on ScanNet and in-the-wild iPhoneX data [S1].

## Sources
[S1] SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates, https://doi.org/10.1109/cvpr52729.2023.01585, fetched 2026-10-29
