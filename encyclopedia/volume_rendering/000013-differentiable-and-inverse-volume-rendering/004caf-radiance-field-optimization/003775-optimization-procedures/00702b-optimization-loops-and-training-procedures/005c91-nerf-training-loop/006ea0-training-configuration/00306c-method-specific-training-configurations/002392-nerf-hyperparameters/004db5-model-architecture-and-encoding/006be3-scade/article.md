# SCADE

Also called: Space Carving with Ambiguity-Aware Depth Estimates

## Overview
SCADE is a NeRF reconstruction approach that regularizes optimization with multimodal depth estimates from an ambiguity-aware prior, resolving ambiguities via a space carving loss that fuses estimates across views to achieve globally consistent 3D reconstruction [S1]. Unlike Dense Depth Prior (DDP), which uses a unimodal Gaussian prior and 2D supervision on moments, SCADE uses a multimodal prior and 3D supervision on the full distribution [S1]. This distinction allows SCADE to clear "dust" in space by supervising the full distribution of ray termination distances rather than just moments [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of images with known camera poses (obtained via SfM [S1]), and a pretrained ambiguity-aware depth estimation prior [S1].
*   **Outputs:** A NeRF model $\Phi$ outputting volume density $\sigma$ and RGB color $\mathbf{c}$, optimized to be consistent with the multimodal depth priors [S1].

**Data Structures:**
The method relies on the standard NeRF architecture defined in [Model Architecture and Encoding](13550-model-architecture-and-encoding.md), specifically the hierarchical positional encoding and the dual-branch MLP network [S1]. The key addition is the integration of $M$ depth estimates per ray from the ambiguity-aware prior [S1].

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
def train_scape(nerf_model, images, poses, prior_model, M=20, num_epochs=1000):
    """
    Trains a NeRF model using SCADE's space carving loss.
    
    Args:
        nerf_model: The NeRF MLP network (see Model Architecture and Encoding).
        images: List of input images.
        poses: List of camera pose matrices (R, t) for each image.
        prior_model: The ambiguity-aware depth estimation model (initialized with LeReS).
        M: Number of depth estimates to sample from the prior (default 20).
        num_epochs: Number of training epochs.
    """
    optimizer = Optimizer(nerf_model.parameters(), lr=5e-4)
    
    for epoch in range(num_epochs):
        for image, pose in zip(images, poses):
            # 1. Generate rays for the image
            rays = generate_rays(image.shape, pose)
            
            # 2. Get multimodal depth priors for the current view
            # prior_model outputs M depth estimates per pixel
            # depth_priors shape: (H, W, M)
            depth_priors = prior_model(image)
            
            # 3. Sample points along rays and query NeRF
            # Standard NeRF ray marching with stratified sampling
            z_vals = sample_z_vals(rays, near_plane=0.0, far_plane=1.0, N_samples=128)
            points = rays.origins + rays.directions * z_vals[:, None]
            
            # Query NeRF for density and color
            # sigma shape: (N_rays, N_samples)
            # rgb shape: (N_rays, N_samples, 3)
            sigma, rgb = nerf_model(points, rays.directions)
            
            # 4. Compute rendering loss (e.g., MSE against ground truth image)
            rendered_colors = volume_rendering(rgb, sigma, z_vals, rays.directions)
            rendering_loss = mse_loss(rendered_colors, image_pixels)
            
            # 5. Compute Space Carving Loss
            # Map ray depths to pixel coordinates to retrieve priors
            # depth_priors_mapped shape: (N_rays, M)
            depth_priors_mapped = map_priors_to_rays(depth_priors, rays)
            
            # Compute loss based on the full distribution of ray termination distances
            # The loss decreases probability density of points in front of a sample
            # to move it farther in depth, aligning with the multimodal prior modes.
            space_carving_loss = compute_space_carving_loss(
                z_vals, sigma, depth_priors_mapped, M
            )
            
            # 6. Total Loss and Update
            total_loss = rendering_loss + space_carving_loss
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

def compute_space_carving_loss(z_vals, sigma, depth_priors, M):
    """
    Computes the space carving loss.
    
    Args:
        z_vals: Sample depths along rays (N_rays, N_samples).
        sigma: Volume density predictions (N_rays, N_samples).
        depth_priors: Multimodal depth estimates from prior (N_rays, M).
        M: Number of prior samples.
        
    Returns:
        Loss value encouraging 3D consistency with multimodal priors.
    """
    # Note: The exact mathematical formulation of the space carving loss
    # is not provided in the sources. The implementation follows the 
    # described behavior: supervising the full distribution of ray 
    # termination distances by decreasing probability density of all 
    # points in front of a sample to move it farther in depth.
    
    # Compute cumulative density in front of each prior mode
    # For each ray and each prior mode, calculate the accumulated 
    # probability mass of samples located at depths less than the mode.
    cumulative_density = compute_cumulative_density(z_vals, sigma, depth_priors)
    
    # Apply loss to penalize density in front of prior modes
    # This forces the NeRF to carve out space where density should be low
    # according to the multimodal prior.
    loss = torch.mean(cumulative_density)
    return loss

def compute_cumulative_density(z_vals, sigma, depth_priors):
    """Calculates accumulated density in front of each prior mode."""
    # z_vals: (N_rays, N_samples), depth_priors: (N_rays, M)
    # Expand dimensions for broadcasting: (N_rays, N_samples, 1) vs (N_rays, 1, M)
    in_front = z_vals[:, :, None] < depth_priors[:, None, :]
    # Compute weights for volume rendering (standard alpha compositing weights)
    weights = compute_rendering_weights(sigma)
    # Accumulate density in front of each prior mode
    cumulative = torch.sum(weights[:, :, None] * in_front.float(), dim=1)
    return cumulative

def compute_rendering_weights(sigma):
    """Computes standard volume rendering weights from density."""
    # Standard NeRF weight computation
    deltas = torch.diff(torch.cat([torch.zeros_like(sigma[:, :1]), sigma], dim=1), dim=1)
    alphas = 1.0 - torch.exp(-sigma * deltas)
    T = torch.cumprod(1.0 - alphas + 1e-10, dim=1)[:, :-1]
    weights = alphas * T
    return weights

def generate_rays(image_shape, pose):
    """Generates camera rays from image dimensions and pose."""
    # Standard ray generation from camera intrinsics and pose
    pass

def sample_z_vals(rays, near_plane, far_plane, N_samples):
    """Samples depths along rays using stratified sampling."""
    # Standard stratified sampling between near and far planes
    pass

def volume_rendering(rgb, sigma, z_vals, directions):
    """Renders RGB from density and color using volume rendering."""
    # Standard volume rendering equation
    pass

def mse_loss(rendered, target):
    """Computes mean squared error loss."""
    # Standard MSE computation
    pass

def map_priors_to_rays(depth_priors, rays):
    """Maps 2D depth priors to corresponding rays."""
    # Standard ray-to-pixel mapping
    pass

class Optimizer:
    """Minimal optimizer wrapper for gradient updates."""
    def __init__(self, parameters, lr):
        self.parameters = parameters
        self.lr = lr
    def zero_grad(self):
        for p in self.parameters:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()
    def step(self):
        with torch.no_grad():
            for p in self.parameters:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-self.lr)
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
Not suitable if a reliable depth prior is unavailable or if the scene is fully opaque and well-constrained by many views, where Vanilla NeRF might suffice [S1].

## Background
SCADE was introduced in the paper "SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates" [S1]. It addresses the underconstrained nature of NeRF reconstruction with few views by regularizing optimization with depth estimates [S1]. The key technical contribution is modeling multimodality in depth estimates to capture inherent ambiguities in monocular depth estimation and non-opaque surfaces [S1]. The ambiguity-aware prior is trained on the Taskonomy dataset using cIMLE to handle inconsistently labeled data [S1]. The method was evaluated on ScanNet and in-the-wild iPhoneX data [S1].

## Sources
[S1] SCADE: NeRFs from Space Carving with Ambiguity-Aware Depth Estimates, https://doi.org/10.1109/cvpr52729.2023.01585, fetched 2026-10-29
