# 3D Gaussian Splatting Optimization

Also called: 3DGS Training Procedure

## Overview
3D Gaussian Splatting Optimization is the training procedure that converts a sparse, random initialization of 3D Gaussians into a high-fidelity radiance field representation by minimizing the difference between rendered images and ground-truth inputs [S1, unofficial]. It distinguishes itself from implicit neural field methods (e.g., NeRF) and other explicit point-based methods by using differentiable rasterization of anisotropic Gaussians with view-dependent spherical harmonics, achieving state-of-the-art quality in minutes rather than hours [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of $N$ input images with known camera poses and intrinsics [G].
*   For synthetic bounded scenes: a bounding volume enclosing the scene bounds [S1, unofficial].
*   For real-world scenes: the image set and poses (often from SfM) [S1, unofficial].

**Outputs:**
*   A set of $K$ 3D Gaussians, each defined by:
    *   Mean position $\mu \in \mathbb{R}^3$ [G].
    *   Covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ (parameterized as a rotation matrix $R \in SO(3)$ and a scaling vector $s \in \mathbb{R}^3$) [G].
    *   Opacity $\alpha \in [0, 1]$ [G].
    *   Spherical Harmonics (SH) coefficients $c_{l,m}$ for $l=0..3, m=-l..l$ (total 48 coefficients per Gaussian for full SH) [G].

### Data Structures
The implementation uses Python/PyTorch with custom CUDA kernels [S1, unofficial].
*   **Gaussian Attributes:** Stored in contiguous PyTorch tensors [G].
    *   `means`: $(K, 3)$ float32.
    *   `scales`: $(K, 3)$ float32.
    *   `rotations`: $(K, 4)$ float32 (quaternions, normalized) [G].
    *   `opacities`: $(K, 1)$ float32.
    *   `sh_coeffs`: $(K, 48)$ float32 (or fewer during warm-up) [G].
*   **Sorting:** Radix sort implemented via NVIDIA CUB routines [S1, unofficial].
*   **Rasterization:** Custom CUDA kernels extending Kopanas et al. [2021] [S1, unofficial].

### Optimization Steps

1.  **Initialization:**
    *   **Synthetic Bounded Scenes:** Initialize $K_{init} = 100,000$ Gaussians uniformly at random within the bounding volume [S1, unofficial].
    *   **Real-World Scenes:** Initialize from Structure-from-Motion (SfM) points or a sparse cloud [S1, unofficial].

2.  **Warm-up Phase (Resolution & SH):**
    *   Start optimization at $1/4$ of the target image resolution [S1, unofficial].
    *   Optimize **only** the zero-order SH coefficients (diffuse color) initially [S1, unofficial]. This prevents incorrect diffuse color values caused by missing angular information in captures (e.g., corners or inside-out captures) [S1, unofficial].
    *   Upsample resolution to $1/2$ target after 250 iterations [S1, unofficial].
    *   Upsample resolution to full target after 500 iterations [S1, unofficial].

3.  **SH Band Introduction:**
    *   Introduce one new band of SH coefficients every 1,000 iterations [S1, unofficial].
    *   Continue until all 4 bands are represented [S1, unofficial].
    *   Once a band is introduced, its coefficients are optimized alongside lower bands [G].

4.  **Densification (Cloning and Splitting):**
    *   **Cloning:** Small Gaussians with high gradient magnitude are cloned to improve convergence for thin structures [S1, unofficial].
    *   **Splitting:** Large Gaussians are split to reconstruct background and complex geometry [S1, unofficial].

5.  **Pruning:**
    *   Gaussians are automatically pruned to reduce the initial 100K count to 6–10K meaningful Gaussians early in training [S1, unofficial].

6.  **Gradient Computation:**
    *   Compute gradients for **all** visible Gaussians, not just the front-most $N$ points [S1, unofficial]. Limiting gradients to front-most points (e.g., $N=10$) causes unstable optimization and severe quality degradation (e.g., 11dB PSNR drop in the Truck scene) [S1, unofficial].

7.  **Parameter Update:**
    *   Use an optimizer (typically Adam) to update means, scales, rotations, opacities, and SH coefficients [G].
    *   The covariance matrix $\Sigma$ is optimized via its parameterization ($R, s$) to maintain anisotropy, which significantly improves surface alignment compared to isotropic radius optimization [S1, unofficial].

8.  **Iteration:**
    *   Repeat steps 2–7 for a total of 30,000 iterations for synthetic scenes [S1, unofficial].
    *   For real-world scenes, training time varies (e.g., ~7 minutes for Tanks & Temples, ~35-45 minutes for Mip-NeRF360 on single GPU) [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import torch
import torch.nn.functional as F

def train_3dgs(images, cameras, num_iterations=30000):
    # 1. Initialization
    # For synthetic bounded scenes:
    gaussians_means = torch.randn(100000, 3) * 10.0  # Uniform random in bounding volume [S1, unofficial]
    gaussians_scales = torch.rand(100000, 3) * 0.5
    gaussians_rots = F.normalize(torch.randn(100000, 4), dim=1)  # Quaternions [G]
    gaussians_opacities = torch.ones(100000, 1) * 0.1
    gaussians_sh_coeffs = torch.zeros(100000, 48)  # Only band 0 active initially [S1, unofficial]
    
    optimizer = torch.optim.Adam([
        {'params': gaussians_means, 'lr': 0.0001},
        {'params': gaussians_scales, 'lr': 0.005},
        {'params': gaussians_rots, 'lr': 0.001},
        {'params': gaussians_opacities, 'lr': 0.05},
        {'params': gaussians_sh_coeffs, 'lr': 0.0025}
    ], lr=0.0)  # Standard Adam optimizer [G]
    
    # 2. Warm-up and SH Management
    active_sh_bands = 1  # Start with band 0 only
    current_resolution_factor = 0.25  # 4x smaller [S1, unofficial]
    
    for iteration in range(1, num_iterations + 1):
        
        # Update resolution
        if iteration == 250:
            current_resolution_factor = 0.5
        elif iteration == 500:
            current_resolution_factor = 1.0
            
        # Update SH bands: introduce one band every 1000 iterations until 4 bands [S1, unofficial]
        if iteration % 1000 == 0 and active_sh_bands < 4:
            active_sh_bands += 1
            # Enable optimization for the new SH band coefficients [G]
            
        # 3. Forward Pass (Rasterization)
        # Render image at current resolution using custom CUDA kernel [S1, unofficial]
        rendered_image = rasterize(gaussians_means, gaussians_scales, gaussians_rots, 
                                   gaussians_opacities, gaussians_sh_coeffs, 
                                   cameras, resolution_factor=current_resolution_factor)
        
        # 4. Loss Computation
        # Compute loss between rendered_image and ground_truth_image [G]
        loss = compute_loss(rendered_image, ground_truth_image)
        
        # 5. Backward Pass
        # Compute gradients for all visible Gaussians [S1, unofficial]
        loss.backward()
        
        # 6. Densification (Cloning/Splitting)
        # Periodically clone small high-gradient Gaussians and split large Gaussians [S1, unofficial]
        if iteration % 100 == 0:  # Standard densification interval [G]
            gaussians_means, gaussians_scales, gaussians_rots, gaussians_opacities, gaussians_sh_coeffs = densify(
                gaussians_means, gaussians_scales, gaussians_rots, gaussians_opacities, gaussians_sh_coeffs, optimizer
            )
            
        # 7. Pruning
        # Remove low-opacity Gaussians [G]
        opacity_threshold = 0.005
        mask = gaussians_opacities.flatten() > opacity_threshold
        gaussians_means = gaussians_means[mask]
        gaussians_scales = gaussians_scales[mask]
        gaussians_rots = gaussians_rots[mask]
        gaussians_opacities = gaussians_opacities[mask]
        gaussians_sh_coeffs = gaussians_sh_coeffs[mask]
        
        # 8. Update Parameters
        optimizer.step()
        optimizer.zero_grad()
        
    return gaussians_means, gaussians_scales, gaussians_rots, gaussians_opacities, gaussians_sh_coeffs

def rasterize(means, scales, rots, opacities, sh_coeffs, cameras, resolution_factor):
    # Custom CUDA kernel extending Kopanas et al. [2021] [S1, unofficial]
    # Projects 3D Gaussians to 2D, sorts by depth using Radix sort [S1, unofficial],
    # and alpha-blends splats to produce image. Returns rendered image tensor.
    pass

def compute_loss(rendered, target):
    # Standard L1 + SSIM loss [G]
    return F.l1_loss(rendered, target) + 0.2 * (1 - SSIM(rendered, target))

def densify(means, scales, rots, opacities, sh_coeffs, optimizer):
    # Clone small Gaussians with high gradient magnitude [S1, unofficial]
    # Split large Gaussians to reconstruct background [S1, unofficial]
    # Returns updated tensors and optimizer state [G]
    pass
```

### Edge Cases and Pitfalls
*   **Missing Angular Information:** In captures with missing views (e.g., corners), optimizing all SH bands initially leads to incorrect diffuse colors [S1, unofficial].
*   **Gradient Limiting:** Limiting gradient computation to the front-most $N$ Gaussians (e.g., $N=10$) causes unstable optimization and severe quality degradation (11dB PSNR drop) [S1, unofficial].
*   **Popping Artifacts:** Large Gaussians can cause popping artifacts due to trivial rejection via guard bands in the rasterizer and depth order switches [S1, unofficial].

## Operating characteristics

### Time and Memory Complexity
*   **Training Time:**
    *   Synthetic NeRF scenes: ~35-45 minutes on a single A6000 GPU [S1, unofficial].
    *   Mip-NeRF360 scenes: ~48 hours on a single GPU (equivalent to 12 hours on a 4-GPU A100 node) [S1, unofficial].
    *   Tanks & Temples: ~7 minutes on a single A6000 GPU [S1, unofficial].
*   **Rendering Time:**
    *   Synthetic scenes: 180-300 FPS on A6000 GPU [S1, unofficial].
    *   Mip-NeRF360: 10 seconds per frame on A6000 GPU [S1, unofficial].
*   **Model Size:**
    *   Synthetic scenes after 30K iterations: 200-500K Gaussians per scene [S1, unofficial].
    *   Compactness: Uses ~1/4 the point count of Zhang et al. [2022] with 3.8 MB model size vs 9 MB [S1, unofficial].

### Strengths and Limitations
*   **Strengths:**
    *   Fast training compared to neural radiance fields (e.g., Mip-NeRF360 takes 48 hours vs 35-45 minutes) [S1, unofficial].
    *   High rendering speed (real-time for synthetic scenes) [S1, unofficial].
    *   Anisotropic covariance improves surface alignment and quality [S1, unofficial].
    *   SH coefficients compensate for view-dependent effects [S1, unofficial].
*   **Limitations:**
    *   Artifacts in poorly observed regions manifest as elongated or splotchy Gaussians [S1, unofficial].
    *   Popping artifacts from large Gaussians [S1, unofficial].
    *   Elongated or "splotchy" Gaussians in complex geometry [S1, unofficial].

### When to Use
*   Use for real-time rendering of static scenes where training time is a constraint [S1, unofficial].
*   Use when high fidelity is required with minimal training time compared to neural fields [S1, unofficial].
*   Not recommended for scenes with extreme view-dependent effects if SH bands are not fully utilized or if capture is severely incomplete [S1, unofficial].

## Background

### Origin
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1, unofficial]. The method builds on differentiable rendering techniques, extending the rasterization kernels from Kopanas et al. [2021] and using Radix sort from Merrill and Grimshaw [2010] [S1, unofficial].

### History and Development
The method was evaluated on 13 real scenes (Mip-NeRF360, Tanks&Temples, Hedman et al.) and synthetic Blender dataset [S1, unofficial]. It achieved state-of-the-art quality comparable to Mip-NeRF360 but with significantly faster training times [S1, unofficial]. The method uses anisotropic Gaussians, which are more compact than previous point-based models [S1, unofficial].

### Usage
The method is used for real-time radiance field rendering, enabling interactive viewing via the SIBR viewer [S1, unofficial]. It is particularly effective for synthetic bounded scenes and real-world captures with sufficient angular coverage [S1, unofficial].

## Sources

[S1] 3D Gaussian Splatting for Real-Time Radiance Field Rendering [pdf], https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_low.pdf, fetched 2026-10-26 (unofficial)
