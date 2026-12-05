# 3D Gaussian Splatting Optimization

Also called: 3DGS Training Procedure

## Overview
3D Gaussian Splatting Optimization is the training procedure that converts a sparse, random initialization of 3D Gaussians into a high-fidelity radiance field representation by minimizing the difference between rendered images and ground-truth inputs [S1, unofficial]. It distinguishes itself from implicit neural field methods (e.g., NeRF) and other explicit point-based methods by using differentiable rasterization of anisotropic Gaussians with view-dependent spherical harmonics, achieving state-of-the-art quality in minutes rather than hours [S1, unofficial].

## How it works

### Inputs and Outputs
**Inputs:**
*   A set of $N$ input images with known camera poses and intrinsics.
*   For synthetic bounded scenes: a bounding volume enclosing the scene.
*   For real-world scenes: the image set and poses (often from SfM).

**Outputs:**
*   A set of $K$ 3D Gaussians, each defined by:
    *   Mean position $\mu \in \mathbb{R}^3$.
    *   Covariance matrix $\Sigma \in \mathbb{R}^{3 \times 3}$ (parameterized as a rotation matrix $R \in SO(3)$ and a scaling vector $s \in \mathbb{R}^3$).
    *   Opacity $\alpha \in [0, 1]$.
    *   Spherical Harmonics (SH) coefficients $c_{l,m}$ for $l=0..3, m=-l..l$ (total 48 coefficients per Gaussian for full SH).

### Data Structures
The implementation uses Python/PyTorch with custom CUDA kernels [S1, unofficial].
*   **Gaussian Attributes:** Stored in contiguous arrays or PyTorch tensors.
    *   `means`: $(K, 3)$ float32.
    *   `scales`: $(K, 3)$ float32.
    *   `rotations`: $(K, 4)$ float32 (quaternions, normalized).
    *   `opacities`: $(K, 1)$ float32.
    *   `sh_coeffs`: $(K, 48)$ float32 (or fewer during warm-up).
*   **Sorting:** Radix sort implemented via NVIDIA CUB routines [S1, unofficial].
*   **Rasterization:** Custom CUDA kernels extending Kopanas et al. [2021] [S1, unofficial].

### Optimization Steps

1.  **Initialization:**
    *   **Synthetic Bounded Scenes:** Initialize $K_{init} = 100,000$ Gaussians uniformly at random within the bounding volume [S1, unofficial].
    *   **Real-World Scenes:** Initialize from Structure-from-Motion (SfM) points or a sparse cloud [S1, unofficial]. (Note: The specific initialization count for real-world scenes is not explicitly stated in the provided notes, but synthetic uses 100K).

2.  **Warm-up Phase (Resolution & SH):**
    *   Start optimization at $1/4$ of the target image resolution [S1, unofficial].
    *   Optimize **only** the zero-order SH coefficients (diffuse color) initially [S1, unofficial]. This prevents incorrect diffuse color values caused by missing angular information in captures (e.g., corners or inside-out captures) [S1, unofficial].
    *   Upsample resolution to $1/2$ target after 250 iterations [S1, unofficial].
    *   Upsample resolution to full target after 500 iterations [S1, unofficial].

3.  **SH Band Introduction:**
    *   Introduce one new band of SH coefficients every 1,000 iterations [S1, unofficial].
    *   Continue until all 4 bands are represented [S1, unofficial].
    *   Once a band is introduced, its coefficients are optimized alongside lower bands.

4.  **Densification (Cloning and Splitting):**
    *   **Cloning:** Small Gaussians with high gradient magnitude are cloned to improve convergence for thin structures [S1, unofficial].
    *   **Splitting:** Large Gaussians are split to reconstruct background and complex geometry [S1, unofficial].
    *   (Note: Specific thresholds for cloning/splitting are not detailed in the provided notes, but the strategy is essential for convergence) [S1, unofficial].

5.  **Pruning:**
    *   Gaussians with low opacity are pruned to remove noise and "floaters" [S1, unofficial].
    *   In synthetic scenes, the initial 100K Gaussians are automatically pruned to 6–10K meaningful Gaussians early in training [S1, unofficial].

6.  **Gradient Computation:**
    *   Compute gradients for **all** visible Gaussians, not just the front-most $N$ points [S1, unofficial]. Limiting gradients to front-most points (e.g., $N=10$) causes unstable optimization and severe quality degradation (e.g., 11dB PSNR drop in the Truck scene) [S1, unofficial].

7.  **Parameter Update:**
    *   Use an optimizer (typically Adam) to update means, scales, rotations, opacities, and SH coefficients [S1, unofficial].
    *   The covariance matrix $\Sigma$ is optimized via its parameterization ($R, s$) to maintain anisotropy, which significantly improves surface alignment compared to isotropic radius optimization [S1, unofficial].

8.  **Iteration:**
    *   Repeat steps 2–7 for a total of 30,000 iterations for synthetic scenes [S1, unofficial].
    *   For real-world scenes, training time varies (e.g., ~7 minutes for Tanks & Temples, ~35-45 minutes for Mip-NeRF360 on single GPU) [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_3dgs(images, cameras, num_iterations=30000):
    # 1. Initialization
    # For synthetic bounded scenes:
    gaussians = initialize_random_gaussians(count=100000, bounds=scene_bounds)
    
    # For real-world scenes, initialize from SfM points (implementation detail not fully specified in notes)
    # gaussians = initialize_from_sfm(sfm_points)

    # 2. Warm-up and SH Management
    current_sh_bands = 0  # Start with 0 bands (only zero-order)
    current_resolution_factor = 0.25  # 4x smaller
    
    for iteration in range(1, num_iterations + 1):
        
        # Update resolution
        if iteration == 250:
            current_resolution_factor = 0.5
        elif iteration == 500:
            current_resolution_factor = 1.0
            
        # Update SH bands
        if iteration % 1000 == 0 and current_sh_bands < 4:
            current_sh_bands += 1
            # Enable optimization for the new SH band coefficients
            enable_sh_band(current_sh_bands)
            
        # 3. Forward Pass (Rasterization)
        # Render image at current resolution
        rendered_image = rasterize(gaussians, cameras, resolution_factor=current_resolution_factor)
        
        # 4. Loss Computation
        # Compute loss between rendered_image and ground_truth_image
        # Loss typically includes L1 and SSIM components (see Loss Function Design)
        loss = compute_loss(rendered_image, ground_truth_image)
        
        # 5. Backward Pass
        # Compute gradients for all visible Gaussians
        # Do NOT limit to front-most N points
        gradients = compute_gradients(loss, gaussians)
        
        # 6. Densification (Cloning/Splitting)
        # Periodically clone small high-gradient Gaussians
        # Periodically split large Gaussians
        if iteration % densification_interval == 0:
            gaussians = densify(gaussians, gradients)
            
        # 7. Pruning
        # Remove low-opacity Gaussians
        gaussians = prune(gaussians, opacity_threshold)
        
        # 8. Update Parameters
        optimizer.step(gaussians, gradients)
        
    return gaussians
```

### Edge Cases and Pitfalls
*   **Missing Angular Information:** In captures with missing views (e.g., corners), optimizing all SH bands initially leads to incorrect diffuse colors. Mitigation: Optimize only zero-order SH first [S1, unofficial].
*   **Gradient Limiting:** Limiting gradient computation to the front-most $N$ Gaussians (e.g., $N=10$) causes unstable optimization and severe quality degradation (11dB PSNR drop) [S1, unofficial].
*   **Popping Artifacts:** Large Gaussians can cause popping artifacts due to trivial rejection via guard bands in the rasterizer and depth order switches. Mitigation: More principled culling approaches may help, but are not part of the standard method [S1, unofficial].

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
    *   Artifacts in poorly observed regions (e.g., background floaters) [S1, unofficial].
    *   Popping artifacts from large Gaussians [S1, unofficial].
    *   Elongated or "splotchy" Gaussians in complex geometry [S1, unofficial].

### When to Use
*   Use for real-time rendering of static scenes where training time is a constraint.
*   Use when high fidelity is required with minimal training time compared to neural fields.
*   Not recommended for scenes with extreme view-dependent effects if SH bands are not fully utilized or if capture is severely incomplete.

## Background

### Origin
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1, unofficial]. The method builds on differentiable rendering techniques, extending the rasterization kernels from Kopanas et al. [2021] and using Radix sort from Merrill and Grimshaw [2010] [S1, unofficial].

### History and Development
The method was evaluated on 13 real scenes (Mip-NeRF360, Tanks&Temples, Hedman et al.) and synthetic Blender dataset [S1, unofficial]. It achieved state-of-the-art quality comparable to Mip-NeRF360 but with significantly faster training times [S1, unofficial]. The method uses anisotropic Gaussians, which are more compact than previous point-based models [S1, unofficial].

### Usage
The method is used for real-time radiance field rendering, enabling interactive viewing via the SIBR viewer [S1, unofficial]. It is particularly effective for synthetic bounded scenes and real-world captures with sufficient angular coverage.

## Sources

[S1] 3D Gaussian Splatting for Real-Time Radiance Field Rendering [pdf], https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/3d_gaussian_splatting_low.pdf, fetched 2026-10-26 (unofficial)
