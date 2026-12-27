# Plenoxels Optimization Configuration

Also called: Plenoxels optimizer settings, RMSProp vs SGD for Plenoxels

## Overview
This method defines the hyperparameter configuration and training protocol for optimizing the voxel opacity ($\sigma$) and spherical harmonic (SH) coefficients in Plenoxels [S1]. It solves the problem of selecting appropriate gradient-based optimizers and learning rate schedules to maximize reconstruction quality (PSNR, SSIM) while maintaining robustness [S1]. It sets itself apart from sibling methods like [Coarse-to-Fine Optimization with Pruning](1153-coarse-to-fine-optimization-with-pruning.md) by focusing on the specific numerical stability of optimizing explicit grid parameters without hierarchical pruning during the initial phase, and differs from [HDR-Plenoxels](12123-hdr-plenoxels.md) by targeting standard dynamic range scenes [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** A set of multi-view images, camera poses, and a fixed-resolution 3D voxel grid (typically $256^3$) initialized with opacity and SH coefficients [S1].
- **Outputs:** Optimized voxel opacity values ($\sigma$) and SH coefficients for each voxel [S1].

**Data Structures:**
- **Voxel Grid:** A 3D array where each voxel stores:
  - Opacity ($\sigma$): A scalar value, typically initialized to a small positive constant or derived from space carving [S1][S2, unofficial].
  - SH Coefficients: A vector of coefficients representing view-dependent color. The degree of SH is typically set to 3 or 9 depending on the variant [S1][S2, unofficial]. For standard Plenoxels, degree 3 is common, but degree 9 is used in specific implementations like `main_carve_sph.py` [S2, unofficial].

**Parameters:**
- **Optimizer:** RMSProp is preferred over SGD [S1].
- **Learning Rate Schedule:**
  - **Best Practice:** Delayed learning rate schedule for opacity ($\sigma$) and constant learning rate for SH coefficients [S1].
  - **Alternative:** Constant learning rate for both $\sigma$ and SH [S1].
- **Resolution:** $256^3$ is the standard resolution for reported benchmarks [S1].

**Numbered Steps:**
1. **Initialization:** Initialize the voxel grid with opacity $\sigma$ and SH coefficients. Opacity can be initialized via space carving or a constant value [S1][S2, unofficial].
2. **Optimizer Selection:** Select RMSProp as the optimizer for both $\sigma$ and SH coefficients to achieve optimal performance [S1].
3. **Learning Rate Configuration:**
   - Set a constant learning rate for SH coefficients.
   - Set a delayed learning rate schedule for $\sigma$ (opacity). This involves starting with a lower learning rate or zero gradient updates for $\sigma$ initially, then increasing it [S1].
4. **Training Loop:**
   - Sample rays through the voxel grid.
   - Render colors using trilinear interpolation of SH coefficients and volume rendering accumulation using opacity [S1].
   - Compute loss (e.g., L1 or MSE) between rendered and ground truth images.
   - Update $\sigma$ and SH coefficients using the configured optimizer and learning rates [S1].
5. **Regularization (Optional):** Apply TV loss or sparsity loss if specified by the variant (e.g., [Plenoxels Training](5979-plenoxels-training.md)) [S1].

**Formulas:**
- **Rendering:** The color $C(r)$ along a ray $r$ is computed as:
  $$ C(r) = \sum_{i=1}^{N} T_i \left( 1 - e^{-\sigma_i \delta_i} \right) c_i $$
  where $T_i = e^{-\sum_{j=1}^{i-1} \sigma_j \delta_j}$ is the accumulated transmittance, $\sigma_i$ is the opacity, $\delta_i$ is the step size, and $c_i$ is the color computed from SH coefficients at the sample point [S1].
- **SH Evaluation:** The color $c_i$ is evaluated using spherical harmonics of degree $L$:
  $$ c_i = \sum_{l=0}^{L} \sum_{m=-l}^{l} a_{lm} Y_{lm}(\omega) $$
  where $a_{lm}$ are the SH coefficients, $Y_{lm}$ are the spherical harmonic basis functions, and $\omega$ is the viewing direction [S1][S2, unofficial].

**Edge Cases and Pitfalls:**
- **Optimizer Choice:** Using SGD for both $\sigma$ and SH results in significantly lower quality (PSNR 29.35 vs 30.57 with RMSProp) [S1].
- **Learning Rate Schedule:** Using a constant schedule for both $\sigma$ and SH yields lower quality (PSNR 30.13) compared to the delayed schedule for $\sigma$ (PSNR 30.57) [S1].
- **Precision:** Ensure that the SH coefficients are updated with a stable optimizer like RMSProp to handle the varying magnitudes of SH basis functions [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_plenoxels(voxel_grid, images, poses, num_iterations=1000):
    # Initialize optimizer with RMSProp
    optimizer = RMSProp(params=[voxel_grid.sigma, voxel_grid.sh_coeffs], lr=0.001)
    
    # Configure learning rate schedules
    # SH coefficients use constant learning rate
    # Opacity uses delayed learning rate schedule
    lr_scheduler_sigma = DelayedLRSchedule(base_lr=0.001, delay_steps=500)
    lr_scheduler_sh = ConstantLR(base_lr=0.001)
    
    for iteration in range(num_iterations):
        # Sample a random image and pose
        image, pose = sample_random_view(images, poses)
        
        # Render the view
        rendered_image = render_plenoxel(voxel_grid, pose)
        
        # Compute loss
        loss = compute_loss(rendered_image, image)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Compute gradients
        loss.backward()
        
        # Update learning rates
        current_lr_sigma = lr_scheduler_sigma.get_lr(iteration)
        current_lr_sh = lr_scheduler_sh.get_lr(iteration)
        
        # Apply gradients with specific learning rates
        # Note: In practice, this might require custom optimizer logic or separate parameter groups
        optimizer.step(lr_sigma=current_lr_sigma, lr_sh=current_lr_sh)
        
        # Optional: Apply regularization (e.g., TV loss)
        # apply_regularization(voxel_grid)
        
    return voxel_grid
```

## Subtopics

### Space Carving and Opaque Voxels Optimization with Spherical Harmonics
A technique composed of two steps: space carving and opaque voxels optimization, used to generate neural radiance fields based on plenoxels [S2, unofficial]. It differs from standard Plenoxels optimization by explicitly using space carving to initialize the voxel grid and employing spherical harmonics of degree 9 for shading [S2, unofficial]. It is chosen when high-frequency shading details are required and computational resources allow for degree 9 SH evaluation [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- **Time:** The optimization process is robust to variations in optimizer and learning rate schedule [S1]. Running the implementation `main_carve_sph.py` takes approximately 4 minutes on a single GPU for the space carving and opaque voxels optimization variant [S2, unofficial].
- **Memory:** Memory usage is dominated by the voxel grid storage. For a $256^3$ grid with degree 3 SH, memory is proportional to $256^3 \times (1 + 16)$ floats [S1]. Degree 9 SH increases this significantly [S2, unofficial].

**Measured Performance:**
- On 8 synthetic NeRF scenes at $256^3$ resolution:
  - RMSProp for both SH and $\sigma$ with delayed schedule for $\sigma$: PSNR 30.57, SSIM 0.950, LPIPS 0.065 [S1].
  - RMSProp for both SH and $\sigma$ with constant schedule for both: PSNR 30.58, SSIM 0.950, LPIPS 0.066 [S1].
  - RMSProp for SH, SGD for $\sigma$: PSNR 30.20, SSIM 0.946, LPIPS 0.072 [S1].
  - SGD for SH, RMSProp for $\sigma$: PSNR 29.82, SSIM 0.940, LPIPS 0.076 [S1].
  - SGD for both SH and $\sigma$: PSNR 29.35, SSIM 0.932, LPIPS 0.087 [S1] [S1].

**Scaling:**
- The method is robust to variations in learning rate schedule and optimizer, but RMSProp with delayed schedule for $\sigma$ yields the best results [S1].

**Strengths and Limitations:**
- **Strengths:** High reconstruction quality with RMSProp; robust to hyperparameter variations [S1].
- **Limitations:** SGD performs significantly worse [S1]. Degree 9 SH increases computational cost [S2, unofficial].

**When to Use:**
- Use RMSProp with delayed learning rate for $\sigma$ and constant for SH for best quality [S1].
- Use degree 9 SH when high-frequency shading is critical and computational resources permit [S2, unofficial].

**When Not to Use:**
- Avoid SGD if high quality is required [S1].
- Avoid degree 9 SH if computational resources are limited [S2, unofficial].

## Background
The optimization configuration for Plenoxels was introduced in the original Plenoxels paper [S1]. It addresses the need for efficient optimization of explicit voxel-based radiance fields without neural networks [S1]. The method builds on the assumption that voxel opacity and SH coefficients can be optimized directly using gradient-based methods [S1]. The space carving variant was explored in earlier works on radiance fields [S2, unofficial].

## Sources
[S1] Plenoxels: Radiance Fields without Neural Networks, https://doi.org/10.1109/cvpr52688.2022.00542, fetched 2026-10-26
[S2] nissmar/Radiance-Fields, https://github.com/nissmar/Radiance-Fields, fetched 2026-10-27 (unofficial)
