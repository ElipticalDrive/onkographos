# iVR-GS Two-Stage Training

Also called: Base 3DGS + Editable Gaussian Optimization, Two-Stage Training for 3DGS

## Overview
iVR-GS Two-Stage Training is a training strategy for iVR-GS that decouples base geometry reconstruction from editable primitive optimization [S1]. Compared to one-stage training that optimizes all parameters from scratch, this method first establishes a base 3DGS model and then refines editable Gaussian primitives on top of it, accelerating convergence and reducing memory footprint while maintaining reconstruction quality [S1].

## How it works
**Inputs:** Not given in the sources [S1].
**Outputs:** Not given in the sources [S1].
**Data Structures:** Not given in the sources [S1].

**Steps:**
1. **Stage I: Base 3DGS Training** - Optimize a base 3DGS model to capture the basic scene geometry for 30,000 iterations [S1].
2. **Stage II: Editable Gaussian Optimization** - Optimize editable Gaussian primitives on the base 3DGS geometry for 10,000 iterations to enable scene editing [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ivr_gs_two_stage_training(initial_points, training_images, num_iter_stage1=30000, num_iter_stage2=10000):
    # Stage I: Train Base 3DGS
    # Initialize base Gaussians from initial points [G]
    base_gaussians = standard_gaussian_initialization(initial_points)
    for i in range(num_iter_stage1):
        # Sample a random camera pose and render
        image = standard_differentiable_rendering(base_gaussians, training_images[i % len(training_images)])
        # Compute loss (L1 + D-SSIM) [G]
        loss = standard_rendering_loss(image, training_images[i % len(training_images)].gt)
        # Backpropagate and update base gaussians
        base_gaussians.backward(loss)
        base_gaussians.step()

    # Stage II: Optimize Editable Gaussians
    # Initialize editable primitives based on base geometry [G]
    editable_gaussians = standard_editable_gaussian_initialization(base_gaussians)

    for i in range(num_iter_stage2):
        # Sample a random camera pose and render deformed scene
        # Note: Deformation parameters are optimized here
        image = standard_differentiable_rendering(editable_gaussians, training_images[i % len(training_images)])
        # Compute loss including deformation consistency [G]
        loss = standard_rendering_loss(image, training_images[i % len(training_images)].gt)
        # Backpropagate and update editable gaussians
        editable_gaussians.backward(loss)
        editable_gaussians.step()

    return base_gaussians, editable_gaussians
```

**Edge Cases and Pitfalls:**
- **Initialization:** Poor initialization in Stage II can lead to suboptimal deformation fields. Using the converged base model from Stage I is critical [S1].
- **Iteration Count:** The specified iteration counts (30k and 10k) are tuned for the reported datasets [S1].
- **Primitive Count:** One-stage training tends to use more primitives to achieve similar quality [S1].

## Subtopics

### [Stage II: Align 3DGS with Radiance Field](20015-stage-ii-align-3dgs-with-radiance-field.md)
This method is the second stage of the iVR-GS training pipeline, designed to minimize the discrepancy between the rendering of deformed 3D Gaussian Splatting (3DGS) and the rendering of the deformed radiance field defined by radial features. It distinguishes itself from standard 3DGS optimization by explicitly aligning the Gaussian splats with a ground-truth radiance field derived from an embedded deformation graph, rather than just matching pixel colors. Choose this stage when fine-tuning Gaussian configuration to faithfully capture field-wise deformation after base geometry is established.

## Operating characteristics
- **Time Complexity:** Two-stage training uses 40,000 total iterations (30k + 10k), which is comparable to one-stage training (40,000 iterations) [S1]. However, due to better initialization and separation of concerns, two-stage training reduces actual training time by over 2× compared to one-stage training [S1].
- **Memory Complexity:** Two-stage training uses fewer primitives to represent the scene, resulting in smaller file sizes (e.g., 8.8 MB vs 16.7 MB for VolVis scene in one source example) [S1].
- **Quality:** Maintains similar reconstruction quality (PSNR, LPIPS) to one-stage training [S1].
- **Strengths:** Faster optimization, smaller model size, better stability.
- **Limitations:** Requires two distinct training phases, potentially increasing implementation complexity.

## Background
The iVR-GS method was introduced in "iVR-GS: Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting" [S1]. The two-stage training strategy was proposed to address the inefficiencies of optimizing editable Gaussian primitives from scratch, leveraging the established geometry of a base 3DGS model to accelerate convergence and reduce resource usage [S1].

## Sources
[S1] iVR-GS: Inverse Volume Rendering for Explorable Visualization via Editable 3D Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3567121, fetched 2026-10-26
