# Coarse-to-Fine Model Initialization

Also called: Coarse-to-Fine Initialization, Progressive Scale Training

## Overview
Coarse-to-Fine Model Initialization is a training protocol that initializes a high-resolution neural radiance field (or deformable voxel grid) using the optimized parameters from a lower-resolution counterpart [S1]. It solves the problem of complex loss landscapes and sparse initialization errors that occur when training directly at high resolution by establishing a coherent global structure before fitting high-frequency features [S1, S2]. It differs from standard full-resolution training by deferring the fitting of fine features until the global geometry is established [S1], and differs from simple two-stage pipelines by potentially using continuous or multi-stage resolution scaling rather than a single abrupt switch [S1].

## How it works
**Inputs:**
1. A trained coarse model consisting of:
    * A deformation feature grid (voxel grid) optimized at resolution $R_{coarse}$ [S1].
    * A deformation MLP with weights $W_{deform}^{coarse}$ [S1].
2. Target fine model architecture:
    * A deformation feature grid at resolution $R_{fine}$ (where $R_{fine} > R_{coarse}$) [S1].
    * A deformation MLP with identical architecture to the coarse model [S1].

**Outputs:**
1. Initialized fine model parameters ready for high-resolution optimization [S1].

**Data Structures:**
* **Deformation Feature Grid:** A 3D tensor of shape $(D, H, W, C)$, where $D, H, W$ are spatial dimensions and $C$ is the feature dimension. Values are typically stored as 32-bit floats [G].
* **Deformation MLP:** A Multi-Layer Perceptron. For example, 4 fully connected layers with width 64, ReLU activations, input dimensions of position, time, and feature set to 33, 11, and 44 respectively [S1].

**Steps:**
1. **Grid Interpolation:** Initialize the fine model's deformation feature grid by interpolating the optimized coarse model's feature grid [S1].
    * If $R_{fine} = 2 \times R_{coarse}$, use trilinear interpolation or nearest-neighbor upscaling to map coarse grid values to the finer grid [G].
    * This initialization can result in higher performance and shorten the training time [S1].
2. **Weight Transfer:** Copy the trained weights $W_{deform}^{coarse}$ from the coarse deformation MLP to the fine deformation MLP [S1].
    * This is valid because the MLP architecture (layer count, width, activation functions) remains identical between coarse and fine models [S1].
3. **Progressive Scale Training (Optional/Variant):** Instead of a single jump, apply progressive scale training [S1].
    * Start optimization at $R_{coarse}$ [S1].
    * After a fixed number of iterations, double the voxel resolution ($R_{next} = 2 \times R_{current}$) [S1].
    * Re-initialize the new grid levels using interpolation from the previous resolution [S1].
    * Continue optimization at the new resolution [S1].

**Formulas:**
Trilinear interpolation maps a coarse grid $V_{src}$ to a fine grid $V_{dst}$ at coordinates $(d, h, w)$:
$$V_{dst}(d,h,w) = \sum_{i=0}^1 \sum_{j=0}^1 \sum_{k=0}^1 w_i w_j w_k V_{src}(d_i, h_j, w_k)$$
where $d_0 = \lfloor d/s_d \rfloor$, $d_1 = \min(d_0+1, D-1)$, $s_d = D_{src}/D_{dst}$, and $w_i$ is $(1-s_d)$ or $s_d$ based on the fractional offset [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def trilinear_upsample(grid, target_shape):
    """Upsamples a 3D grid (D, H, W, C) to target_shape using trilinear interpolation [G]."""
    src_d, src_h, src_w, c = grid.shape
    dst_d, dst_h, dst_w = target_shape
    scale_d, scale_h, scale_w = dst_d / src_d, dst_h / src_h, dst_w / src_w
    upsampled = np.zeros((dst_d, dst_h, dst_w, c))
    for d in range(dst_d):
        for h in range(dst_h):
            for w in range(dst_w):
                src_d_f = d / scale_d
                src_h_f = h / scale_h
                src_w_f = w / scale_w
                d0, h0, w0 = int(np.floor(src_d_f)), int(np.floor(src_h_f)), int(np.floor(src_w_f))
                d1, h1, w1 = min(d0 + 1, src_d - 1), min(h0 + 1, src_h - 1), min(w0 + 1, src_w - 1)
                sd, sh, sw = src_d_f - d0, src_h_f - h0, src_w_f - w0
                upsampled[d, h, w, :] = (
                    (1 - sd) * (1 - sh) * (1 - sw) * grid[d0, h0, w0, :] +
                    (1 - sd) * (1 - sh) * sw * grid[d0, h0, w1, :] +
                    (1 - sd) * sh * (1 - sw) * grid[d0, h1, w0, :] +
                    (1 - sd) * sh * sw * grid[d0, h1, w1, :] +
                    sd * (1 - sh) * (1 - sw) * grid[d1, h0, w0, :] +
                    sd * (1 - sh) * sw * grid[d1, h0, w1, :] +
                    sd * sh * (1 - sw) * grid[d1, h1, w0, :] +
                    sd * sh * sw * grid[d1, h1, w1, :]
                )
    return upsampled

def initialize_fine_model(coarse_model, target_resolution):
    """Initializes a fine-resolution model using a trained coarse model [S1]."""
    fine_grid = trilinear_upsample(coarse_model.coarse_grid, target_resolution)
    fine_mlp_weights = [w.copy() for w in coarse_model.coarse_mlp_weights]
    return {'grid': fine_grid, 'mlp_weights': fine_mlp_weights, 'resolution': target_resolution}

def progressive_scale_training(model, max_resolution, step_iterations=10000):
    """Doubles voxel resolution every step_iterations and re-initializes via interpolation [S1]."""
    current_res = model['resolution']
    while current_res < max_resolution:
        new_res = tuple(2 * d for d in current_res)
        model['grid'] = trilinear_upsample(model['grid'], new_res)
        model['resolution'] = new_res
        # Optimization loop continues for step_iterations [S1]
        current_res = new_res
```

**Parameters:**
* **Interpolation Method:** Trilinear or nearest-neighbor. Not given in the sources. [G]
* **Step Iterations:** Number of iterations before doubling resolution. Not given in the sources. [G]
* **MLP Width:** 64 for deformation module, 128 for color module [S1].

**Edge Cases and Pitfalls:**
* Precision loss may occur when interpolating sparse voxel grids if the coarse model contains many empty cells. [G]

## Subtopics

### [Progressive Coarse-to-Fine Training Strategy](8900-progressive-coarse-to-fine-training-strategy.md)
Progressive Coarse-to-Fine Training is a strategy that gradually introduces finer levels of detail during optimization to ensure stable convergence and prevent overfitting [G]. It solves the problem of complex loss landscapes and sparse initialization errors that occur when training directly at high resolution by establishing a coherent global structure before fitting high-frequency features [G]. It differs from standard full-resolution training by deferring the fitting of fine features until the global geometry is established, and differs from simple two-stage pipelines by potentially using continuous or multi-stage resolution scaling rather than a single abrupt switch [G].

### [NeRF Restarting Approach](12980-nerf-restarting-approach.md)
The NeRF Restarting Approach is an optimization protocol for jointly refining camera poses and neural radiance fields (NeRFs) from sparse, noisy initial poses [G]. It solves the problem of artifacts persisting in the scene representation due to the coupling of pose and geometry optimization [G]. Unlike [Staged Training](12984-staged-training.md), which freezes poses after initial convergence but retains the learned network weights, this method re-initializes the network from scratch after pose convergence, thereby removing artifacts learned during the pose optimization phase [G].

### [Overall Training Pipeline](13114-overall-training-pipeline.md)
This pipeline defines the end-to-end training procedure for unconstrained neural radiance fields, specifically integrating pose estimation, transient artifact handling, and hierarchical sampling [G]. It solves the problem of training NeRFs on unposed, internet-scale image collections where initial camera poses are unknown and images contain transient objects (e.g., people, vehicles) [G]. It distinguishes itself from standard NeRF training by jointly optimizing camera poses and scene representation using a coarse-to-fine hierarchical sampling strategy, while explicitly decoupling transient artifacts via a dedicated transient network and depth-supervised scheduling [G].

### LiDAR Initialization
LiDAR Initialization is an initialization technique using LiDAR point clouds to provide prior information for the scene representation, helping to avoid local minima in optimization [S2]. On Argoverse2, the combination of Hybrid Scene Representation (HSR) and LiDAR Initialization (LI) yields more than 4 times boost in convergence speed compared with NGP [S2]. Without LI, the model cannot converge to NGP's PSNR, and training time is infinite ('Inf.') because it struggles to represent space sparsely [S2].

## Operating characteristics
**Time and Memory Complexity:**
* **Memory:** The coarse-to-fine approach requires storing both the coarse and fine models during the transition phase if progressive training is used. [G]
* **Time:** Initialization is fast (interpolation). The total training time is reduced compared to training from scratch at high resolution because the initialization results in higher performance and shortens the training time [S1].

**Measured Performance:**
* In [S2], the combination of HSR and LI achieved a >4x speedup in convergence compared to NGP.
* Rendering speed was 10x faster due to reduced sample points per ray [S2].

**Strengths and Limitations:**
* **Strengths:** Faster convergence, better final PSNR, avoids local minima [S1, S2].
* **Limitations:** Requires a valid coarse model first. [G]

## Background
Coarse-to-Fine Model Initialization was notably applied in Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis [S1] and Lightning NeRF for Efficient Hybrid Scene Representation for Autonomous Driving [S2].

## Sources
[S1] Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis, https://doi.org/10.1007/978-3-031-26319-4_27, fetched 2026-10-26
[S2] Lightning NeRF: Efficient Hybrid Scene Representation for Autonomous Driving, https://doi.org/10.1109/icra57147.2024.10611130, fetched 2026-10-27
