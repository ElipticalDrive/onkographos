# Mini-Splatting Pipeline
## Overview
The Mini-Splatting Pipeline is a training methodology for 3D Gaussian Splatting [3D Gaussian Splatting](3D-Gaussian-Splatting.md) that manages Gaussian count via densification, simplification, and depth reinitialization phases [S1]. It sets itself apart from the base training loop [3D Gaussian Splatting Training](3761-3d-gaussian-splatting-training.md) by explicitly controlling the Gaussian lifecycle through iterative pruning and re-initialization rather than relying solely on adaptive density control [S1].

## How it works
The pipeline manages the lifecycle of 3D Gaussians through three distinct phases: densification, simplification, and depth reinitialization [S1]. It operates on a loop that continues until convergence, adjusting the Gaussian population based on geometric consistency and rendering error [S1].

### Inputs and Outputs
- **Inputs**: Sparse Structure-from-Motion (SfM) points, a set of training images with known camera poses, and hyperparameters for iteration counts and sampling ratios [S1].
- **Outputs**: A set of 3D Gaussians (centers, covariances, opacities, spherical harmonics coefficients) optimized to render the input views [S1].

### Data Structures
The core data structure is a list of Gaussians [S1]. Each Gaussian $g_i$ contains:
- **Center**: $\mathbf{c}_i \in \mathbb{R}^3$
- **Covariance**: $\mathbf{\Sigma}_i$ (represented via rotation $\mathbf{R}_i$ and scale $\mathbf{s}_i$)
- **Opacity**: $\alpha_i \in [0, 1]$
- **Spherical Harmonics (SH) Coefficients**: $\mathbf{c}_{SH, i}$ [S1]

In the **Mini-Splatting-C** variant, attributes are stored differently for compression:
- Centers are stored as `float32` [S1].
- Scales and SH coefficients are processed using Region-adaptive Hierarchical Transform with depth level 16 and quantization step 0.02, then compressed via `numpy.savez_compressed()` [S1].

### Algorithm Steps
The training loop is summarized below. Let $i$ be the current iteration counter [S1].

1. **Initialization**: Initialize the set of Gaussians $\mathcal{G}$ from SfM points [S1]. Set $i = 0$ [S1].
2. **Loop**: While not converged:
    1. **Densification**: If $i \le \text{DensificationIteration}$ (15K): Apply intersection-preserving sampling to identify regions, then apply importance-weighted sampling to clone and split Gaussians [S1].
    2. **Depth Reinitialization**: If $i \pmod{5000} == 0$: Reinitialize centers using depth information from training views for low-opacity Gaussians [S1].
    3. **Simplification**: If $i \ge \text{SimplificationIteration1}$ (15K): Apply intersection-preserving sampling and importance-weighted sampling to prune Gaussians [S1]. If $i \ge \text{SimplificationIteration2}$ (20K): Apply a final intersection-preserving sampling pass [S1].
    4. **Optimization**: Render images from current camera poses using the current $\mathcal{G}$, compute loss against ground truth images, and update Gaussian parameters using an optimizer [S1].
    5. **Increment**: $i \leftarrow i + 1$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mini_splatting_pipeline(sfm_points, training_data, hyperparams):
    # 1. Initialize Gaussians from SfM points [S1]
    gaussians = []
    for p in sfm_points:
        gaussians.append({
            'center': p.xyz,
            'scale': hyperparams.get('default_scale', 0.1),
            'rotation': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            'opacity': hyperparams.get('default_opacity', 0.5),
            'sh_coeffs': hyperparams.get('default_sh', [0.0] * 48)
        })
    i = 0
    # 2. Loop while not converged [S1]
    while not check_convergence(gaussians, training_data):
        # 3. Densification Phase [S1]
        if i <= hyperparams['DensificationIteration']:
            # Intersection-preserving sampling [S1]
            gaussians = intersection_preserving_sampling(gaussians, training_data)
            # Importance-weighted sampling [S1]
            gaussians = importance_weighted_sampling(gaussians, training_data)

        # 4. Depth Reinitialization Phase [S1]
        if i % 5000 == 0:
            gaussians = depth_reinitialization(gaussians, training_data)

        # 5. Simplification Phase [S1]
        if i >= hyperparams['SimplificationIteration1']:
            gaussians = intersection_preserving_sampling(gaussians, training_data, mode='prune')
            gaussians = importance_weighted_sampling(gaussians, training_data, mode='prune')
        if i >= hyperparams['SimplificationIteration2']:
            gaussians = intersection_preserving_sampling(gaussians, training_data, mode='final_prune')

        # 6. Optimization Step [S1]
        rendered_images = render_gaussians(gaussians, training_data)
        loss = compute_loss(rendered_images, training_data)
        gaussians = optimizer_step(gaussians, loss)

        i += 1
    return gaussians

# [G] Standard 3DGS helper functions
def check_convergence(gaussians, training_data):
    # [G] Checks if loss plateaued or iteration limit reached
    return False
def intersection_preserving_sampling(gaussians, training_data, mode='densify'):
    # [G] Computes 2D overlaps and selects Gaussians based on spatial intersection
    return gaussians
def importance_weighted_sampling(gaussians, training_data, mode='densify'):
    # [G] Clones/splits selected Gaussians based on gradient magnitude or rendering error
    return gaussians
def depth_reinitialization(gaussians, training_data):
    # [G] Reinitializes centers of low-opacity Gaussians using depth maps
    for g in gaussians:
        if g['opacity'] < 0.1:
            g['center'] = project_to_depth(g, training_data)
    return gaussians
def render_gaussians(gaussians, training_data):
    # [G] Standard 2D Gaussian splatting rasterization
    return []
def compute_loss(rendered, ground_truth):
    # [G] Combines L1 and SSIM losses
    return 0.0
def optimizer_step(gaussians, loss):
    # [G] Adam optimizer step for centers, scales, rotations, opacities, SH coefficients
    return gaussians
def project_to_depth(g, training_data):
    # [G] Maps 3D center to 2D image plane and retrieves depth value
    return g['center']
```

### Parameters
- **DensificationIteration**: 15,000 iterations. Densification occurs up to this point [S1].
- **SimplificationIteration1**: 15,000 iterations. Simplification begins here [S1].
- **SimplificationIteration2**: 20,000 iterations. Final simplification phase begins here [S1].
- **Depth Reinitialization Interval**: Every 5,000 iterations [S1].
- **Sampling Ratio**: Manually controlled to limit Gaussian count. A high ratio can lead to background distortion [S1].

### Edge Cases and Pitfalls
- **Depth Reinitialization Failure**: The depth-based reinitialization strategy fails in areas without certain depth values, such as the sky [S1].
- **Background Distortion**: A high sampling ratio leads to distortion in the background [S1].
- **Manual Tuning**: The number of Gaussians is manually controlled by the sampling ratio, making it difficult to find the minimal number while maintaining high-quality rendering [S1].

## Subtopics

### Mini-Splatting-D
A variant where the simplification process is simply disabled [S1]. It retains densification and depth reinitialization but skips pruning phases [S1]. Choose when preserving geometric detail is prioritized over minimal Gaussian count [S1].

### Mini-Splatting-C
A variant focused on storage compression [S1]. It stores Gaussian centers as `float32`, while scales and SH coefficients are processed using Region-adaptive Hierarchical Transform (depth level 16, quantization step 0.02) and compressed via `numpy.savez_compressed()` [S1]. Choose when storage size is a critical constraint [S1].

### WildSplat Training Pipeline
A feedforward pipeline for unposed in-the-wild images [S2]. It partitions images into context and target views, predicts poses jointly, but constructs Gaussians strictly from context views [S2]. Dynamically samples 2–16 views (DL3DV) or 2–12 views (MegaScenes), resizes/crops to 448×448, applies color jittering, and enforces spatial mismatch via half-cropping [S2]. Optimized with Adam ($\beta_1=0.9, \beta_2=0.95$) across four RTX H20 GPUs, using learning rates $2\times10^{-5}$ (backbones) and $2\times10^{-4}$ (DPT heads) [S2]. Loss weights: $\lambda_1=10.0$ (pose distillation), $\lambda_2=10.0$ (MSE), $\lambda_3=1.0$ (SSIM), $\lambda_4=0.05$ (LPIPS) [S2]. Choose for sparse-view, unposed scene reconstruction [S2].

## Operating characteristics
- **Memory Usage**: Constrained by manual sampling ratio and simplification phases [S1].
- **Training Time**: Includes additional intersection-preserving and depth reinitialization steps [S1].
- **Quality**: On the Mip-NeRF 360 dataset, Mini-Splatting achieves competitive results [S1]:
    - **SSIM**: 0.772 (bicycle), 0.626 (flowers), 0.847 (garden), 0.806 (stump), 0.654 (treehill), 0.921 (room), 0.904 (counter), 0.926 (kitchen), 0.940 (bonsai), 0.874 (truck), 0.796 (train), 0.904 (johnson), 0.912 (playroom) [S1].
    - **PSNR**: 25.15 (bicycle), 21.58 (flowers), 26.84 (garden), 27.26 (stump), 22.72 (treehill), 31.39 (room), 28.41 (counter), 31.17 (kitchen), 31.57 (bonsai), 25.09 (truck), 21.28 (train), 29.47 (johnson), 30.49 (playroom) [S1].
    - **LPIPS**: 0.225 (bicycle), 0.327 (flowers), 0.150 (garden), 0.199 (stump), 0.312 (treehill), 0.211 (room), 0.199 (counter), 0.130 (kitchen), 0.199 (bonsai), 0.159 (truck), 0.245 (train), 0.257 (johnson), 0.250 (playroom) [S1].
- **Strengths**: Explicit Gaussian count control, competitive quality metrics [S1].
- **Limitations**: Depth reinitialization fails in sky/transparent regions, high sampling ratio causes background distortion, manual tuning required [S1].

## Background
The method was proposed in "Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians" [S1]. It builds on the standard 3DGS training loop but introduces explicit lifecycle management for Gaussian count [S1].

## Sources
[S1] Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians, https://doi.org/10.1007/978-3-031-72980-5_10, fetched 2026-10-26
[S2] WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images, https://doi.org/10.1007/978-3-032-37324-3_2, fetched 2026-10-29
