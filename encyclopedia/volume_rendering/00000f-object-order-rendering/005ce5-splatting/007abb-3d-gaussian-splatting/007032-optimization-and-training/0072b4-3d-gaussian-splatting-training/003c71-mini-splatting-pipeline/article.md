# Mini-Splatting Pipeline


## Overview
The Mini-Splatting Pipeline is a training methodology for 3D Gaussian Splatting [3D Gaussian Splatting](3D-Gaussian-Splatting.md) that manages Gaussian count via densification, simplification, and depth reinitialization phases [S1]. It solves the problem of excessive memory consumption and redundant Gaussian proliferation inherent in standard 3DGS by explicitly controlling the number of Gaussians [S1]. It sets itself apart from the base training loop [3D Gaussian Splatting Training](3761-3d-gaussian-splatting-training.md) by managing the Gaussian lifecycle through iterative pruning and re-initialization rather than relying solely on adaptive density control [S1].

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
    1. **Densification**: If $i \le \text{DensificationIteration}$ (15K): Perform intersection-preserving sampling to identify regions requiring more Gaussians, then apply importance-weighted sampling to clone and split Gaussians based on gradient magnitude or rendering error [S1].
    2. **Depth Reinitialization**: If $i \pmod{5000} == 0$ (enabled every 5K iterations): For Gaussians with low opacity or high uncertainty, reinitialize their centers using depth information from the training views [S1].
    3. **Simplification**: If $i \ge \text{SimplificationIteration1}$ (15K): Remove redundant Gaussians using intersection-preserving sampling and merge or prune Gaussians that contribute minimally to the final image [S1]. If $i \ge \text{SimplificationIteration2}$ (20K): Perform final simplification passes to ensure minimal Gaussian count [S1].
    4. **Optimization**: Render images from current camera poses using the current $\mathcal{G}$, compute loss against ground truth images, and update Gaussian parameters using an optimizer [S1].
    5. **Increment**: $i \leftarrow i + 1$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mini_splatting_pipeline(sfm_points, training_data, hyperparams):
    # Initialize Gaussians from SfM points [S1]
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
    while not check_convergence(gaussians, training_data):
        # 1. Densification Phase [S1]
        if i <= hyperparams['DensificationIteration']:
            # [G] Project Gaussians to 2D, compute overlap, identify high-error regions
            important_regions = []
            # [G] Clone and split Gaussians in selected regions based on gradient magnitude
            new_gaussians = []
            for g in gaussians:
                new_gaussians.append(g)
                if g in important_regions:
                    new_gaussians.append(clone_gaussian(g))
                    new_gaussians.append(split_gaussian(g))
            gaussians = new_gaussians

        # 2. Depth Reinitialization Phase [S1]
        if i % 5000 == 0:
            # [G] Reinitialize centers using depth maps from training views for low-opacity Gaussians
            for g in gaussians:
                if g['opacity'] < 0.1:
                    g['center'] = project_to_depth(g, training_data)

        # 3. Simplification Phase [S1]
        if i >= hyperparams['SimplificationIteration1']:
            # [G] Remove redundant Gaussians via intersection-preserving sampling
            gaussians = [g for g in gaussians if g['contribution'] > 0.01]
        if i >= hyperparams['SimplificationIteration2']:
            # [G] Aggressive pruning to ensure minimal Gaussian count
            gaussians = [g for g in gaussians if g['contribution'] > 0.05]

        # 4. Optimization Step [S1]
        rendered_images = render_gaussians(gaussians, training_data)
        loss = compute_rendering_loss(rendered_images, training_data)
        gaussians = adam_update(gaussians, loss)

        i += 1
    return gaussians

def check_convergence(gaussians, training_data):
    # [G] Standard convergence check based on loss plateau or iteration limit
    return False

def clone_gaussian(g):
    # [G] Creates a copy with slightly perturbed parameters
    return g.copy()

def split_gaussian(g):
    # [G] Creates a copy with scaled parameters
    return g.copy()

def project_to_depth(g, training_data):
    # [G] Maps 3D center to 2D image plane and retrieves depth value
    return g['center']

def render_gaussians(gaussians, training_data):
    # [G] Standard 2D Gaussian splatting rasterization
    return []

def compute_rendering_loss(rendered, ground_truth):
    # [G] Combines L1 and SSIM losses
    return 0.0

def adam_update(gaussians, loss):
    # [G] Adam optimizer step for centers, scales, rotations, opacities, SH coefficients
    return gaussians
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
A variant of Mini-Splatting where the simplification process is simply disabled [S1]. It retains densification and depth reinitialization but does not prune Gaussians after the densification phase [S1]. This results in a higher Gaussian count compared to the standard Mini-Splatting but may preserve more detail in complex regions [S1].

### Mini-Splatting-C
A variant focused on memory efficiency and storage compression [S1]. It is based on the standard Mini-Splatting pipeline but applies specific compression techniques to the Gaussian attributes [S1]. Gaussian centers are stored as `float32`, while scales and SH coefficients are processed using Region-adaptive Hierarchical Transform with a depth level of 16 and a quantization step of 0.02 [S1]. The transformed coefficients are then losslessly compressed using `numpy.savez_compressed()` [S1]. This variant is suitable for scenarios where storage size is a critical constraint [S1].

### WildSplat Training Pipeline
A feedforward Gaussian Splatting pipeline for unposed in-the-wild images [S2]. It optimizes all models using the Adam optimizer ($\beta_1=0.9, \beta_2=0.95$) across four NVIDIA RTX H20 GPUs [S2]. Initial learning rates are $2 \times 10^{-5}$ for network backbones and $2 \times 10^{-4}$ for DPT heads [S2]. It partitions scene input images into context and target views, jointly predicts camera poses for all views, but constructs 3D Gaussians and content features strictly from context views [S2]. It dynamically samples 2 to 16 context views for the DL3DV dataset and 2 to 12 views for MegaScenes [S2]. All sampled images are resized and randomly cropped to 448×448 resolution [S2]. Color jittering is applied: brightness and saturation by 0.3, contrast by 0.5, maximum hue shift of 0.1 [S2]. Reference images are randomly cropped into left or right halves to enforce spatial mismatch [S2]. Loss balancing weights are $\lambda_1 = 10.0$ (pose distillation), $\lambda_2 = 10.0$ (MSE), $\lambda_3 = 1.0$ (SSIM), and $\lambda_4 = 0.05$ (LPIPS) [S2].

## Operating characteristics
- **Memory Usage**: Significantly lower than standard 3DGS due to the constrained number of Gaussians [S1].
- **Training Time**: Comparable to or slightly longer than standard 3DGS due to the additional simplification and reinitialization steps [S1].
- **Rendering Speed**: Faster than standard 3DGS due to fewer Gaussians to rasterize [S1].
- **Quality**: On the Mip-NeRF 360 dataset, Mini-Splatting achieves competitive results [S1]:
    - **SSIM**: 0.772 (bicycle), 0.626 (flowers), 0.847 (garden), 0.806 (stump), 0.654 (treehill), 0.921 (room), 0.904 (counter), 0.926 (kitchen), 0.940 (bonsai), 0.874 (truck), 0.796 (train), 0.904 (johnson), 0.912 (playroom) [S1].
    - **PSNR**: 25.15 (bicycle), 21.58 (flowers), 26.84 (garden), 27.26 (stump), 22.72 (treehill), 31.39 (room), 28.41 (counter), 31.17 (kitchen), 31.57 (bonsai), 25.09 (truck), 21.28 (train), 29.47 (johnson), 30.49 (playroom) [S1].
    - **LPIPS**: 0.225 (bicycle), 0.327 (flowers), 0.150 (garden), 0.199 (stump), 0.312 (treehill), 0.211 (room), 0.199 (counter), 0.130 (kitchen), 0.199 (bonsai), 0.159 (truck), 0.245 (train), 0.257 (johnson), 0.250 (playroom) [S1].
- **Strengths**: Reduced memory footprint, faster rendering, competitive image quality [S1].
- **Limitations**: Requires manual tuning of sampling ratio, depth reinitialization fails in sky/transparent areas, potential background distortion if too few Gaussians are used [S1].

## Background
Mini-Splatting was introduced to address the memory and computational overhead of standard 3D Gaussian Splatting [S1]. It builds on the 3DGS rendering pipeline but introduces explicit mechanisms to control the number of Gaussians [S1]. The method was proposed in "Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians" [S1].

## Sources
[S1] Mini-Splatting: Representing Scenes with a Constrained Number of Gaussians, https://doi.org/10.1007/978-3-031-72980-5_10, fetched 2026-10-26
[S2] WildSplat: Feedforward Gaussian Splatting from Unposed In-the-Wild Images, https://doi.org/10.1007/978-3-032-37324-3_2, fetched 2026-10-29
