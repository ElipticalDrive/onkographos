# Optimization and Training

Also called: 3DGS Training, Adaptive Densification, Gaussian Optimization

## Overview
Optimization and Training is the iterative process that adjusts the parameters of a set of anisotropic 3D Gaussian primitives to minimize the difference between rendered images and ground truth multi-view photographs [S4, unofficial]. It solves the problem of reconstructing high-fidelity, real-time renderable 3D scenes from sparse or dense image collections by replacing implicit neural fields with explicit, differentiable geometric primitives [S4, unofficial]. Unlike NeRF-based methods which require iterative volume rendering per pixel, 3DGS training relies on differentiable rasterization of 2D splats, offering significantly faster training and inference speeds while maintaining comparable image quality [S2][S3, unofficial]. The method is distinguished from its siblings by its specific combination of adaptive density control driven by gradient magnitudes and the use of spherical harmonics for view-dependent color representation [S1, S2].

## How it works
**Inputs:** A set of input images with known camera poses and intrinsics, and an initial set of 3D Gaussian primitives (typically initialized from Structure-from-Motion points or a random volume) [S1, S2].
**Outputs:** Optimized Gaussian parameters: positions ($\mu_i$), covariances ($\Sigma_i$), spherical harmonic coefficients ($c_i$), and opacities ($\alpha_i$) [S1, S2].

**Data Structures:**
Each Gaussian $i$ is defined by:
- $\mu_i \in \mathbb{R}^3$: Center position.
- $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix, parameterized by a rotation matrix $R_i \in SO(3)$ and a scaling vector $s_i \in \mathbb{R}^3$ such that $\Sigma_i = R_i S_i S_i^T R_i^T$, where $S_i = \text{diag}(s_i)$ [S2].
- $c_i$: Spherical Harmonic (SH) coefficients representing view-dependent color.
- $\alpha_i \in [0, 1]$: Opacity scalar.

**Optimization Loop:**
The optimization minimizes a distortion loss between the rendered image $\hat{x}$ and the ground truth image $x$ [S2]:

$$ \min_{\mathcal{G}} \gamma \, D(x, \hat{x}) $$

where $\mathcal{G}$ is the collection of all Gaussian parameters, $D(\cdot)$ is a distortion metric (typically a combination of L1 loss, SSIM, and LPIPS), and $\gamma$ is a scalar weighting factor [S2]. Because adaptive densification relies on gradient magnitude, $\gamma$ varies across datasets to align Gaussian counts across methods [S2].

**Step-by-Step Procedure:**

1.  **Initialization:**
    -   For real-world scenes: Initialize Gaussians from SfM point clouds [S1].
    -   For synthetic bounded scenes: Initialize 100K uniformly random Gaussians inside a cube with size equal to three times the extent of the input camera's bounding box [S1]. These are pruned to 6–10K meaningful Gaussians during early training [S1].

2.  **Warm-up Phase:**
    -   Start optimization at 4 times smaller image resolution [S1].
    -   Upsample resolution twice: after iteration 250 and after iteration 500 [S1].

3.  **Stochastic Gradient Descent:**
    -   At each step, randomly select a single camera view from the training set [S3, unofficial].
    -   Render the view using the differentiable Gaussian rasterizer [S3, unofficial].
    -   Compute the pixel-wise error between the rendered image $\hat{x}$ and the ground truth $x$ [S3, unofficial].
    -   Backpropagate the error through the alpha compositing and 2D projection to compute gradients for every parameter of every Gaussian touching the pixel [S3, unofficial].
    -   Update parameters using the Adam optimizer, which adapts per-parameter step sizes based on recent gradients [S3, unofficial]. Different parameter types (position, opacity, SH coefficients) use different base learning rates [S3, unofficial].

4.  **Spherical Harmonics (SH) Scheduling:**
    -   SH optimization is sensitive to missing angular information [S1].
    -   Start by optimizing only the zero-order SH component (base/diffuse color) [S1].
    -   Introduce one new SH band every 1000 iterations until all 4 bands are represented [S1].

5.  **Adaptive Densification (Density Control):**
    -   Periodically inspect view-space positional gradients [G].
    -   **Cloning:** Identify Gaussians with high gradient magnitudes in under-reconstructed areas. Clone these Gaussians to increase density [G].
    -   **Splitting:** Identify Gaussians with high gradient magnitudes and large scales. Split them into smaller Gaussians to capture fine details [G].
    -   **Pruning:** Remove Gaussians with opacity below a threshold to eliminate redundant or noisy primitives [G].
    -   These decisions are driven by gradients from the distortion loss [S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def optimize_gaussians(gaussians, images, cameras, target_resolution, iterations=30000):
    # Initialize optimizer state for Adam
    params = [gaussians.positions, gaussians.scales, gaussians.rotations, gaussians.opacities, gaussians.sh_coeffs]
    m = {p: zeros_like(p) for p in params}
    v = {p: zeros_like(p) for p in params}
    lr = 1e-4
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    current_sh_bands = 0
    target_sh_bands = 4
    render_resolution = target_resolution // 4
    SCALE_THRESHOLD = 0.1  # [G]

    for i in range(iterations):
        # Warm-up resolution schedule
        if i == 250 or i == 500:
            render_resolution *= 2

        # Randomly select a camera and image
        cam_idx = random.randint(0, len(cameras) - 1)
        camera = cameras[cam_idx]
        gt_image = images[cam_idx]

        # Render current view
        rendered_image = render(gaussians, camera, render_resolution)

        # Compute loss (L1 + SSIM)
        loss = compute_loss(rendered_image, gt_image)

        # Backpropagate
        loss.backward()

        # Update parameters (Adam step)
        t += 1
        for p in params:
            m[p] = beta1 * m[p] + (1 - beta1) * p.grad
            v[p] = beta2 * v[p] + (1 - beta2) * p.grad ** 2
            step_size = lr * sqrt(v[p]) / (1 - beta2 ** t) / (1 - beta1 ** t)
            p = p - step_size * m[p]
        for p in params: p.grad = 0

        # SH Band Introduction
        if i % 1000 == 0 and current_sh_bands < target_sh_bands:
            current_sh_bands += 1
            gaussians.sh_coeffs[:, current_sh_bands] = 0  # [G]

        # Adaptive Densification (every 100 iterations)
        if i % 100 == 0:
            densify(gaussians, threshold=1e-4, min_opacity=0.005, scale_threshold=SCALE_THRESHOLD)

    return gaussians

def render(gaussians, camera, resolution):
    # Project 3D Gaussians to 2D, sort by depth, alpha-blend
    projected = project_3d_to_2d(gaussians, camera)
    sorted_splats = sort_by_depth(projected)
    return alpha_blend(sorted_splats)  # [G]

def compute_loss(rendered, ground_truth):
    # L1 loss + SSIM
    return l1_loss(rendered, ground_truth) + ssim_loss(rendered, ground_truth)  # [G]

def densify(gaussians, threshold, min_opacity, scale_threshold):
    gradients = gaussians.get_position_gradients()
    gaussians.prune(opacity_threshold=min_opacity)
    clone_mask = (gradients > threshold) & (gaussians.scales < scale_threshold)
    gaussians.clone(clone_mask)
    split_mask = (gradients > threshold) & (gaussians.scales > scale_threshold)
    gaussians.split(split_mask)
```

## Subtopics

### [3DGS Initialization Policy](1398-3dgs-initialization-policy.md)
The 3DGS Initialization Policy defines the strategy for seeding the initial set of 3D Gaussians before the optimization process begins, addressing the problem of sparse or inaccurate starting geometry which can lead to reconstruction artifacts. It sets apart from sibling methods like [Density Control and Densification](5337-density-control-and-densification.md) by focusing on the pre-optimization state rather than dynamic adaptation during training, and differs from [GauFRe](7994-gaufre.md) by relying on explicit geometric seeding (often from SfM) rather than neural field inversion for the primary initialization phase.

### [Optical Flow Loss for 3D Gaussian Reconstruction](3303-optical-flow-loss-for-3d-gaussian-reconstruction.md)
This method improves the 3D shape reconstruction of static objects from video sequences by incorporating an optical flow loss term into the optimization objective. It leverages the temporal prior inherent in video data to resolve concavity/convexity ambiguities that are present when relying solely on silhouette and color loss terms. Unlike standard photometric approaches, this technique uses optical flow as a local estimator of surface correspondence, which is robust to long-term lighting changes and autoexposure variations common in user-captured videos.

### [3D Gaussian Splatting Training](3761-3d-gaussian-splatting-training.md)
3D Gaussian Splatting Training is the iterative optimization process that adjusts the parameters of a set of anisotropic 3D Gaussian primitives to minimize the difference between rendered images and ground truth multi-view photographs. It solves the problem of reconstructing high-fidelity, real-time renderable 3D scenes from sparse or dense image collections by replacing implicit neural fields with explicit, differentiable geometric primitives. Unlike NeRF-based methods which require iterative volume rendering per pixel, 3DGS training relies on differentiable rasterization of 2D splats, offering significantly faster training and inference speeds while maintaining comparable image quality. The method is distinguished from its siblings by its specific combination of adaptive density control driven by gradient magnitudes and the use of spherical harmonics for view-dependent color representation.

### [Density Control and Densification](5337-density-control-and-densification.md)
Density Control and Densification is a training-time mechanism for 3D Gaussian Splatting that dynamically adjusts the number, position, and scale of Gaussian primitives to match scene complexity [G]. It solves the limitation of standard gradient descent, which can only move or scale existing Gaussians but cannot create new ones in empty regions or cleanly remove useless ones [G]. By periodically inspecting view-space positional gradients, it identifies under-reconstructed areas (requiring cloning) and over-reconstructed areas (requiring splitting), ensuring the representation density matches the scene complexity [G]. Unlike standard 3DGS which may allow indefinite growth, variants like [OTS+SAtn Densification](1488-ots-satn-densification.md) impose strict caps on the total number of Gaussians to ensure controlled memory usage.

### [GauFRe](7994-gaufre.md)
GauFRe is a method for real-time dynamic novel view synthesis using deformable 3D Gaussians. It solves the problem of reconstructing non-rigid dynamic scenes from monocular video by explicitly modeling temporal deformations of a canonical Gaussian primitive set. Unlike backward-warping deformation fields used in NeRFs, GauFRe uses a forward-warping deformation field, which is more efficient for explicit primitive-based systems because it predicts the deformed primitive state at a specific time rather than querying a canonical space for every ray sample. It further decouples static and dynamic regions using a GS-specific static component.

### [RadSplat](8059-radsplat.md)
RadSplat is a hybrid 3D scene representation method that combines the geometric fidelity of Neural Radiance Fields (NeRF) with the rendering speed of 3D Gaussian Splatting (3DGS). It solves the problem of poor initialization in standard 3DGS by generating a dense, topologically correct point cloud from a pre-trained NeRF, which is then converted into Gaussians. Unlike standard 3DGS which relies on Structure-from-Motion (SfM) points that may suffer from topological pitfalls, RadSplat leverages the robust volumetric representation of NeRF to ensure accurate scene coverage.

### [Differentiable Pose Estimation](12756-differentiable-pose-estimation.md)
Differentiable Pose Estimation optimizes camera poses by backpropagating photometric loss gradients through a 3D Gaussian Splatting (3DGS) renderer. It solves the problem of recovering accurate camera extrinsics when initial poses are noisy or unknown, specifically enabling applications like motion deblurring where camera motion during exposure must be modeled. It distinguishes itself from SLAM-based siblings like [SplaTAM](9193-splatam.md) and [Gaussian-SLAM](9195-gaussian-slam.md) by focusing on batch optimization of poses for a static scene or trajectory rather than incremental online tracking, often leveraging the equivalence between camera transformation and Gaussian position transformation to simplify gradient computation.

### [SLAM and Tracking](22161-slam-and-tracking.md)
SLAM and Tracking in the context of 3D Gaussian Splatting refers to Simultaneous Localization and Mapping methods that estimate camera poses and reconstruct dynamic or static scenes using a set of 3D Gaussians as the scene representation. Unlike standard offline 3DGS optimization which assumes known poses, these methods jointly optimize camera trajectories and Gaussian attributes (position, covariance, opacity, color) in an online or semi-online manner. What sets this family apart from sibling methods like [3DGS Initialization Policy](1398-3d-gaussian-initialization-policy.md) or [Density Control and Densification](5337-density-control-and-densification.md) is the explicit coupling of pose estimation (tracking) with scene reconstruction (mapping), often leveraging differentiable rendering to backpropagate photometric and geometric errors to the camera pose.

### Progressive Normal Propagation
Uses progressive propagation along normals to fill texture-less regions [S4, unofficial].

### 3D Gaussian Splatting with Motion Bases
Position and rotation change over time and share motion coefficients with different motion bases. Regularization, sparsity, and local rigidity terms are introduced during optimization [S5].

### 3D Gaussian Splatting with Frequency-Domain Regularization
Applies frequency-domain regularization to the rendered 2D image to encourage high-frequency detail recovery [S5].

### 3D Gaussian Splatting with NFD
Utilizes the Generalized Normal Distribution (NFD) to sharpen scene edges [S5].

### GSGEN Geometry Optimization
Optimization process to shape reasonable 3D geometry by integrating a 3D SDS loss with a pre-trained point cloud diffusion model (Point-E) to mitigate the Janus problem [S6]. Optimize Gaussian positions using Point-E guidance via 3D SDS loss, avoiding direct alignment to avoid registration/scaling/degeneration challenges [S6]. The loss is defined as:
$$ \nabla_\theta L_{geometry} = E_{\epsilon_I, t} w_I(t)(\epsilon_\phi(x_t; y, t) - \epsilon_I) \frac{\partial x}{\partial \theta} + \lambda_{3D} \cdot E_{\epsilon_P, t} [w_P(t)(\epsilon_\psi(p_t; y, t) - \epsilon_P)] \frac{\partial x}{\partial \theta} $$
where $p_t$ is noisy Gaussian positions, $x_t$ is rendered image, $w^*$ is weighting function, $\epsilon^*$ is Gaussian noise [S6]. Parameter $\lambda_{3D} = 0.01$ [S6].

## Operating characteristics
**Time Complexity:** Training is significantly faster than NeRF-based methods. On an NVIDIA A6000 GPU, 3DGS takes 35–45 minutes to train on Mip-NeRF360 scenes, compared to 48 hours for Mip-NeRF360 [S1]. Convergence to competitive quality occurs within 5–10 minutes, with full convergence at 30K iterations [S1].
**Memory Complexity:** The final model size for synthetic scenes is 200–500K Gaussians per scene after 30K iterations [S1]. This results in a compact representation of 3.8 MB, compared to 9 MB for point-based models using one-fourth the point count [S1].
**Performance:** Rendering speeds reach 180–300 FPS for synthetic scenes [S1]. Quality is comparable to or slightly better than state-of-the-art NeRF methods like Mip-NeRF360 [S1].
**Strengths:** Real-time rendering capability, fast training, high visual fidelity, explicit representation allows for easy editing and compression [S1][S3, unofficial].
**Limitations:** Artifacts in unseen regions, elongated "splotchy" Gaussians, and popping artifacts due to trivial rejection via guard bands or depth order switches [S1]. Limiting gradients to the N=10 front-most points leads to unstable optimization and severe quality degradation (11dB PSNR drop) [S1]. Angular missing regions can cause incorrect zero-order SH components [S1].

## Background
Originated by Kerbl et al. in 2023 with the paper "3D Gaussian Splatting for Real-Time Radiance Field Rendering" [S1]. It was developed to address the slow training and rendering speeds of neural radiance fields (NeRFs) while maintaining high visual quality [S1]. The method leverages differentiable rasterization of 3D Gaussians, a technique adapted from computer graphics, to enable efficient gradient-based optimization [S2][S3, unofficial]. It has since become a standard baseline for novel view synthesis and 3D reconstruction, inspiring numerous variants for dynamic scenes, compression, and text-to-3D generation [S2][S4, unofficial][S5, S6].

## Sources
[S1] 3D Gaussian Splatting for Real-Time Radiance Field Rendering, https://arxiv.org/abs/2308.04079, fetched 2026-10-26
[S2] Drop-In Perceptual Optimization for 3D Gaussian Splatting, https://doi.org/10.1007/978-3-032-37350-2_25, fetched 2026-10-30
[S3] Gaussian Splats Part 2: From Photos to a Trained Model, https://alphapixeldev.com/gaussian-splats-part-2-creating-gaussian-splats/, fetched 2026-10-29 (unofficial)
[S4] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S5] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S6] Text-to-3D using Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.02022, fetched 2026-10-26
