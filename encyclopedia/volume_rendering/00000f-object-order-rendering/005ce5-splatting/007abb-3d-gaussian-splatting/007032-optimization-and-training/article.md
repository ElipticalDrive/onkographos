# Optimization and Training

Also called: 3DGS Training, Adaptive Densification, Stochastic Gradient Descent for 3DGS

## Overview
Optimization and Training is the iterative process that adjusts the parameters of a set of 3D Gaussian primitives to minimize the difference between rendered images and ground truth views [S4, unofficial]. It solves the problem of reconstructing high-fidelity radiance fields from sparse or dense image collections by replacing neural network weights with explicit geometric primitives (positions, covariances, opacities, and colors) [S4, unofficial]. Unlike implicit neural representations (e.g., NeRFs), which require per-pixel network queries, 3DGS training relies on differentiable rasterization of millions of anisotropic Gaussians, enabling significantly faster convergence and real-time rendering capabilities [S2]. The method distinguishes itself through its use of adaptive density control, which dynamically modulates the Gaussian count during optimization to balance reconstruction fidelity and memory usage [S2].

## How it works
**Inputs:** A set of $N$ input images with known camera poses (intrinsics and extrinsics) [S1, S2].
**Outputs:** A set of $M$ optimized 3D Gaussian primitives $\mathcal{G} = \{G_i\}_{i=1}^M$, where each $G_i$ is defined by:
*   Mean position $\mu_i \in \mathbb{R}^3$ [S2]
*   Covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$ (parameterized by a rotation quaternion $q_i \in \mathbb{R}^4$ and a scale vector $s_i \in \mathbb{R}^3$ such that $\Sigma_i = R_i S_i S_i^T R_i^T$) [S2]
*   Opacity $\alpha_i \in [0, 1]$ [S2]
*   Spherical Harmonics (SH) coefficients $c_i$ representing view-dependent color [S2]

**Data Structures:**
*   **Gaussian Buffer:** A contiguous array of structures containing $\mu, q, s, \alpha, c$ [G].
*   **Camera Buffer:** Array of camera parameters [G].
*   **Image Buffer:** Target ground truth images [G].

**Algorithm Steps:**

1.  **Initialization:**
    *   For real-world scenes, initialize Gaussians from a Structure-from-Motion (SfM) point cloud [S1].
    *   For synthetic bounded scenes, initialize $100,000$ Gaussians uniformly at random within a cube of size $3 \times$ the camera bounding box extent [S1].
    *   Prune random initialization to $6,000–10,000$ meaningful Gaussians [S1].

2.  **Warm-up Phase:**
    *   Start optimization at $1/4$ of the target image resolution [S1].
    *   Upsample resolution twice: after iteration 250 and iteration 500 [S1].

3.  **Iterative Optimization (for $k = 1$ to $K_{max}$):**
    *   **Sampling:** Randomly select one camera view $C_k$ from the training set [S3, unofficial].
    *   **Rendering:** Render the view $\hat{x}$ using the differentiable Gaussian rasterizer [S2].
    *   **Loss Computation:** Compute the distortion loss $D(x, \hat{x})$ between the ground truth $x$ and rendered image $\hat{x}$ [S2]. The total loss is:
        $$ \mathcal{L} = \gamma D(x, \hat{x}) $$
        where $\gamma$ is a scalar weighting factor that varies across datasets to align Gaussian counts [S2]. Common losses include L1, SSIM, and LPIPS [S2].
    *   **Backpropagation:** Propagate gradients $\nabla_{\mathcal{G}} \mathcal{L}$ backward through the rasterizer to all Gaussian parameters $\mathcal{G}$ touching the pixels [S3, unofficial].
    *   **Parameter Update:** Update parameters using the Adam optimizer with per-parameter learning rates [S3, unofficial].
    *   **SH Band Introduction:**
        *   Iterations $0–1000$: Optimize only the zero-order SH component (diffuse color) [S1].
        *   Iterations $1000–2000$: Introduce the first SH band [S1].
        *   Subsequent bands introduced every 1000 iterations until all 4 bands are active [S1].
    *   **Adaptive Density Control:**
        *   Compute view-space positional gradients for each Gaussian [G].
        *   **Cloning/Splitting:** Introduce new primitives based on gradient magnitudes to cover under-reconstructed regions [S2].
        *   **Pruning:** Remove Gaussians with opacity below a threshold to reduce memory usage [S2].

4.  **Termination:**
    *   Stop after a fixed number of iterations (e.g., 30,000 for evaluation) [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random
import math

def optimize_3dgs(cameras, images, initial_gaussians, max_iterations=30000):
    gaussians = initial_gaussians
    adam_state = {}
    current_res = images[0].shape[1] // 2  # 4x smaller resolution
    upsampling_steps = {250, 500}
    sh_bands_active = 0
    sh_update_interval = 1000
    gamma = 1.0  # Scalar weighting factor for distortion loss

    for step in range(1, max_iterations + 1):
        # 1. Resolution Management
        if step in upsampling_steps:
            current_res = current_res * 2

        # 2. Camera Sampling
        cam_idx = random.randint(0, len(cameras) - 1)
        camera = cameras[cam_idx]
        target_image = images[cam_idx]

        # 3. Rendering
        rendered_image = gaussian_rasterize(gaussians, camera, current_res)

        # 4. Loss Calculation
        distortion = compute_distortion(target_image, rendered_image)
        loss = gamma * distortion

        # 5. Backpropagation
        gradients = compute_gradients(loss, gaussians)

        # 6. Parameter Update
        adam_update(gaussians.parameters(), gradients, adam_state)

        # 7. SH Band Introduction
        if step > 0 and step % sh_update_interval == 0 and sh_bands_active < 4:
            sh_bands_active += 1
            enable_sh_band(gaussians, sh_bands_active)

        # 8. Adaptive Density Control
        positional_gradients = compute_position_gradients(gaussians, gradients)
        gaussians = prune_low_opacity(gaussians, threshold=0.005)
        gaussians = densify_gaussians(gaussians, positional_gradients)

        # 9. Logging
        if step % 100 == 0:
            log_metrics(step, loss, len(gaussians))

    return gaussians

def gaussian_rasterize(gaussians, camera, resolution):
    projected = project_to_2d(gaussians, camera)
    sorted_indices = sort_by_depth(projected)
    return alpha_blend(projected[sorted_indices], camera, resolution)

def compute_distortion(gt, pred):
    return l1_loss(gt, pred)

def compute_gradients(loss, gaussians):
    return autograd_backward(loss, gaussians.parameters())

def adam_update(params, grads, state, lr=1e-4, beta1=0.9, beta2=0.999, eps=1e-8):
    for p, g in zip(params, grads):
        if p not in state:
            state[p] = {'m': zeros_like(p), 'v': zeros_like(p), 'step': 0}
        m, v = state[p]['m'], state[p]['v']
        m = m * beta1 + g * (1 - beta1)
        v = v * beta2 + g * g * (1 - beta2)
        step = state[p]['step'] + 1
        state[p]['step'] = step
        bias1 = 1 - beta1 ** step
        bias2 = 1 - beta2 ** step
        step_size = lr * math.sqrt(bias2) / bias1
        p = p - step_size * m / (math.sqrt(v) + eps)

def enable_sh_band(gaussians, band_count):
    for g in gaussians:
        g.sh_coefficients = g.sh_coefficients[:, :band_count]

def compute_position_gradients(gaussians, gradients):
    return norm(gradients[0:3], dim=0)

def prune_low_opacity(gaussians, threshold):
    return [g for g in gaussians if g.opacity >= threshold]

def densify_gaussians(gaussians, gradients):
    new_gaussians = []
    for g in gaussians:
        grad_mag = gradients[gaussians.index(g)]
        if g.opacity < 0.01 and grad_mag > 0.0001:
            new_gaussians.append(clone_gaussian(g))
        elif g.scale > 0.1 and grad_mag > 0.0001:
            new_gaussians.append(split_gaussian(g))
        else:
            new_gaussians.append(g)
    return new_gaussians

def clone_gaussian(g):
    return Gaussian(g.position + random_offset(), g.covariance, g.opacity, g.sh_coefficients)

def split_gaussian(g):
    return [Gaussian(g.position + offset, g.covariance * 0.8, g.opacity, g.sh_coefficients) for offset in [offset1, offset2]]

def log_metrics(step, loss, count):
    print(f"Step {step}: Loss={loss}, Gaussians={count}")
```

**Edge Cases and Pitfalls:**
*   **Angular Missing Regions:** If the capture has missing angular regions (e.g., corners, inside-out capture), SH optimization can produce incorrect zero-order components (base color) [S1]. Mitigation: Warm-up with only zero-order SH [S1].
*   **Popping Artifacts:** Caused by trivial rejection of Gaussians via guard bands and simple visibility algorithms leading to sudden depth/blending order switches [S1].
*   **Unseen Regions:** Artifacts occur in regions not well observed by training views [S1].
*   **Elongated Artifacts:** The method can create "splotchy" or elongated Gaussians [S1].
*   **Gradient Limiting:** Limiting gradients to the $N$ front-most points (e.g., $N=10$) leads to unstable optimization and severe quality degradation (11dB PSNR drop on Truck scene) compared to allowing unlimited splats to receive gradients [S1].

## Subtopics

### [3DGS Initialization Policy](1398-3dgs-initialization-policy.md)
Defines the strategy for seeding the initial set of 3D Gaussians before optimization begins.

### [Optical Flow Loss for 3D Gaussian Reconstruction](3303-optical-flow-loss-for-3d-gaussian-reconstruction.md)
Improves 3D shape reconstruction of static objects from video by incorporating optical flow loss to resolve concavity/convexity ambiguities.

### [3D Gaussian Splatting Training](3761-3d-gaussian-splatting-training.md)
The core iterative optimization process adjusting Gaussian parameters via differentiable rasterization.

### [Density Control and Densification](5337-density-control-and-densification.md)
Mechanism for dynamically adjusting Gaussian count, position, and scale based on view-space gradients [G].

### [GauFRe](7994-gaufre.md)
Real-time dynamic novel view synthesis using deformable 3D Gaussians with forward-warping deformation fields.

### [RadSplat](8059-radsplat.md)
Hybrid method generating dense, topologically correct point clouds from trained NeRFs for Gaussian initialization.

### [Differentiable Pose Estimation](12756-differentiable-pose-estimation.md)
Optimizes camera poses by backpropagating photometric loss gradients through the 3DGS renderer.

### [SLAM and Tracking](22161-slam-and-tracking.md)
Simultaneously estimates camera poses and reconstructs scene geometry using 3D Gaussians [G].

### Progressive Normal Propagation
Uses progressive propagation along normals to fill texture-less regions during optimization [S4, unofficial].

### 3D Gaussian Splatting with Motion Bases
Position and rotation change over time, sharing motion coefficients with different motion bases. Regularization, sparsity, and local rigidity terms are introduced during optimization [S5].

### 3D Gaussian Splatting with Frequency-Domain Regularization
Applies frequency-domain regularization to the rendered 2D image to encourage high-frequency detail recovery [S5].

### 3D Gaussian Splatting with NFD
Utilizes the Generalized Normal Distribution (NFD) to sharpen scene edges [S5].

### GSGEN Geometry Optimization
Optimization process to shape reasonable 3D geometry by integrating a 3D SDS loss with a pre-trained point cloud diffusion model (Point-E) to mitigate the Janus problem. Optimizes Gaussian positions using Point-E guidance via 3D SDS loss, avoiding direct alignment to avoid registration/scaling/degeneration challenges. Formula: $\nabla_\theta L_{geometry} = E_{\epsilon_I, t} w_I(t)(\epsilon_\phi(x_t; y, t) - \epsilon_I) \frac{\partial x}{\partial \theta} + \lambda_{3D} \cdot E_{\epsilon_P, t} [w_P(t)(\epsilon_\psi(p_t; y, t) - \epsilon_P)] \frac{\partial x}{\partial \theta}$, where $\lambda_{3D} = 0.01$ [S6].

## Operating characteristics
*   **Time Complexity:** Training is significantly faster than NeRF-based methods. For Mip-NeRF360 scenes, 3DGS takes 35–45 minutes on a single A6000 GPU, compared to 48 hours for Mip-NeRF360 [S1].
*   **Memory Complexity:** Model size is compact. For synthetic scenes, 3DGS uses approximately one-fourth of the point count of Zhang et al. [2022], resulting in an average model size of 3.8 MB vs 9 MB [S1]. Final models for synthetic scenes reach 200–500K Gaussians after 30K iterations [S1].
*   **Rendering Speed:** Real-time rendering is achieved, with synthetic scenes rendering at 180–300 FPS [S1]. Mip-NeRF360 takes 10s/frame [S1].
*   **Strengths:** Fast convergence, real-time rendering, high fidelity, compact representation [S1].
*   **Limitations:** Popping artifacts in regions with view-dependent appearance, elongated artifacts in unobserved regions, sensitivity to angular missing data in SH optimization [S1].
*   **When to Use:** Real-time novel view synthesis, interactive applications, scenes with complex geometry and view-dependent effects [G].
*   **When Not to Use:** Scenes with severe occlusion or large unobserved regions where artifacts are unacceptable without post-processing [G].

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S1]. It builds on the concept of splatting but uses differentiable 3D Gaussians as primitives [S2]. The method was implemented in Python using PyTorch, with custom CUDA kernels for rasterization and NVIDIA CUB sorting routines for fast Radix sort [S1]. An interactive viewer was built using the open-source SIBR framework [S1]. Evaluation was performed on an A6000 GPU [S1]. The method demonstrated that explicit Gaussian representations can outperform implicit neural representations in both training speed and rendering frame rate while maintaining high visual quality [S1].

## Sources
[S1] 3D Gaussian Splatting for Real-Time Radiance Field Rendering, https://arxiv.org/abs/2308.04079, fetched 2026-10-26
[S2] Drop-In Perceptual Optimization for 3D Gaussian Splatting, https://doi.org/10.1007/978-3-032-37350-2_25, fetched 2026-10-30
[S3] Gaussian Splats Part 2: From Photos to a Trained Model, https://alphapixeldev.com/gaussian-splats-part-2-creating-gaussian-splats/, fetched 2026-10-29 (unofficial)
[S4] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S5] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S6] Text-to-3D using Gaussian Splatting, https://doi.org/10.1109/cvpr52733.2024.02022, fetched 2026-10-26
