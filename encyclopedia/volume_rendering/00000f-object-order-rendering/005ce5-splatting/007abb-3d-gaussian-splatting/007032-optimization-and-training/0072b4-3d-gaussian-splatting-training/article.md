# 3D Gaussian Splatting Training

Also called: 3D Gaussian Splatting (3DGS) Training Pipeline, 3DGS Learning, 3DGS Training Pipeline, G Splats, Standard 3DGS training, ns-train splatfacto

## Overview
3D Gaussian Splatting Training is the iterative optimization process that adjusts the parameters of a set of 3D Gaussian primitives to minimize the difference between rendered images and ground truth views [S4][S7, unofficial]. It solves the problem of reconstructing high-fidelity radiance fields from sparse or dense image collections by replacing neural network weights with explicit geometric primitives (positions, covariances, opacities, and colors) [S4][S7, unofficial]. Unlike implicit neural representations (e.g., NeRFs), which require per-pixel network queries, 3DGS training relies on differentiable rasterization of millions of anisotropic Gaussians, enabling significantly faster convergence and real-time rendering capabilities [S2][S7, unofficial]. The method distinguishes itself through its use of adaptive density control, which dynamically modifies the topology of the Gaussian set (splitting, cloning, pruning) during optimization to balance reconstruction fidelity and memory usage [S3, S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ input images with known camera poses (intrinsic matrix $K$, rotation $R_{cw}$, translation $t_{cw}$) and an initial 3D point cloud (typically from Structure-from-Motion tools like COLMAP) [S3][S12, unofficial].
*   **Outputs:** An optimized set of $M$ 3D Gaussians, each defined by mean $\mu$, covariance $\Sigma$ (derived from scale $s$ and rotation $q$), opacity $\alpha$, and spherical harmonic coefficients $sh$ [S4].

**Data Structures:**
Each Gaussian $i$ is represented by four learnable parameter groups [S4]:
1.  **Position:** $\mu_i \in \mathbb{R}^3$.
2.  **Shape:** Scale vector $s_i \in \mathbb{R}^3$ and unit quaternion $q_i \in \mathbb{R}^4$ (normalized to unit length) [S3, S4]. These form the 3D covariance matrix $\Sigma_i = R_i S_i S_i^T R_i^T$, where $R_i$ is the rotation matrix derived from $q_i$ and $S_i = \text{diag}(s_i)$ [S3, S4].
3.  **Opacity:** $\alpha_i \in \mathbb{R}$, typically initialized to a constant value [S12, unofficial].
4.  **Color:** Spherical Harmonic coefficients $sh_i \in \mathbb{R}^{48}$ (for degree 3) [S4].

**Numbered Steps:**

1.  **Initialization:**
    *   Initialize Gaussian positions $\mu$ from the input point cloud or a regular grid within normalized bounds $[-1, 1]$ [S3][S8, unofficial].
    *   Initialize scales $s$ between 0 and 1, rotations $q$ as unit quaternions, and opacities $\alpha$ as constants [S3][S12, unofficial].
    *   Initialize the Adam optimizer with learning rate $\eta$ [S8, unofficial].
    *   Set total iterations $T_{max}$ (default 30,000) [S5, S6, unofficial].

2.  **Camera Sampling:**
    *   Maintain a shuffled vector of training camera indices. Iterate through cameras, reshuffling when the end is reached [S6, unofficial].
    *   Select the current camera $V$ and retrieve the ground truth image $\hat{I}$ at the current resolution [S3].
    *   Apply a downscale factor based on the current step to gradually increase resolution [S6, unofficial].

3.  **Rendering (Forward Pass):**
    *   For each Gaussian $i$, compute the 2D projection covariance $\Sigma'$ in screen space using the Jacobian of the affine approximation of the projection [S12, unofficial].
    *   Compute the screen position $x_{v,i}$, depth $depth_{v,i}$, and coverage radius $radius_{v,i}$ [S4].
    *   Sort intersecting Gaussians by depth [S4].
    *   For each pixel $p$, compute the color $\gamma_j$ via alpha-compositing [S12, unofficial]:
        $$ \gamma_j = \sum_{i \in N} \alpha'_{ij} c_i \tau_{ij}, \quad \text{where } \tau_{ij} = \prod_{k=1}^{i-1} (1 - \alpha'_{kj}) $$
        Here, $\alpha'_{ij} = g \alpha_i$ is the effective opacity, $g$ accounts for the 2D Gaussian integral, and $c_i$ is the color derived from spherical harmonics [S12, unofficial].

4.  **Loss Calculation:**
    *   Compute the loss $\mathcal{L}$ between the rendered image $I$ and ground truth $\hat{I}$ [S3].
    *   The standard loss combines L1 loss and D-SSIM (Structural Similarity) [S12, unofficial]:
        $$ \mathcal{L} = \lambda_1 \mathcal{L}_1 + \lambda_2 (1 - \text{SSIM}) $$
        Typical weights are $\lambda_1 = 1.0$ and $\lambda_2 = 0.2$ [S1][S6, unofficial].

5.  **Backpropagation:**
    *   Compute gradients $\nabla \theta$ with respect to all parameters ($\mu, q, s, \alpha, sh$) using the chain rule through the rendering equation [S12, unofficial].
    *   Update parameters using the Adam optimizer [S3].

6.  **Adaptive Density Control (Refinement):**
    *   Perform this step periodically (e.g., every 100–500 steps) [S6, S5, unofficial].
    *   **Pruning:** Remove Gaussians with opacity $\alpha < \tau_\alpha$ (default 0.005) or those that are too large [S1, S3].
    *   **Densification:** For Gaussians with positional gradient norm $\|\nabla_\mu \mathcal{L}\|_2 > \tau_p$ (default 0.0002) [S6, unofficial]:
        *   **Over-reconstruction:** If the scale norm $\|\Sigma\|_F > \tau_s$ (default 0.01), split the Gaussian into two, scaling the covariance by 0.8 [S1, S3].
        *   **Under-reconstruction:** If $\|\Sigma\|_F \le \tau_s$, clone the Gaussian [S3].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_3dgs(cameras, initial_points, num_iterations=30000, refinement_interval=100):
    # 1. Initialization
    gaussians = []
    for p in initial_points:
        g = Gaussian()
        g.mu = p
        g.s = random.uniform(0, 1, 3)
        g.q = random_unit_quaternion()
        g.alpha = 0.5
        g.sh = zeros(48)
        gaussians.append(g)
    
    optimizer = AdamOptimizer(parameters=[g.mu, g.s, g.q, g.alpha, g.sh for g in gaussians], lr=0.00016)
    
    # 2. Camera Sampling
    camera_indices = list(range(len(cameras)))
    shuffle(camera_indices)
    cam_iter_idx = 0
    
    for step in range(1, num_iterations + 1):
        if cam_iter_idx >= len(camera_indices):
            shuffle(camera_indices)
            cam_iter_idx = 0
        cam = cameras[camera_indices[cam_iter_idx]]
        cam_iter_idx += 1
        
        gt_image = load_ground_truth(cam, step)
        rendered_image = rasterize(gaussians, cam)
        loss = compute_loss(rendered_image, gt_image, ssim_weight=0.2)
        
        # 5. Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 6. Adaptive Density Control
        if step % refinement_interval == 0:
            perform_density_control(gaussians, step)
            
        update_learning_rate_schedulers(optimizer, step)

def perform_density_control(gaussians, step):
    to_remove = []
    to_add = []
    for g in gaussians:
        # Pruning
        if g.alpha < 0.005 or frobenius_norm(g.covariance) > 0.01:
            to_remove.append(g)
            continue
            
        # Densification based on gradient
        if gradient_norm(g.position) > 0.0002:
            if frobenius_norm(g.covariance) > 0.01:
                # Over-reconstruction: split
                to_add.append(split_gaussian(g))
            else:
                # Under-reconstruction: clone
                to_add.append(clone_gaussian(g))
    for g in to_remove:
        gaussians.remove(g)
    gaussians.extend(to_add)

def rasterize(gaussians, cam):
    projected_gaussians = []
    for g in gaussians:
        proj = project_3d_to_2d(g, cam)
        if proj.intersects_image:
            projected_gaussians.append(proj)
            
    # Sort by depth
    projected_gaussians.sort(key=lambda x: x.depth)
    
    # Alpha Compositing
    image = zeros_like(cam.image_shape)
    for pixel in cam.image_pixels:
        transmittance = 1.0
        color = zeros(3)
        for g in projected_gaussians:
            if g.intersects_pixel(pixel):
                alpha_prime = g.opacity * gaussian_integral(g.covariance_2d, pixel)
                color += alpha_prime * g.color * transmittance
                transmittance *= (1 - alpha_prime)
        image[pixel] = color
    return image

# Helper definitions
def split_gaussian(g):
    g_new = clone_gaussian(g)
    g_new.covariance *= 0.8
    return g_new

def clone_gaussian(g):
    g_new = copy(g)
    g_new.mu += random.uniform(-0.01, 0.01, 3)
    return g_new
```

**Parameters:**
*   `num_iterations`: Total training steps. Default: 30,000 [S5, S6, unofficial].
*   `sh_degree`: Spherical harmonic degree. Default: 3 [S6, unofficial].
*   `sh_degree_interval`: Steps between increasing SH degree. Default: 1,000 [S6, unofficial].
*   `resolution_schedule`: Steps between doubling image resolution. Default: 3,000 [S6, unofficial].
*   `densify_grad_thresh`: Gradient threshold for densification. Default: 0.0002 [S6, unofficial].
*   `densify_size_thresh`: Scale threshold for splitting. Default: 0.01 [S6, unofficial].
*   `refine_every`: Frequency of refinement operations. Default: 100 [S6, unofficial].
*   `bg_color`: Background color. Default: Magenta [0.613, 0.010, 0.398] [S6, unofficial].

**Edge Cases and Pitfalls:**
*   **No Cameras See Points:** If filtering discards all cameras because no sparse points are visible, training fails [S5, unofficial].
*   **Overfitting:** Using full resolution and 30,000 iterations on sparse data causes overfitting; reduced iterations (e.g., 1,000–1,500) are recommended for sparse inputs [S15].
*   **VRAM Exhaustion:** Storing all training images in VRAM is infeasible for large scenes; loading from disk per iteration saves memory but reduces speed [S11, unofficial].
*   **Arbitrary Pose Errors:** Rendering with arbitrary poses requires a 16-element `cam_to_world` matrix; incorrect dimensions cause runtime errors [S6, unofficial].

## Subtopics

### [Physical Parameter Optimization](4111-physical-parameter-optimization.md)
Replaces SH color and opacity with physical quantities (extinction, albedo) for dynamic relighting.

### [3D Gaussian Splatting Training > Parameter-Specific Learning Rates](4276-3d-gaussian-splatting-training-parameter-specific-learning-r.md)
Uses distinct Adam learning rates for different Gaussian attribute groups to stabilize training.

### [Non-Pinhole Camera Training](6088-non-pinhole-camera-training.md)
Adapts training to fisheye or uncentered cameras via differentiable warping.

### [Densification Strategy](6234-densification-strategy.md)
Manages Gaussian population (splitting/cloning/pruning) to balance fidelity and memory.

### [Regularization and Geometry Constraints](6269-regularization-and-geometry-constraints.md)
Adds geometric consistency losses to prevent high-frequency artifacts.

### [Grendel-GS](7349-grendel-gs.md)
Out-of-core distributed optimization across multiple GPUs.

### [CLM](7351-clm.md)
Offloads Gaussian states to CPU to overcome VRAM limits, overlapping computation with communication.

### [Base 3DGS Optimization](7549-base-3dgs-optimization.md)
Initializes geometry with explicit normals for faster convergence.

### [3D Gaussian Splatting Implementation Details](9128-3d-gaussian-splatting-implementation-details.md)
Concrete implementation parameters, data structures, and optimization routines.

### [GSP Training Loss](9156-gsp-training-loss.md)
Extends photometric loss with normal consistency and anisotropy regularization.

### [Wolf et al. Stereo Method](9173-wolf-et-al-stereo-method.md)
Post-processing pipeline converting 3DGS to watertight meshes via stereo matching.

### [FastGS](9177-fastgs.md)
Accelerates training by regulating Gaussian count based on multi-view consistency.

### [GPS-Gaussian](9197-gps-gaussian.md)
Feed-forward generalizable 3DGS for instant novel views from sparse inputs.

### [Mini-Splatting Pipeline](9235-mini-splatting-pipeline.md)
Manages Gaussian lifecycle via simplification and depth reinitialization.

### [Dynamic and Temporal Modeling](9265-dynamic-and-temporal-modeling.md)
Handles time-varying scenes via deformation fields or temporal functions.

### [Compression and Representation Efficiency](9266-compression-and-representation-efficiency.md)
Reduces storage and memory bandwidth via quantization or pruning.

### [SLAM and Mapping](9268-slam-and-mapping.md)
Jointly optimizes camera poses and Gaussian parameters for real-time mapping.

### [Application-Specific Reconstructions](9269-application-specific-reconstructions.md)
Adapts training for domains like humans or dynamic scenes.

### [Geometry and Surface Priors](9270-geometry-and-surface-priors.md)
Enforces surface consistency using distance fields or meshes.

### [Neural Network and Feed-Forward Approaches](9526-neural-network-and-feed-forward-approaches.md)
Replaces iterative optimization with neural inference.

### [ClipGS](9546-clipgs.md)
Supports interactive clipping planes for volumetric medical data.

### [Fused Backward and Optimizer](9597-fused-backward-and-optimizer.md)
Integrates Adam step into the backward pass to reduce VRAM usage.

### [Representation and Kernel Modifications](10145-representation-and-kernel-modifications.md)
Alters the Gaussian primitive or kernel function (e.g., Sinc splatting).

### [Gradient Computation and Back-Propagation](10202-gradient-computation-and-back-propagation.md)
Efficiently computes gradients through the differentiable rasterizer.

### [Validation Metric Computation & Logging](10760-validation-metric-computation-logging.md)
Computes PSNR/SSIM on novel views during training.

### [VisibilitySplat](10927-visibilitysplat.md)
Uses a visibility oracle for material-light decomposition.

### [MCMC-based 3D Gaussian Splatting](11914-mcmc-based-3d-gaussian-splatting.md)
Reformulates training as MCMC to avoid heuristic densification.

### [3D Gaussian Splatting as Markov Chain Monte Carlo (MCMC)](11915-3d-gaussian-splatting-as-markov-chain-monte-carlo-mcmc.md)
Interprets training as sampling from a target distribution.

### [Sliced Wasserstein-based Gaussian Cloning Update](11919-sliced-wasserstein-based-gaussian-cloning-update.md)
Minimizes 1D slice integral differences for cloning.

### [Cross-Structure Collaboration Module](12071-cross-structure-collaboration-module.md)
Integrates global tri-plane and local grid features.

### [Structure-View Co-learning](12091-structure-view-co-learning.md)
Jointly optimizes geometry and appearance using cross-view consistency.

### [Resource Peak Management in Full Training](20083-resource-peak-management-in-full-training.md)
Manages memory peaks during densification and image loading.

### [Data Sampling and View Ordering](24454-data-sampling-and-view-ordering.md)

### Pseudo Ground Truth Acquisition for Gaussians
A labeling pipeline that generates Gaussian-specific pseudo ground truth labels from original point cloud labels, accounting for the densification and pruning processes of 3D-GS optimization [S14, unofficial].

### Reduced Iteration Training
Reduces training iterations from the standard 30,000 to 1,000 (Neural3DVideo) or 1,500 (LongVolumetricVideo) to prevent overfitting on sparse data, improving novel view synthesis by ~4 PSNR [S15].

### FaCT-GS Optimization Loop
Rasters Gaussians and compares to projection data using L1 and SSIM losses, while adding a 3D total variation ($\mathcal{L}_{TV}$) regularization prior on a voxelized volume section ($32^3$) to enforce homogeneity [S16].

### Disk-Based Training Image Loading
Loads ground truth images from disk every iteration instead of storing them in VRAM, enabling training on consumer hardware for ultra-large-scale datasets at the cost of reduced speed [S11, unofficial].

### Cross-View Pruning Mechanism
Uses a Cross-View Consistency Loss ($L_{CVC}$) and adaptive pruning to reduce redundancy, penalizing discrepancies between residuals of paired views with SSIM > 0.6 [S17].

### Foreground Reconstruction (Stage 2)
A two-stage process where background Gaussians are fixed during optimization, and foreground Gaussians are confined to a spherical volume ($R_i$) and pruned if they move beyond it [S18].

## Operating characteristics
*   **Time Complexity:** Training typically requires 30,000 iterations [S5, S6, unofficial]. On modern GPUs, this completes in under an hour for standard scenes [S7, unofficial].
*   **Memory Complexity:** Memory usage scales with the number of Gaussians and the number of training images stored in VRAM [S11, unofficial].
*   **Measured Performance:** On the Replica dataset, SGS-SLAM achieves PSNR 34.15, SSIM 0.97, and LPIPS 0.096 [S2].
*   **Scaling:** Scales to large scenes via distributed training (Grendel-GS) or out-of-core methods [S4][S11, unofficial].
*   **Strengths:** Faster training than NeRFs, real-time rendering, high fidelity [S2][S7, unofficial].
*   **Limitations:** High VRAM usage for large scenes [S11, unofficial], potential for over-reconstruction artifacts [S3].
*   **When to Use:** When real-time rendering and fast training are prioritized over implicit neural representations [S2][S7, unofficial].
*   **When Not to Use:** When VRAM is severely constrained without offloading techniques, or when explicit mesh geometry is required without post-processing [S11, unofficial][S2].

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S3, S4]. It builds on the concept of radiance fields but uses explicit Gaussian primitives instead of neural networks [S7, unofficial]. The method initializes Gaussians from sparse point clouds generated by Structure-from-Motion (SfM) tools like COLMAP [S3][S12, unofficial]. It has since been extended to SLAM, dynamic scenes, and physical parameter optimization [S2].

## Sources
[S1] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S3] Gaussian Splatting: An Introduction, https://doi.org/10.5201/ipol.2025.566, fetched 2026-10-26
[S4] On Scaling Up 3D Gaussian Splatting Training, https://doi.org/10.1007/978-3-031-91989-3_2, fetched 2026-10-26
[S5] OpenSplat – 3D gaussian splatting in C++ with CPU and GPU support, https://github.com/pierotofy/OpenSplat, fetched 2026-10-26 (unofficial)
[S6] Show HN: Msplat – 3D Gaussian Splatting training in ~90s on M4 Max, native Metal, https://github.com/rayanht/msplat, fetched 2026-10-26 (unofficial)
[S7] What is 3D Gaussian Splatting?, https://www.youtube.com/watch?v=Tnij_xHEnXc, fetched 2026-10-27 (unofficial)
[S8] InnerGS: Internal Scenes Reconstruction and Segmentation via Factorized 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2508.13287, fetched 2026-10-26 (unofficial)
[S9] wanmeihuali/taichi_3d_gaussian_splatting, https://github.com/wanmeihuali/taichi_3d_gaussian_splatting, fetched 2026-10-27 (unofficial)
[S10] 動画から3D Gaussian Splattingを作成してNVIDIA Omniverseに取り込む手順, https://qiita.com/devgamesan/items/b5be3dc9727f0a2c1a13, fetched 2026-10-28 (unofficial)
[S11] A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory, https://doi.org/10.48550/arXiv.2507.01110, fetched 2026-10-28 (unofficial)
[S12] 写真から超リアルな3D空間をどうやって復元するか? 「3D Gaussian Splatting」学習の徹底解説, https://qiita.com/scomup/items/92716342a3ef0b915e0c, fetched 2026-10-29 (unofficial)
[S13] DARB-Splatting: Generalizing Splatting with Decaying Anisotropic Radial Basis Functions, https://doi.org/10.1109/WACV61042.2026.00438, fetched 2026-10-30
[S14] Quantile Rendering: Efficiently Embedding High-dimensional Feature on 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2512.20927, fetched 2026-10-26 (unofficial)
[S15] Learning Efficient Fuse-and-Refine for Feed-Forward 3D Gaussian Splatting, https://arxiv.org/abs/2503.14698v2, fetched 2026-10-27
[S16] FaCT-GS: Fast and Scalable CT Reconstruction with Gaussian Splatting, https://doi.org/10.1007/978-3-032-37464-6_13, fetched 2026-10-26
[S17] SplatCo: Structure-View Collaborative Gaussian Splatting for Detail-Preserving Rendering of Large-Scale Unbounded Scenes, https://doi.org/10.48550/arXiv.2505.17951, fetched 2026-10-27
[S18] EnvMap-GS: two-stage outdoor Gaussian reconstruction with background-to-environment map baking, https://doi.org/10.1007/s00371-026-04593-w, fetched 2026-10-29
