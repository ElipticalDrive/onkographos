# 3D Gaussian Splatting Training

Also called: 3D Gaussian Splatting (3DGS) Training Pipeline, 3DGS Learning, 3DGS Training Pipeline, G Splats, Standard 3DGS training, ns-train splatfacto

## Overview
3D Gaussian Splatting Training is the iterative optimization process that adjusts the parameters of a set of 3D Gaussian primitives to minimize the difference between rendered images and ground truth views [S4][S7, unofficial]. It solves the problem of reconstructing high-fidelity 3D scenes from 2D images by learning position, shape, opacity, and view-dependent color for each primitive [S12, unofficial]. Unlike NeRFs, which optimize a continuous neural field, 3DGS training optimizes explicit geometric primitives, offering significantly faster training and real-time rendering speeds while achieving comparable image quality [S2][S3]. It builds on [3D Gaussian Splatting](3D-Gaussian-Splatting.md) by providing the specific optimization loop, densification heuristics, and hyperparameter schedules required to converge the representation [S3][S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ posed images (camera poses $V$ and ground truth images $\hat{I}$), and an initial point cloud (typically from Structure-from-Motion/SfM tools like COLMAP) [S3][S7, unofficial].
*   **Outputs:** A set of optimized 3D Gaussians $G = \{(\mu, \Sigma, c, \alpha)\}$, where $\mu$ is position, $\Sigma$ is covariance, $c$ is color, and $\alpha$ is opacity [S8, unofficial].

**Data Structures:**
Each 3D Gaussian $i$ is defined by four learnable parameter groups [S4]:
1.  **Position:** $\mu_i \in \mathbb{R}^3$.
2.  **Shape:** Defined by a scaling vector $s_i \in \mathbb{R}^3$ and a rotation quaternion $q_i \in \mathbb{R}^4$ (normalized to unit length) [S3][S4]. The covariance matrix is computed as $\Sigma_i = R(q_i) S(s_i) S(s_i)^\top R(q_i)^\top$, where $R$ is the rotation matrix derived from $q_i$ and $S$ is the diagonal scaling matrix [S3][S4].
3.  **Opacity:** $\alpha_i \in \mathbb{R}$, typically initialized to a constant value [S12, unofficial].
4.  **Color:** Represented by spherical harmonic (SH) coefficients $sh_i \in \mathbb{R}^{48}$ (for degree 3) [S4].

**Numbered Steps:**
The training loop iterates for a fixed number of steps (typically 30,000) [S1][S6, unofficial].

1.  **Initialization:**
    *   Initialize Gaussian positions $\mu$ from the SfM point cloud or a regular grid [S3][S8, unofficial].
    *   Initialize scales $s$ between 0 and 1, and rotations $q$ as unit quaternions [S3].
    *   Initialize opacities $\alpha$ and SH coefficients $sh$ [S3][S12, unofficial].
    *   Set iteration counter $t = 0$ [S3].

2.  **Camera Sampling:**
    *   Select a random training camera view $v$ from the dataset [S4].
    *   Determine the current resolution $R_t$ [S1]. For $t < 5,000$, use low resolution (e.g., 540x960); for $t \ge 5,000$, use full resolution (e.g., 1080x1920) [S1].
    *   Retrieve the ground truth image $\hat{I}$ at resolution $R_t$ [S3].

3.  **Rendering (Forward Pass):**
    *   **Transformation:** Project each Gaussian $i$ into screen space to obtain screen position $x_{v,i}$, depth $depth_{v,i}$, and coverage radius $radius_{v,i}$ [S4].
    *   **Color Computation:** Compute the view-dependent color $c_{v,i}$ using the SH coefficients $sh_i$ and the viewing direction [S4].
    *   **Rasterization:** For each pixel $p$, identify all Gaussians intersecting $p$ (where $p$ is within $radius_{v,i}$ of $x_{v,i}$) [S4].
    *   **Alpha Compositing:** Sort intersecting Gaussians by depth [S4]. Compute pixel color $\gamma_j$ via alpha blending:
        $$ \gamma_j = \sum_{i \in N} \alpha'_{ij} c_i \tau_{ij}, \quad \text{where } \tau_{ij} = \prod_{k=1}^{i-1} (1 - \alpha'_{kj}) $$
        Here, $\alpha'_{ij}$ is the effective opacity, accounting for 2D projection scaling [S12, unofficial].

4.  **Loss Calculation:**
    *   Compute the loss $\mathcal{L}$ between the rendered image $I$ and ground truth $\hat{I}$ [S3].
    *   The standard loss combines L1 loss and D-SSIM (Differential Structural Similarity):
        $$ \mathcal{L} = \lambda_1 \mathcal{L}_1 + \lambda_2 (1 - \text{SSIM}) $$
        Typical weights are $\lambda_1 = 1.0$ and $\lambda_2 = 0.2$ [S1][S6, unofficial]. Some implementations also include VGG or LPIPS losses [S1].

5.  **Backpropagation:**
    *   Compute gradients $\nabla \theta$ of the loss with respect to all Gaussian parameters ($\mu, q, s, \alpha, sh$) using the chain rule [S12, unofficial].
    *   Key derivatives include those for effective opacity $\alpha'$ with respect to 2D covariance elements and center position [S12, unofficial].

6.  **Parameter Update:**
    *   Update parameters using the Adam optimizer with a learning rate schedule (e.g., Cosine Annealing) [S1][S3].
    *   Advance learning rate schedulers [S6, unofficial].

7.  **Adaptive Density Control (Refinement):**
    *   Perform this step periodically (e.g., every 100–500 steps) [S5, unofficial][S6, unofficial].
    *   **Pruning:** Remove Gaussians with opacity $\alpha < \tau_\alpha$ (typically 0.005) or those that are too large [S1][S3].
    *   **Densification:** For Gaussians with positional gradient norm $\|\nabla_\mu \mathcal{L}\|_2 > \tau_p$ (typically 0.0002):
        *   **Over-reconstruction:** If the covariance scale $\|\Sigma\|_F > \tau_s$ (typically 0.01), split the Gaussian into two smaller Gaussians [S3][S8, unofficial].
        *   **Under-reconstruction:** If $\|\Sigma\|_F \le \tau_s$, clone the Gaussian [S3][S8, unofficial].
    *   Densification is typically disabled after a certain step (e.g., 15,000 or half the total iterations) [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def train_3dgs(cameras, gt_images, initial_points, num_iters=30000):
    # 1. Initialization
    gaussians = []
    for p in initial_points:
        gaussians.append({'mu': p, 's': [0.5, 0.5, 0.5], 'q': [1.0, 0.0, 0.0, 0.0], 'alpha': 0.7, 'sh': [0.0]*48})
    
    cam_indices = list(range(len(cameras)))
    cam_iter_idx = 0
    
    for step in range(1, num_iters + 1):
        # 2. Camera Sampling & Resolution
        cam_idx = cam_indices[cam_iter_idx % len(cam_indices)]
        cam_iter_idx += 1
        if cam_iter_idx % len(cam_indices) == 0:
            random.shuffle(cam_indices)
            
        cam = cameras[cam_idx]
        gt_img = gt_images[cam_idx]
        
        if step < 5000:
            target_h, target_w = 540, 960
        else:
            target_h, target_w = 1080, 1920
            
        # 3. Rendering
        rendered_img = rasterize_gaussians(gaussians, cam, target_h, target_w)
        
        # 4. Loss Calculation
        l1_loss = compute_l1(rendered_img, gt_img)
        ssim_val = compute_ssim(rendered_img, gt_img)
        loss = l1_loss + 0.2 * (1.0 - ssim_val)
        
        # 5. Backpropagation
        gradients = compute_gradients(loss, gaussians, cam)
        
        # 6. Parameter Update
        update_adam(gaussians, gradients, lr=1.6e-4, step=step)
        
        # 7. Adaptive Density Control (every 100 steps, stop after 15000)
        if step % 100 == 0 and step < 15000:
            densify_and_prune(gaussians, grad_thresh=0.0002, scale_thresh=0.01, alpha_thresh=0.005)
            
    return gaussians

def rasterize_gaussians(gaussians, cam, h, w):
    # Projects each Gaussian to screen space, sorts by depth, alpha composites contributions per pixel [S4][S12, unofficial]
    # Returns a 2D array of shape (h, w, 3)
    pass # Standard differentiable rasterization kernel [S4]

def compute_l1(img1, img2):
    # Computes mean absolute difference between pixel colors [S4]
    return sum(abs(img1[i] - img2[i]) for i in range(len(img1))) / len(img1)

def compute_ssim(img1, img2):
    # Computes structural similarity index between pixel windows [S4]
    return 0.8 # Placeholder for standard SSIM computation [G]

def compute_gradients(loss, gaussians, cam):
    # Computes dL/dmu, dL/dq, dL/ds, dL/dalpha, dL/dsh via chain rule through rasterizer [S12, unofficial]
    pass # Standard autograd through differentiable rasterizer [S12, unofficial]

def update_adam(gaussians, gradients, lr, step):
    # Applies Adam optimizer step with cosine annealing learning rate schedule [S1][S3]
    pass # Standard optimizer update [S3]

def densify_and_prune(gaussians, grad_thresh, scale_thresh, alpha_thresh):
    to_remove = []
    to_add = []
    for g in gaussians:
        grad_norm = math.sqrt(sum(x**2 for x in g['mu_grad']))
        cov_scale = math.sqrt(sum(x**2 for x in g['covariance'].flatten()))
        
        if g['alpha'] < alpha_thresh or cov_scale > scale_thresh:
            to_remove.append(g)
        elif grad_norm > grad_thresh:
            if cov_scale > scale_thresh:
                to_add.append(split_gaussian(g))
            else:
                to_add.append(clone_gaussian(g))
    # Apply removals and additions to gaussians list
    pass

def split_gaussian(g):
    # Creates two new Gaussians with covariance scaled by 0.8 [S1]
    new_g = dict(g)
    new_g['covariance'] = [x * 0.8 for x in g['covariance']]
    return new_g

def clone_gaussian(g):
    # Creates a copy of the Gaussian [S3]
    return dict(g)
```

## Subtopics

### [Physical Parameter Optimization](4111-physical-parameter-optimization.md)
Replaces SH color and opacity with physical quantities (extinction, albedo) for dynamic relighting.

### [3D Gaussian Splatting Training > Parameter-Specific Learning Rates](4276-3d-gaussian-splatting-training-parameter-specific-learning-r.md)
Uses distinct Adam learning rates for different Gaussian attribute groups to stabilize training.

### [Non-Pinhole Camera Training](6088-non-pinhole-camera-training.md)
Adapts training to non-standard camera models (fisheye, uncentered) using differentiable warping.

### [Densification Strategy](6234-densification-strategy.md)
Manages the lifecycle of Gaussians (add/remove/modify) to handle static primitive count limitations.

### [Regularization and Geometry Constraints](6269-regularization-and-geometry-constraints.md)
Adds geometric constraints to prevent over-reconstruction and floating artifacts.

### [Grendel-GS](7349-grendel-gs.md)
Out-of-core distributed optimization across multiple GPUs for large-scale scenes.

### [CLM](7351-clm.md)
Offloads Gaussian states to CPU to solve VRAM exhaustion, overlapping CPU updates with GPU rendering.

### [Base 3DGS Optimization](7549-base-3dgs-optimization.md)
Initializes geometry with explicit normal attributes for faster convergence in editable optimization.

### [3D Gaussian Splatting Implementation Details](9128-3d-gaussian-splatting-implementation-details.md)
Concrete hyperparameters, data structures, and numerical precision choices for efficient training.

### [GSP Training Loss](9156-gsp-training-loss.md)
Extends standard loss with normal consistency and anisotropy regularization for physical plausibility.

### [Wolf et al. Stereo Method](9173-wolf-et-al-stereo-method.md)
Post-processing pipeline converting 3DGS to watertight meshes via stereo depth fusion.

### [FastGS](9177-fastgs.md)
Accelerates training by regulating Gaussian count based on multi-view consistency.

### [GPS-Gaussian](9197-gps-gaussian.md)
Feed-forward generalizable 3DGS for instant novel views from sparse inputs.

### [Mini-Splatting Pipeline](9235-mini-splatting-pipeline.md)
Manages Gaussian count via densification, simplification, and depth reinitialization phases.

### [Dynamic and Temporal Modeling](9265-dynamic-and-temporal-modeling.md)
Enables reconstruction of time-varying scenes using deformation fields or temporal functions.

### [Compression and Representation Efficiency](9266-compression-and-representation-efficiency.md)
Reduces storage and memory bandwidth via quantization and redundancy reduction.

### [SLAM and Mapping](9268-slam-and-mapping.md)
Simultaneous pose estimation and mapping using Gaussian primitives.

### [Application-Specific Reconstructions](9269-application-specific-reconstructions.md)
Domain-specific adaptations for dynamic scenes, avatars, and transient occlusions.

### [Geometry and Surface Priors](9270-geometry-and-surface-priors.md)
Augments photometric loss with geometric constraints for surface consistency.

### [Neural Network and Feed-Forward Approaches](9526-neural-network-and-feed-forward-approaches.md)
Replaces iterative optimization with neural network inference for generalizable reconstruction.

### [ClipGS](9546-clipgs.md)
Real-time interactive visualization of volumetric data with dynamic clipping planes.

### [Fused Backward and Optimizer](9597-fused-backward-and-optimizer.md)
Integrates Adam optimizer step into the backward pass to reduce VRAM usage and training time.

### [Representation and Kernel Modifications](10145-representation-and-kernel-modifications.md)
Modifies the Gaussian primitive or kernel function to address shape modeling and blur handling.

### [TideGS Trajectory Ordering](10176-tidegs-trajectory-ordering.md)
Uses trajectory-aware view ordering to improve optimization stability for large scenes.

### [Gradient Computation and Back-Propagation](10202-gradient-computation-and-back-propagation.md)
Mechanisms for efficiently computing and propagating gradients through the differentiable rasterizer.

### [Validation Metric Computation & Logging](10760-validation-metric-computation-logging.md)
Computes PSNR/SSIM on novel views during training for evaluation.

### [VisibilitySplat](10927-visibilitysplat.md)
Two-stage inverse rendering with a visibility oracle for material-light decomposition.

### [MCMC-based 3D Gaussian Splatting](11914-mcmc-based-3d-gaussian-splatting.md)
Reformulates training as MCMC to enable stochastic exploration without heuristic densification.

### [3D Gaussian Splatting as Markov Chain Monte Carlo (MCMC)](11915-3d-gaussian-splatting-as-markov-chain-monte-carlo-mcmc.md)
Interprets training as sampling from a target distribution, treating structural changes as state transitions.

### [Sliced Wasserstein-based Gaussian Cloning Update](11919-sliced-wasserstein-based-gaussian-cloning-update.md)
Determines scale updates for cloned Gaussians by minimizing 1D slice integral differences.

### [Cross-Structure Collaboration Module](12071-cross-structure-collaboration-module.md)
Integrates global tri-plane and local grid features for hierarchical dense embedded features.

### [Structure-View Co-learning](12091-structure-view-co-learning.md)
Combines structural and view-dependent gradients for robust joint optimization.

### [Resource Peak Management in Full Training](20083-resource-peak-management-in-full-training.md)
Manages memory peaks during densification and image supply via deferred layout rebuilding.

### Pseudo Ground Truth Acquisition for Gaussians
A labeling pipeline that generates Gaussian-specific pseudo ground truth labels from original point cloud labels, accounting for the densification and pruning processes of 3D-GS optimization [S14, unofficial].

### Reduced Iteration Training
Reduces training iterations from the standard 30,000 to 1,000 (Neural3DVideo) or 1,500 (LongVolumetricVideo) to improve novel view synthesis by ~4 PSNR and reduce training time [S15]. Using the original 30,000 iterations on sparse data causes overfitting [S15].

### FaCT-GS Optimization Loop
Rasterizes Gaussians and compares to projection data using L1 and SSIM losses. Voxalizes a randomly sampled volume section ($32^3$) to calculate 3D total variation ($\mathcal{L}_{TV}$) as a homogeneity regularization prior. The total cost is $\mathcal{C}_{\text{total}} = \mathcal{L}_1 + \alpha_{\text{SSIM}} \mathcal{L}_{\text{SSIM}} + \alpha_{\text{TV}} \mathcal{L}_{\text{TV}}$ [S16].

### Disk-Based Training Image Loading
Loads ground truth images from disk every iteration instead of storing them in VRAM, enabling training on consumer hardware with limited VRAM for ultra-large-scale datasets, at the cost of reduced training performance [S11, unofficial].

### Sampling Gap Control
Controls the sampling rate by adjusting the sampling gap value. Increasing the gap decreases the sampling rate, which increases processing time and blurs rendering results [S17, unofficial].

### Cross-View Pruning Mechanism
A mechanism comprising a Cross-View Consistency Loss and adaptive pruning to reduce Gaussian redundancy. It selects adjacent view pairs with SSIM > 0.6 and computes a consistency loss to penalize discrepancies [S18].

### Single-view Mini-batch Strategy
Organizes data per viewpoint and samples mini-batches containing data from only a single viewpoint to improve training efficiency [S19, unofficial].

### Foreground Reconstruction (Stage 2)
Includes background Gaussians in rendering but keeps them fixed. Initializes foreground Gaussians from a filtered point cloud, confines them to a spherical volume, and optimizes them using standard loss, performing spatial pruning if they move beyond the inner radius [S20].

## Operating characteristics
*   **Time Complexity:** Training typically requires 30,000 iterations [S1]. Each iteration involves rasterization and backpropagation, which are inherently parallel operations [S4].
*   **Memory Complexity:** Memory usage scales with the number of Gaussians [S11, unofficial]. Standard implementations store the entire training dataset in VRAM, which can be prohibitive for large scenes [S11, unofficial]. Offloading methods (CLM, Grendel-GS) mitigate this [S2][S11, unofficial].
*   **Performance:** On standard datasets (e.g., Mip-NeRF 360), training takes approximately 10–20 minutes on a high-end GPU (e.g., RTX 3090/4090) [S6, unofficial]. CPU execution is ~100x slower than GPU [S5, unofficial].
*   **Strengths:** Significantly faster training and inference than NeRFs [S2, S3]. Real-time rendering capabilities [S7, unofficial]. High visual fidelity [S4].
*   **Limitations:** Prone to "floaters" (stray Gaussians) in unobserved regions [S11, unofficial]. Requires careful tuning of densification thresholds to avoid over-reconstruction or under-reconstruction [S3]. Large scenes may exceed VRAM limits without specialized memory management [S11, unofficial].
*   **When to use:** When real-time rendering and fast training are prioritized over the absolute highest geometric accuracy of implicit fields [S2].
*   **When not to use:** For scenes requiring explicit, watertight mesh geometry without post-processing [S1, S2]. For extremely large-scale scenes on hardware with limited VRAM without using offloading techniques [S11, unofficial].

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S3, S4]. It builds on the concept of radiance fields but uses explicit 3D Gaussians instead of neural networks [S7, unofficial]. The original method initializes Gaussians using sparse point clouds from SfM tools like COLMAP [S3]. The training pipeline was designed to be differentiable, allowing end-to-end optimization via gradient descent [S4]. It has since become a standard baseline for novel view synthesis and 3D reconstruction [S2].

## Sources
[S1] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
[S2] Recent advances in 3D Gaussian splatting, https://doi.org/10.1007/s41095-024-0436-y, fetched 2026-10-26
[S3] Gaussian Splatting: An Introduction, https://doi.org/10.5201/ipol.2025.566, fetched 2026-10-26
[S4] On Scaling Up 3D Gaussian Splatting Training, https://doi.org/10.1007/978-3-031-91989-3_2, fetched 2026-10-26
[S5] OpenSplat – 3D gaussian splatting in C++ with CPU and GPU support, https://github.com/pierotofy/OpenSplat, fetched 2026-10-25 (unofficial)
[S6] Show HN: Msplat – 3D Gaussian Splatting training in ~90s on M4 Max, native Metal, https://github.com/rayanht/msplat, fetched 2026-10-25 (unofficial)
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
[S17] I3DGS: Improve 3D Gaussian Splatting from Multiple Dimensions, https://arxiv.org/abs/2405.06408v1, fetched 2026-10-26 (unofficial)
[S18] SplatCo: Structure-View Collaborative Gaussian Splatting for Detail-Preserving Rendering of Large-Scale Unbounded Scenes, https://doi.org/10.48550/arXiv.2505.17951, fetched 2026-10-27
[S19] Efficient multi-view training for 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2506.12727, fetched 2026-10-26 (unofficial)
[S20] EnvMap-GS: two-stage outdoor Gaussian reconstruction with background-to-environment map baking, https://doi.org/10.1007/s00371-026-04593-w, fetched 2026-10-29
