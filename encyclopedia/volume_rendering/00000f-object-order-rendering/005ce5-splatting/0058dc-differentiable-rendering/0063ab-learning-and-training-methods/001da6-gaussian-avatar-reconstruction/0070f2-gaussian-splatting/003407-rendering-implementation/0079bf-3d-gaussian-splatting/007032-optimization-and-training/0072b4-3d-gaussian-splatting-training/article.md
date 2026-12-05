# 3D Gaussian Splatting Training

Also called: 3D Gaussian Splatting (3DGS) Training Pipeline, 3DGS Learning, 3DGS Training Pipeline, G Splats, Standard 3DGS training, ns-train splatfacto

## Overview
3D Gaussian Splatting (3DGS) Training is the iterative optimization process that adjusts the parameters of a set of 3D Gaussian primitives to minimize the difference between rendered images and ground truth views [S4][S7, unofficial]. It solves the problem of reconstructing high-fidelity, view-dependent 3D scenes from sparse 2D images by learning position, covariance, opacity, and color attributes [S12, unofficial]. Unlike NeRF-based methods which optimize a continuous neural field, 3DGS optimizes explicit geometric primitives, offering significantly faster training and real-time rendering speeds while achieving comparable image quality [S2, S3]. The method distinguishes itself through its use of adaptive density control (cloning and splitting) to dynamically manage the number of Gaussians based on reconstruction error [S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ input images with known camera poses (intrinsic matrix $K$, rotation $R_{cw}$, translation $t_{cw}$) and an initial 3D point cloud (typically from Structure-from-Motion tools like COLMAP) [S3][S12, unofficial].
*   **Outputs:** An optimized set of $M$ 3D Gaussians, each defined by mean $\mu$, covariance $\Sigma$ (derived from scale $s$ and rotation $q$), opacity $\alpha$, and spherical harmonic coefficients $c$ [S4].

**Data Structures:**
Each Gaussian $i$ is represented by the following learnable parameters [S4]:
*   **Position:** $\mu_i \in \mathbb{R}^3$ (3D coordinates).
*   **Shape:** Scale vector $s_i \in \mathbb{R}^3$ and rotation quaternion $q_i \in \mathbb{R}^4$ (unit quaternion). These define the 3D covariance matrix $\Sigma_i$ [S8, unofficial].
*   **Opacity:** $\alpha_i \in \mathbb{R}$ (scalar, typically in $[0, 1]$).
*   **Color:** Spherical Harmonic (SH) coefficients $sh_i \in \mathbb{R}^{48}$ (for degree 3, capturing 48 coefficients for view-dependent color) [S4].

**Numbered Steps:**

1.  **Initialization:**
    *   Initialize Gaussian positions $\mu$ from the input point cloud (e.g., SfM points) within normalized bounds $[-1, 1]$ [S3].
    *   Initialize scales $s$ between 0 and 1, and rotations $q$ as unit quaternions [S3].
    *   Initialize scales $s$, colors $c$, and opacities $\alpha$ via `InitAttributes()` [S3].
    *   Set iteration counter $i = 0$ [S3].

2.  **Camera Sampling:**
    *   Maintain a shuffled vector of training camera indices. When the iterator reaches the end, reshuffle and reset position before returning the next index [S6, unofficial].
    *   Select the next training camera $V$ and retrieve the corresponding ground truth image $\hat{I}$ at the current resolution [S3].

3.  **Gaussian Transformation and Projection:**
    *   For each Gaussian $i$, compute the 3D covariance matrix $\Sigma_i$ from $s_i$ and $q_i$ [S8, unofficial]:
        $$ \Sigma_i = R_i S_i S_i^T R_i^T $$
        where $R_i$ is the rotation matrix derived from $q_i$ [S8, unofficial]:
        $$ R(q) = 2 \begin{bmatrix} \frac{1}{2} - (q_j^2 + q_k^2) & q_i q_j - q_r q_k & q_i q_k + q_r q_j \\ q_i q_j + q_r q_k & \frac{1}{2} - (q_i^2 + q_k^2) & q_j q_k - q_r q_i \\ q_i q_k - q_r q_j & q_j q_k + q_r q_i & \frac{1}{2} - (q_i^2 + q_j^2) \end{bmatrix} $$
        and $S_i = \text{diag}(s_i)$ [S8, unofficial].
    *   Project $\Sigma_i$ to 2D screen space using the camera Jacobian to obtain the 2D covariance $\Sigma'_{2\times2}$ [S12, unofficial].
    *   Determine screen position $x_{v,i}$, depth $depth_{v,i}$, and coverage radius $radius_{v,i}$ for each Gaussian [S4].
    *   Compute the view-dependent color $c_{v,i}$ using the SH coefficients $sh_i$ and the viewing direction [S4].

4.  **Rendering (Rasterization):**
    *   For each pixel $p$, find all Gaussians $i$ such that $p$ lies within $radius_{v,i}$ of $x_{v,i}$ [S4].
    *   Sort intersecting Gaussians by increasing depth $depth_{v,i}$ [S4].
    *   Compute the effective opacity $\alpha'_{ij}$ for Gaussian $i$ at pixel $j$ [S12, unofficial]:
        $$ \alpha'_{ij} = g \alpha_i $$
        where $g = \exp(-0.5 \omega'_0 d_0^2 - 0.5 \omega'_2 d_1^2 - \omega'_1 d_0 d_1)$, $\omega'$ are elements of the inverse 2D covariance matrix, and $d$ are distance components from the pixel center [S12, unofficial].
    *   Compute the pixel color $\gamma_j$ via alpha compositing [S12, unofficial]:
        $$ \gamma_j = \sum_{i \in N} \alpha'_{ij} c_i \tau_{ij}, \quad \text{where } \tau_{ij} = \prod_{k=1}^{i-1} (1 - \alpha'_{kj}) $$
        where $N$ is the set of Gaussians contributing to pixel $j$ [S12, unofficial].

5.  **Loss Calculation:**
    *   Compute the loss $L$ between the rendered image $I$ and ground truth $\hat{I}$ [S3]. The standard loss combines L1 and D-SSIM (Structural Similarity) [S12, unofficial]:
        $$ L = \lambda_1 L_1 + \lambda_2 (1 - \text{SSIM}) $$
        where $L_1$ is the mean absolute error and SSIM measures structural similarity [S1][S12, unofficial]. Some implementations also include VGG or LPIPS losses [S1].

6.  **Backpropagation and Parameter Update:**
    *   Compute gradients $\nabla \mathcal{L}$ with respect to all parameters ($\mu, q, s, \alpha, sh$) using the chain rule [S12, unofficial].
    *   Update parameters using the Adam optimizer with learning rate $\eta$ [S8, unofficial].
    *   Apply a Cosine Annealing schedule for the learning rate [S1].

7.  **Adaptive Density Control (Refinement):**
    *   Perform this step periodically (e.g., every 100–500 iterations) [S3][S5, unofficial].
    *   **Pruning:** If opacity $\alpha_i < \tau_\alpha$ (e.g., 0.005) or the Gaussian is too large, remove it [S3][S8, unofficial].
    *   **Densification:** If the gradient norm of the position $\|\nabla_\mu L\|_2 > \tau_p$ (e.g., 0.0002) [S8, unofficial]:
        *   **Over-reconstruction:** If the scale norm $\|\Sigma\|_F > \tau_s$ (e.g., 0.01), split the Gaussian into two [S3][S8, unofficial]. The new covariance is scaled by 0.8 [S1].
        *   **Under-reconstruction:** If $\|\Sigma\|_F \le \tau_s$, clone the Gaussian [S3][S8, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_3dgs(cameras, ground_truth_images, initial_points, config):
    # 1. Initialization
    gaussians = []
    for point in initial_points:
        g = Gaussian()
        g.mu = point  # Initialize position from SfM
        g.s = [random.uniform(0, 1) for _ in range(3)]  # Initialize scale
        g.q = [1.0, 0.0, 0.0, 0.0]  # Initialize rotation (unit quaternion)
        g.alpha = 0.1  # Initialize opacity
        g.sh = [0.0] * 48  # Initialize SH coefficients
        gaussians.append(g)
    
    optimizer = Optimizer(gaussians.parameters(), lr=config.lr_initial)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.num_iters)
    
    # Camera iterator with shuffling
    cam_indices = list(range(len(cameras)))
    random.shuffle(cam_indices)
    cam_iter = iter(cam_indices)
    
    step = 1
    while step <= config.num_iters:
        # 2. Camera Sampling
        try:
            cam_idx = next(cam_iter)
        except StopIteration:
            random.shuffle(cam_indices)
            cam_iter = iter(cam_indices)
            cam_idx = next(cam_iter)
            
        cam = cameras[cam_idx]
        gt_image = ground_truth_images[cam_idx]
        
        # Handle resolution scaling
        if step < config.resolution_transition:
            current_res = config.low_res
        else:
            current_res = config.high_res
            
        gt_image = interpolate(gt_image, current_res)
        
        # 3. Rendering
        rendered_image = rasterize(gaussians, cam, current_res)
        
        # 4. Loss Calculation
        loss = compute_l1_ssim_loss(rendered_image, gt_image, config.ssim_weight)
        
        # 5. Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        # 6. Adaptive Density Control
        if step % config.refine_every == 0:
            densify_and_prune(gaussians, config)
            
        step += 1
        
    return gaussians

def densify_and_prune(gaussians, config):
    to_remove = []
    to_add = []
    for g in gaussians:
        # Pruning
        if g.alpha < config.opacity_threshold or frobenius_norm(g.covariance) > config.scale_threshold:
            to_remove.append(g)
            
        # Densification
        elif gradient_norm(g.mu) > config.gradient_threshold:
            if frobenius_norm(g.covariance) > config.scale_threshold:
                # Over-reconstruction: Split
                new_g = split_gaussian(g, scale_factor=0.8)
                to_add.append(new_g)
            else:
                # Under-reconstruction: Clone
                new_g = clone_gaussian(g)
                to_add.append(new_g)
                
    for g in to_remove:
        gaussians.remove(g)
    gaussians.extend(to_add)

# Helper definitions
class Gaussian:
    def parameters(self): return [self.mu, self.s, self.q, self.alpha, self.sh]

class Optimizer:
    def __init__(self, params, lr): self.params = params; self.lr = lr
    def zero_grad(self): pass
    def step(self):
        for p in self.params: p -= self.lr * gradient(p)

class CosineAnnealingLR:
    def __init__(self, optimizer, T_max): self.optimizer = optimizer; self.T_max = T_max; self.t = 0
    def step(self):
        self.t += 1
        self.optimizer.lr = self.optimizer.lr_initial * 0.5 * (1 + math.cos(math.pi * self.t / self.T_max))

def interpolate(img, res): return cv2.resize(img, res) # Standard interpolation
def rasterize(gs, cam, res): return render_loop(gs, cam, res) # Standard differentiable rasterizer
def compute_l1_ssim_loss(rendered, gt, ssim_w): return (1-ssim_w)*l1_loss(rendered, gt) + ssim_w*(1-ssim_loss(rendered, gt))
def gradient_norm(v): return math.sqrt(sum(x**2 for x in v))
def frobenius_norm(M): return math.sqrt(sum(x**2 for row in M for x in row))
def split_gaussian(g, scale_factor): 
    new_g = clone_gaussian(g)
    new_g.s = [s * scale_factor for s in g.s]
    return new_g
def clone_gaussian(g): 
    new_g = Gaussian(); new_g.mu = g.mu.copy(); new_g.s = g.s.copy(); new_g.q = g.q.copy(); new_g.alpha = g.alpha; new_g.sh = g.sh.copy(); return new_g
```

**Parameters with Typical Values:**
*   **Total Iterations:** 30,000 [S1][S5, S6, unofficial].
*   **Learning Rate:** Initial rate set by optimizer; cosine annealing schedule applied [S1].
*   **Resolution:** Low resolution 540x960 for steps < 5,000; High resolution 1080x1920 for steps >= 5,000 [S1].
*   **SH Degree:** Default 3, increased every 1,000 steps if configured [S6, S5, unofficial].
*   **Refinement Frequency:** Every 100–500 steps [S5, S6, unofficial].
*   **Opacity Threshold ($\tau_\alpha$):** 0.005 [S1][S8, unofficial].
*   **Gradient Threshold ($\tau_p$):** 0.0002 [S6, S8, unofficial].
*   **Scale Threshold ($\tau_s$):** 0.01 [S6, S8, unofficial].
*   **Max Gaussians:** 5,000,000 (default) [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **No Cameras See Points:** If filtering results in zero valid cameras, training fails [S5, unofficial].
*   **Overfitting:** Using full 30,000 iterations on sparse data can cause overfitting; reduced iterations (e.g., 1,000–1,500) may be used for specific datasets [S15].
*   **VRAM Exhaustion:** Storing all training images in VRAM can exceed GPU memory; disk-based loading is an alternative but slower [S11, unofficial].
*   **Boundary Checks:** In some variants (e.g., Sinc Splatting), ellipses outside specific bounds are skipped to prevent artifacts [S13].

## Subtopics

### [Physical Parameter Optimization](4111-physical-parameter-optimization.md)
Replaces SH color and opacity with physical quantities (extinction, albedo) for dynamic relighting.

### [3D Gaussian Splatting Training > Parameter-Specific Learning Rates](4276-3d-gaussian-splatting-training-parameter-specific-learning-r.md)
Uses distinct Adam learning rates for different Gaussian attribute groups to stabilize training.

### [Non-Pinhole Camera Training](6088-non-pinhole-camera-training.md)
Adapts training to fisheye or uncentered camera models using differentiable warping.

### [Densification Strategy](6234-densification-strategy.md)
Dynamic topology modification (cloning/splitting) to balance fidelity and memory.

### [Regularization and Geometry Constraints](6269-regularization-and-geometry-constraints.md)
Adds constraints (normal consistency, anisotropy) to prevent floating artifacts and over-reconstruction.

### [Grendel-GS](7349-grendel-gs.md)
Out-of-core distributed optimization across multiple GPUs.

### [CLM](7351-clm.md)
Offloads Gaussian states to CPU to overcome VRAM limits, overlapping computation with communication.

### [Base 3DGS Optimization](7549-base-3dgs-optimization.md)
Initializes geometry with explicit normal attributes for faster convergence in editable scenes.

### [3D Gaussian Splatting Implementation Details](9128-3d-gaussian-splatting-implementation-details.md)
Exact thresholds, iteration schedules, and numerical precision for implementation.

### [GSP Training Loss](9156-gsp-training-loss.md)
Extends standard loss with normal consistency and anisotropy regularization for physical plausibility.

### [Wolf et al. Stereo Method](9173-wolf-et-al-stereo-method.md)
Post-processing pipeline to extract watertight meshes from 3DGS using stereo depth fusion.

### [FastGS](9177-fastgs.md)
Accelerates training by regulating Gaussian count via multi-view consistency and dynamic sparse rasterization.

### [GPS-Gaussian](9197-gps-gaussian.md)
Feed-forward generalizable 3DGS for instant novel views from sparse inputs.

### [Mini-Splatting Pipeline](9235-mini-splatting-pipeline.md)
Manages Gaussian lifecycle via densification, simplification, and depth reinitialization.

### [Dynamic and Temporal Modeling](9265-dynamic-and-temporal-modeling.md)
Handles time-varying scenes via deformation fields or temporal parameterization.

### [Compression and Representation Efficiency](9266-compression-and-representation-efficiency.md)
Reduces storage and memory via quantization and primitive reduction.

### [SLAM and Mapping](9268-slam-and-mapping.md)
Jointly optimizes camera poses and Gaussian parameters for real-time mapping.

### [Application-Specific Reconstructions](9269-application-specific-reconstructions.md)
Domain-specific adaptations for humans, dynamic scenes, or non-photometric data.

### [Geometry and Surface Priors](9270-geometry-and-surface-priors.md)
Enforces SDF/UDF priors to align Gaussians with continuous surfaces.

### [Neural Network and Feed-Forward Approaches](9526-neural-network-and-feed-forward-approaches.md)
Replaces iterative optimization with neural network inference.

### [ClipGS](9546-clipgs.md)
Real-time interactive visualization of volumetric data with dynamic clipping planes.

### [Fused Backward and Optimizer](9597-fused-backward-and-optimizer.md)
Integrates Adam step into the backward pass to reduce VRAM and improve efficiency.

### [Representation and Kernel Modifications](10145-representation-and-kernel-modifications.md)
Modifies the Gaussian primitive or kernel function (e.g., negative colors, RBFs).

### [TideGS Trajectory Ordering](10176-tidegs-trajectory-ordering.md)
Uses TSP-ordered camera views to improve optimization stability.

### [Gradient Computation and Back-Propagation](10202-gradient-computation-and-back-propagation.md)
Efficient gradient calculation through differentiable rasterization.

### [Validation Metric Computation & Logging](10760-validation-metric-computation-logging.md)
Computes PSNR/SSIM on novel views during training.

### [VisibilitySplat](10927-visibilitysplat.md)
Two-stage inverse rendering with a visibility oracle for material-light decomposition.

### [MCMC-based 3D Gaussian Splatting](11914-mcmc-based-3d-gaussian-splatting.md)
Reformulates training as MCMC to replace heuristic densification.

### [3D Gaussian Splatting as Markov Chain Monte Carlo (MCMC)](11915-3d-gaussian-splatting-as-markov-chain-monte-carlo-mcmc.md)
Interprets training as sampling from a target distribution.

### [Sliced Wasserstein-based Gaussian Cloning Update](11919-sliced-wasserstein-based-gaussian-cloning-update.md)
Ensures rasterization integral conservation during cloning.

### [Cross-Structure Collaboration Module](12071-cross-structure-collaboration-module.md)
Integrates global tri-plane and local grid features for large-scale scenes.

### [Structure-View Co-learning](12091-structure-view-co-learning.md)
Jointly optimizes geometry and appearance using cross-view consistency.

### [3D Gaussian Splatting Initialization & Training Schedule](15507-3d-gaussian-splatting-initialization-training-schedule.md)
Combines LiDAR initialization with diffusion-based guidance.

### [Resource Peak Management in Full Training](20083-resource-peak-management-in-full-training.md)
Manages memory peaks during densification and image loading.

### Pseudo Ground Truth Acquisition for Gaussians
A labeling pipeline that generates Gaussian-specific pseudo ground truth labels from original point cloud labels, accounting for the densification and pruning processes of 3D-GS optimization [S14, unofficial].

### Reduced Iteration Training
Reduces training iterations from the standard 30,000 to 1,000 (Neural3DVideo) or 1,500 (LongVolumetricVideo) to prevent overfitting on sparse data, improving novel view synthesis by ~4 PSNR [S15].

### FaCT-GS Optimization Loop
Rasterizes Gaussians and compares to projection data using L1 and SSIM losses. Adds a 3D total variation loss ($\mathcal{L}_{TV}$) on a voxelized volume section for homogeneity regularization. The total cost is $\mathcal{C}_{\text{total}} = \mathcal{L}_1 + \alpha_{\text{SSIM}} \mathcal{L}_{\text{SSIM}} + \alpha_{\text{TV}} \mathcal{L}_{\text{TV}}$ [S16].

### Disk-Based Training Image Loading
Loads ground truth images from disk every iteration instead of storing them in VRAM, enabling training on ultra-large-scale datasets with limited VRAM at the cost of reduced training speed [S11, unofficial].

### Sampling Gap Control
Controls the sampling rate by adjusting a sampling gap value. Increasing the gap decreases the sampling rate, increasing processing time and blurring results [S17, unofficial].

### Cross-View Pruning Mechanism
A mechanism comprising a Cross-View Consistency Loss and adaptive pruning to reduce Gaussian redundancy. It selects adjacent view pairs with SSIM > 0.6 and penalizes discrepancies in residuals [S18].

### Single-view Mini-batch Strategy
Organizes data per viewpoint and samples mini-batches containing data from only a single viewpoint to improve training efficiency [S19, unofficial].

### Foreground Reconstruction (Stage 2)
A two-stage process where background Gaussians are fixed during optimization. Foreground Gaussians are initialized from a filtered point cloud and confined to a spherical volume, with spatial pruning applied if they move beyond the inner radius [S20].

## Operating characteristics
*   **Time Complexity:** Training typically runs for 30,000 iterations [S1]. Each iteration involves rasterization and backpropagation [S4]. Training is significantly faster than NeRFs [S2, S3].
*   **Memory Complexity:** Memory usage scales with the number of Gaussians [S4]. Standard implementations store all training images in VRAM, which can exceed GPU capacity for large scenes [S11, unofficial]. Optimizations like CLM and Grendel-GS address this [S1, S2].
*   **Measured Performance:** On the Replica dataset, SGS-SLAM achieves PSNR 34.15, SSIM 0.97, and LPIPS 0.096 [S2]. Training time varies by hardware; for example, ~90 seconds on an M4 Max [S6, unofficial], and is generally faster than NeRF-based methods [S7, unofficial].
*   **Scaling:** Scales to large scenes with distributed training (Grendel-GS) or out-of-core methods (TideGS, CLM) [S1, S2].
*   **Strengths:** Real-time rendering, fast training, high visual fidelity [S2][S7, unofficial].
*   **Limitations:** High VRAM usage for large scenes, potential for floating artifacts without regularization [S2][S11, unofficial].
*   **When to Use:** When real-time rendering and fast reconstruction are required [S2][S7, unofficial].
*   **When Not to Use:** When VRAM is extremely limited and no out-of-core methods are used, or when explicit mesh geometry is required without post-processing [S11, unofficial][S2].

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S4]. It builds on the concept of radiance fields but uses explicit 3D Gaussians instead of neural networks [S4]. The method initializes Gaussians from sparse point clouds generated by Structure-from-Motion (SfM) tools like COLMAP [S3]. It has become a standard for fast, high-quality 3D scene reconstruction and has inspired numerous variants for SLAM, compression, and dynamic scenes [S2].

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
