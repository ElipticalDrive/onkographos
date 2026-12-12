# 3D Gaussian Splatting Training

Also called: 3D Gaussian Splatting (3DGS) Training Pipeline, 3DGS Learning, 3DGS Training Pipeline, G Splats, Standard 3DGS training, ns-train splatfacto

## Overview
3D Gaussian Splatting Training is the iterative optimization process that adjusts the parameters of a set of 3D Gaussian primitives to minimize the difference between rendered images and ground truth views [S4][S7, unofficial]. It solves the problem of reconstructing high-fidelity 3D scenes from 2D images by learning position, covariance, opacity, and color attributes via differentiable rasterization [S4]. Unlike NeRF-based methods which optimize implicit fields, 3DGS training explicitly manages a discrete set of anisotropic Gaussians, offering significantly faster training and inference speeds while achieving comparable image quality [S2, S3]. The method distinguishes itself through its use of adaptive density control (pruning, splitting, and cloning) to dynamically adjust the number of primitives during optimization [S3].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ posed images (camera poses $V$ and ground truth images $\hat{I}$), and an initial point cloud (typically from Structure-from-Motion/SfM tools like COLMAP) [S3][S7, unofficial].
*   **Outputs:** A set of optimized 3D Gaussians $G = \{(\mu_i, \Sigma_i, c_i, \alpha_i)\}$, where $\mu$ is position, $\Sigma$ is covariance, $c$ is color, and $\alpha$ is opacity [S8, unofficial].

**Data Structures:**
Each 3D Gaussian $i$ is represented by four learnable parameter groups [S4]:
1.  **Position:** $\mu_i \in \mathbb{R}^3$ (3D coordinates) [S4].
2.  **Shape:** Defined by a scaling vector $s_i \in \mathbb{R}^3$ and a rotation quaternion $q_i \in \mathbb{R}^4$ (unit quaternion) [S4]. The covariance matrix $\Sigma_i$ is derived from these: $\Sigma_i = R_i S_i S_i^T R_i^T$, where $R_i$ is the rotation matrix from $q_i$ and $S_i$ is the diagonal scaling matrix [S8, unofficial].
3.  **Opacity:** $\alpha_i \in \mathbb{R}$ (scalar, typically in $[0, 1]$) [S4].
4.  **Color:** Spherical Harmonic (SH) coefficients $sh_i \in \mathbb{R}^{48}$ (for degree 3) [S4].

**Numbered Steps:**

1.  **Initialization:**
    *   Initialize Gaussian positions $\mu$ using points from an SfM point cloud or a regular grid [S3][S8, unofficial]. Positions are often normalized to bounds $[-1, 1]$ [S3].
    *   Initialize scales $s$ between 0 and 1 [S3].
    *   Initialize rotations $q$ as unit quaternions [S3].
    *   Initialize opacities $\alpha$ and SH coefficients $c$ via an initialization function (e.g., random or derived from point cloud colors) [S3][S8, unofficial].
    *   Set iteration counter $t = 0$ [S3].

2.  **Camera Sampling:**
    *   Select a training camera $V$ and its corresponding ground truth image $\hat{I}$ [S3].
    *   Cameras are typically sampled randomly or via a shuffled round-robin iterator [S6, unofficial].
    *   Determine the current resolution $R_t$ [S1]. Standard training uses a resolution schedule: low resolution (e.g., 540x960) for the first 5,000 steps, then high resolution (e.g., 1080x1920) [S1].

3.  **Differentiable Rendering (Forward Pass):**
    *   **Transformation:** For each Gaussian $i$, compute its 2D projection center $x_{v,i}$, depth $depth_{v,i}$, and coverage radius $radius_{v,i}$ in screen space [S4].
    *   **Color Computation:** Compute the view-dependent color $c_{v,i}$ using the SH coefficients $sh_i$ and the viewing direction [S4]. *Note: SH-to-RGB conversion is often computed outside the rasterizer for each Gaussian to enhance color accuracy [S1].*
    *   **Rasterization:** For each pixel $p$, identify all Gaussians intersecting $p$ (where $p$ is within $radius_{v,i}$ of $x_{v,i}$) [S4].
    *   **Alpha Compositing:** Sort intersecting Gaussians by depth [S4]. Compute pixel color $\gamma_j$ via alpha blending:
        $$ \gamma_j = \sum_{i \in N} \alpha'_{ij} c_i \tau_{ij} $$
        where $\tau_{ij} = \prod_{k=1}^{i-1} (1 - \alpha'_{kj})$ is the transmittance, and $\alpha'_{ij}$ is the effective opacity of Gaussian $i$ at pixel $j$ [S12, unofficial].

4.  **Loss Calculation:**
    *   Compute the loss $\mathcal{L}$ between the rendered image $\gamma$ and ground truth $\hat{I}$ [S3].
    *   The standard loss combines L1 loss and D-SSIM (Structural Similarity) loss [S12, unofficial]:
        $$ \mathcal{L} = \lambda_1 \mathcal{L}_1 + \lambda_2 (1 - \text{SSIM}) $$
        where $\lambda_1$ and $\lambda_2$ are weights (e.g., $\lambda_2 = 0.2$) [S1][S6, unofficial]. Some implementations also include VGG or LPIPS perceptual losses [S1].

5.  **Backpropagation:**
    *   Compute gradients $\nabla \theta$ of the loss with respect to all Gaussian parameters ($\mu, q, s, \alpha, sh$) [S12, unofficial].
    *   The gradient flow involves derivatives of pixel color with respect to effective opacity, color, and covariance elements [S12, unofficial].

6.  **Parameter Update:**
    *   Update parameters using the Adam optimizer [S3].
    *   Learning rates are typically scheduled using Cosine Annealing [S1].

7.  **Adaptive Density Control (Refinement):**
    *   Periodically (e.g., every 100–500 steps, starting after step 500), perform densification and pruning [S3][S5, unofficial].
    *   **Pruning:** Remove Gaussians with opacity $\alpha_i < \tau_\alpha$ (e.g., 0.005) or those that are too large [S1, S3].
    *   **Densification:** For Gaussians with large positional gradient norm $\|\nabla_\mu \mathcal{L}\|_2 > \tau_p$ (e.g., 0.0002) [S6, unofficial]:
        *   **Over-reconstruction:** If the covariance scale $\|\Sigma\|_F > \tau_s$ (e.g., 0.01), split the Gaussian into two [S3][S8, unofficial]. The new covariance is scaled (e.g., $\Sigma_{new} = 0.8 \Sigma$) [S1].
        *   **Under-reconstruction:** If $\|\Sigma\|_F \le \tau_s$, clone the Gaussian [S3][S8, unofficial].
    *   Densification typically stops after a certain step (e.g., 15,000 or half the total iterations) [S5, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_3dgs(cameras, ground_truth_images, initial_points, config):
    # 1. Initialization
    gaussians = []
    for point in initial_points:
        g = Gaussian()
        g.mu = point.position  # Initialize from SfM
        g.s = random_scale()   # Initialize scale between 0 and 1
        g.q = random_unit_quaternion()
        g.alpha = 0.5          # Initial opacity
        g.sh = random_sh_coeffs() # Initial SH coefficients
        gaussians.append(g)
    
    # Optimizer state
    m = {p: 0.0 for p in gaussians.parameters()}
    v = {p: 0.0 for p in gaussians.parameters()}
    lr = config.lr_initial
    
    # Camera iterator
    cam_indices = list(range(len(cameras)))
    shuffle(cam_indices)
    cam_iter = Iterator(cam_indices)
    
    # 2. Training Loop
    for step in range(1, config.num_iters + 1):
        # Camera Sampling
        cam_idx = cam_iter.next()
        camera = cameras[cam_idx]
        gt_image = ground_truth_images[cam_idx]
        
        # Resolution Schedule
        if step < 5000:
            resolution = (540, 960)
        else:
            resolution = (1080, 1920)
        
        # Downscale ground truth if necessary
        gt_image = resize(gt_image, resolution)
        
        # 3. Forward Pass (Differentiable Rendering)
        rendered_image = rasterize(gaussians, camera, resolution)
        
        # 4. Loss Calculation
        l1_loss = compute_l1(rendered_image, gt_image)
        ssim_loss = 1 - compute_ssim(rendered_image, gt_image)
        loss = config.lambda_l1 * l1_loss + config.lambda_ssim * ssim_loss
        
        # 5. Backpropagation
        zero_grad(gaussians.parameters())
        loss.backward()
        
        # 6. Parameter Update
        adam_step(gaussians.parameters(), m, v, lr, step)
        lr = cosine_annealing_lr(config.lr_initial, step, config.num_iters)
        
        # 7. Adaptive Density Control (Refinement)
        if is_refinement_iteration(step, config):
            refine_gaussians(gaussians, config)
            
    return gaussians

def refine_gaussians(gaussians, config):
    for g in gaussians:
        # Pruning
        if g.alpha < config.opacity_threshold or is_too_large(g.covariance, config.scale_threshold):
            g.mark_for_removal()
            continue
            
        # Densification based on gradient
        grad_norm = get_gradient_norm(g.mu)
        if grad_norm > config.gradient_threshold:
            if is_too_large(g.covariance, config.scale_threshold):
                # Over-reconstruction: Split
                split_gaussian(g, config.split_factor)
            else:
                # Under-reconstruction: Clone
                clone_gaussian(g)
                
    # Remove marked Gaussians
    gaussians.remove_marked()

# Helper definitions
class Gaussian:
    def parameters(self): return [self.mu, self.s, self.q, self.alpha, self.sh]
def random_scale(): return [0.5, 0.5, 0.5]
def random_unit_quaternion(): return [1.0, 0.0, 0.0, 0.0]
def random_sh_coeffs(): return [0.0] * 48
def shuffle(lst): import random; random.shuffle(lst)
class Iterator:
    def __init__(self, lst): self.lst = lst; self.idx = 0
    def next(self): val = self.lst[self.idx]; self.idx = (self.idx + 1) % len(self.lst); return val
def resize(img, res): return img # Placeholder for image scaling
def rasterize(gs, cam, res): return img # Placeholder for differentiable rasterization
def compute_l1(a, b): return sum(abs(a[i]-b[i]) for i in range(len(a)))
def compute_ssim(a, b): return 0.9 # Placeholder for SSIM
def zero_grad(params): pass
def loss_backward(): pass # Placeholder for autograd
def adam_step(params, m, v, lr, step):
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for p in params:
        m[p] = beta1 * m[p] + (1 - beta1) * p.grad
        v[p] = beta2 * v[p] + (1 - beta2) * p.grad**2
        m_hat = m[p] / (1 - beta1**step)
        v_hat = v[p] / (1 - beta2**step)
        p.data -= lr * m_hat / (v_hat**0.5 + eps)
def cosine_annealing_lr(lr_init, step, T_max): return lr_init * 0.5 * (1 + (3.14159 / T_max) * step) # Simplified
def is_refinement_iteration(step, config): return step % config.refine_every == 0
def get_gradient_norm(param): return 0.0005 # Placeholder
def is_too_large(cov, thresh): return 0.02 > thresh # Placeholder
def split_gaussian(g, factor): pass # Placeholder
def clone_gaussian(g): pass # Placeholder
```

**Parameters with Typical Values:**
*   `num_iters`: 30,000 [S1][S6, unofficial].
*   `lr_initial`: Not given in the sources.
*   `sh_degree`: 3 [S6, unofficial].
*   `sh_degree_interval`: 1,000 steps (increase SH degree) [S6, unofficial].
*   `resolution_schedule`: 3,000 steps (increase resolution) [S6, unofficial].
*   `refine_every`: 100–500 steps [S5, S6, unofficial].
*   `densify_from`: 500 steps [S5, unofficial].
*   `densify_until`: 15,000 steps or `num_iters / 2` [S5, unofficial].
*   `opacity_threshold` ($\tau_\alpha$): 0.005 [S1].
*   `gradient_threshold` ($\tau_p$): 0.0002 [S6, unofficial].
*   `scale_threshold` ($\tau_s$): 0.01 [S6, unofficial].
*   `split_factor`: 0.8 (covariance scaling) [S1].
*   `ssim_weight` ($\lambda_2$): 0.2 [S6, unofficial].

**Edge Cases and Pitfalls:**
*   **No Cameras See Points:** If filtering cameras results in zero valid cameras, training fails [S5, unofficial].
*   **Overfitting:** Using full iterations (30,000) on sparse data can cause overfitting; reduced iterations (1,000–1,500) are recommended for such cases [S15].
*   **VRAM Exhaustion:** Storing all training images in VRAM is infeasible for large scenes; disk-based loading is required [S11, unofficial].
*   **Arbitrary Pose Rendering:** Requires exactly 16 elements for the camera-to-world matrix [S6, unofficial].

## Subtopics

### [Physical Parameter Optimization](4111-physical-parameter-optimization.md)
Replaces SH color and opacity with physical quantities (extinction, albedo) for dynamic relighting.

### [3D Gaussian Splatting Training > Parameter-Specific Learning Rates](4276-3d-gaussian-splatting-training-parameter-specific-learning-r.md)
Uses distinct Adam learning rates for different Gaussian attribute groups to stabilize training.

### [Non-Pinhole Camera Training](6088-non-pinhole-camera-training.md)
Adapts training to fisheye or uncentered camera models using differentiable warping.

### [Densification Strategy](6234-densification-strategy.md)
Manages Gaussian population (splitting/cloning/pruning) to balance fidelity and memory.

### [Regularization and Geometry Constraints](6269-regularization-and-geometry-constraints.md)
Adds geometric consistency losses to prevent over-reconstruction and artifacts.

### [Grendel-GS](7349-grendel-gs.md)
Out-of-core distributed optimization across multiple GPUs.

### [CLM](7351-clm.md)
Offloads Gaussian states to CPU to overcome VRAM limits, overlapping computation with communication.

### [Base 3DGS Optimization](7549-base-3dgs-optimization.md)
Initializes geometry attributes with explicit normals for faster convergence.

### [3D Gaussian Splatting Implementation Details](9128-3d-gaussian-splatting-implementation-details.md)
Concrete hyperparameters, data structures, and low-level implementation choices.

### [GSP Training Loss](9156-gsp-training-loss.md)
Extends standard loss with normal consistency and anisotropy regularization.

### [Wolf et al. Stereo Method](9173-wolf-et-al-stereo-method.md)
Post-processing pipeline to extract watertight meshes from 3DGS.

### [FastGS](9177-fastgs.md)
Accelerates training by regulating Gaussian count based on multi-view consistency.

### [GPS-Gaussian](9197-gps-gaussian.md)
Feed-forward method for instant novel view synthesis from sparse views.

### [Mini-Splatting Pipeline](9235-mini-splatting-pipeline.md)
Manages Gaussian lifecycle via densification, simplification, and depth reinitialization.

### [Dynamic and Temporal Modeling](9265-dynamic-and-temporal-modeling.md)
Handles time-varying scenes via deformation fields or temporal functions.

### [Compression and Representation Efficiency](9266-compression-and-representation-efficiency.md)
Reduces storage and memory via quantization or pruning.

### [SLAM and Mapping](9268-slam-and-mapping.md)
Jointly optimizes camera poses and Gaussian parameters for real-time mapping.

### [Application-Specific Reconstructions](9269-application-specific-reconstructions.md)
Adapts training for domains like humans or dynamic scenes.

### [Geometry and Surface Priors](9270-geometry-and-surface-priors.md)
Integrates distance fields or meshes to enforce surface consistency.

### [Neural Network and Feed-Forward Approaches](9526-neural-network-and-feed-forward-approaches.md)
Replaces iterative optimization with neural inference.

### [ClipGS](9546-clipgs.md)
Real-time interactive visualization with dynamic clipping planes.

### [Fused Backward and Optimizer](9597-fused-backward-and-optimizer.md)
Integrates Adam step into the backward pass to reduce VRAM and time.

### [Representation and Kernel Modifications](10145-representation-and-kernel-modifications.md)
Alters the Gaussian primitive or kernel function (e.g., Sinc splatting).

### [Gradient Computation and Back-Propagation](10202-gradient-computation-and-back-propagation.md)
Details on computing derivatives through the rasterizer.

### [Validation Metric Computation & Logging](10760-validation-metric-computation-logging.md)
Computes PSNR/SSIM on novel views during training.

### [VisibilitySplat](10927-visibilitysplat.md)
Two-stage inverse rendering with a visibility oracle for material decomposition.

### [MCMC-based 3D Gaussian Splatting](11914-mcmc-based-3d-gaussian-splatting.md)
Reformulates training as MCMC to avoid heuristic densification.

### [3D Gaussian Splatting as Markov Chain Monte Carlo (MCMC)](11915-3d-gaussian-splatting-as-markov-chain-monte-carlo-mcmc.md)
Interprets training as sampling from a target distribution.

### [Sliced Wasserstein-based Gaussian Cloning Update](11919-sliced-wasserstein-based-gaussian-cloning-update.md)
Ensures integral conservation during cloning via 1D slices.

### [Cross-Structure Collaboration Module](12071-cross-structure-collaboration-module.md)
Integrates global tri-plane and local grid features for large-scale scenes.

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
Rasterizes Gaussians and compares to projection data using L1 and SSIM losses [S16]. Adds a 3D total variation ($\mathcal{L}_{TV}$) regularization prior on a voxelized volume section ($32^3$) to enforce homogeneity [S16]. The total cost is $\mathcal{C}_{\text{total}} = \mathcal{L}_1 + \alpha_{\text{SSIM}} \mathcal{L}_{\text{SSIM}} + \alpha_{\text{TV}} \mathcal{L}_{\text{TV}}$ [S16].

### Disk-Based Training Image Loading
Loads ground truth images from disk every iteration instead of storing them in VRAM, enabling training on consumer hardware for ultra-large-scale datasets at the cost of reduced training performance [S11, unofficial].

### Cross-View Pruning Mechanism
Uses a Cross-View Consistency Loss ($L_{CVC}$) to penalize discrepancies between residuals of paired views (SSIM > 0.6) [S17]. Prunes Gaussians based on depth/distance consistency metrics to reduce redundancy [S17].

### Foreground Reconstruction (Stage 2)
A two-stage process where background Gaussians are fixed and included in rendering, while foreground Gaussians are initialized from a filtered point cloud and confined to a spherical volume. Foreground Gaussians are optimized and pruned if they move beyond the inner radius [S18].

## Operating characteristics
*   **Time Complexity:** Training typically runs for 30,000 iterations [S1]. Each iteration involves rasterization and backpropagation, which are parallelizable on GPUs [S4].
*   **Memory Complexity:** Memory usage scales with the number of Gaussians and the number of training images stored in VRAM [S11, unofficial]. Standard implementations store all images in VRAM, which limits scalability [S11, unofficial]. Optimizations like CLM and Grendel-GS reduce this by offloading or distributing data [S2, S4].
*   **Measured Performance:** On the Replica dataset, SGS-SLAM achieves PSNR 34.15, SSIM 0.97, and LPIPS 0.096 [S2]. Training is significantly faster than NeRFs [S2][S7, unofficial].
*   **Scaling:** Scales to large scenes via hierarchical structures (e.g., Grendel-GS) or out-of-core loading [S4][S11, unofficial].
*   **Strengths:** Fast training and real-time rendering compared to NeRFs [S2][S7, unofficial]. High-fidelity reconstruction [S7, unofficial].
*   **Limitations:** High VRAM usage for large scenes [S11, unofficial]. Potential for "floaters" or over-reconstruction if densification is not controlled [S2].
*   **When to Use:** When real-time rendering and fast training are required for static or slowly changing scenes [S2].
*   **When Not to Use:** For scenes requiring explicit geometric meshes without post-processing [S1], or when VRAM is severely constrained without offloading techniques [S11, unofficial].

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in 2023 [S3, S4]. It builds on the concept of radiance fields but uses explicit Gaussian primitives instead of implicit neural networks [S7, unofficial]. The method was designed to address the slow training and rendering speeds of NeRFs [S7, unofficial]. Initial positions are typically derived from Structure-from-Motion (SfM) tools like COLMAP [S3, S4]. The training pipeline leverages differentiable rasterization to optimize Gaussian parameters end-to-end [S4].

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
