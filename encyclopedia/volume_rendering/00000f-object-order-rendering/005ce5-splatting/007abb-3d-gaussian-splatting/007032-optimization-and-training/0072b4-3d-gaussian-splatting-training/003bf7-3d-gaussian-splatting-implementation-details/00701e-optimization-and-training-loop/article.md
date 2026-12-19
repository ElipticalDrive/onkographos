# Optimization and Training Loop

Also called: Spectral-GS Optimization Loop

## Overview
The optimization and training loop for 3D Gaussian Splatting (3DGS) is an iterative gradient-based process that minimizes the photometric difference between rendered images and ground-truth photographs by adjusting the parameters of a set of 3D Gaussians [G]. It differs from non-differentiable methods by using gradient descent to simultaneously update millions of parameters based on the differentiable rasterizer's output, rather than relying on blind search or Monte Carlo sampling [G].

## How it works
The standard training loop alternates between differentiable rendering, loss computation, and parameter updates, interspersed with periodic densification and pruning steps to manage Gaussian density [G].

### Inputs and Outputs
*   **Inputs:** A set of $N$ 3D Gaussians, each defined by mean $\mu \in \mathbb{R}^3$, covariance $\Sigma \in \mathbb{R}^{3 \times 3}$ (or rotation $R$ and scale $S$), opacity $o \in [0, 1]$, and spherical harmonic coefficients $c$ for view-dependent color [G]. A set of camera poses and intrinsics [G].
*   **Outputs:** Optimized Gaussian parameters $\{\mu, \Sigma, o, c\}$ and a rendered image $\hat{I}$ [G].

### Data Structures
*   **Gaussian Set:** A list or array of Gaussian primitives [G]. Each primitive stores:
    *   $\mu$: 3 floats (position) [G].
    *   $\Sigma$: 6 floats (symmetric positive-definite matrix, often parameterized by rotation quaternion and scale vector) [G].
    *   $o$: 1 float (opacity) [G].
    *   $c$: $K \times 3$ floats (SH coefficients, where $K$ depends on the current SH order) [G].
*   **Gradients:** Parallel arrays or structures storing $\nabla_\mu L, \nabla_\Sigma L, \nabla_o L, \nabla_c L$ for each Gaussian [G].

### Numbered Steps
1.  **Initialization:** Initialize Gaussians from Structure-from-Motion (SfM) points. Assign initial opacity, scale, rotation, and SH coefficients (typically order 0) [G].
2.  **Iteration Loop:** For iteration $i = 1$ to $T$:
    a.  **Camera Sampling:** Randomly select a training image (camera pose and intrinsics) [G].
    b.  **Rasterization:** Render the scene using the differentiable Gaussian rasterizer to produce image $\hat{I}$. This involves sorting Gaussians by depth, projecting them to screen space, and compositing colors based on opacity [G].
    c.  **Loss Computation:** Compute the loss $L$ between the rendered image $\hat{I}$ and the ground-truth image $I$. The standard loss is a weighted combination of L1 loss and D-SSIM [S6, unofficial]:
        $$ L = (1 - \lambda) L_1(I, \hat{I}) + \lambda L_{D-SSIM}(I, \hat{I}) $$
        where $\lambda \in [0, 1]$ is a hyperparameter [S6, unofficial].
    d.  **Backpropagation:** Compute gradients $\nabla L$ with respect to all Gaussian parameters ($\mu, \Sigma, o, c$) via automatic differentiation through the rasterizer [G].
    e.  **Parameter Update:** Update parameters using an optimizer (typically Adam) [G].
    f.  **Densification and Pruning (Periodic):** Every $C$ iterations (e.g., 100 or 1000), perform density control:
        i.  **Pruning:** Remove Gaussians with opacity below a threshold $\epsilon_o$ or invalid spectral properties [S1].
        ii. **Densification:** For Gaussians with high gradient magnitude $\|\nabla_{\mu_{proj}} L\|_F > \tau_{loss}$:
            *   If the projected radius $\rho(\Sigma) > \tau_{radius}$, **Split** the Gaussian into two [S1].
            *   Otherwise, **Clone** the Gaussian [S1].
        iii. **Spectral Densification:** If spectral entropy $H(\Sigma) < \tau_{spectral}$, apply spectral-based splitting [S1].
    g.  **SH Order Increment:** Gradually increase the spherical harmonic order for all Gaussians according to a predefined schedule (e.g., from order 0 to 3) [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_loop(gaussians, images, cameras, num_iterations, densify_interval, lambda_sh):
    optimizer_state = {"lr": 1e-3, "step": 0}
    
    for i in range(1, num_iterations + 1):
        cam = cameras[i % len(cameras)]
        gt_image = images[i % len(images)]
        
        rendered_image = rasterize(gaussians, cam)
        loss_l1 = mean_absolute_error(rendered_image, gt_image)
        loss_dssim = compute_dssim(rendered_image, gt_image)
        loss = (1 - lambda_sh) * loss_l1 + lambda_sh * loss_dssim
        
        gradients = compute_gradients(loss, gaussians)
        gaussians = apply_optimizer_step(gaussians, gradients, optimizer_state)
        
        if i % densify_interval == 0:
            new_gaussians = []
            for g in gaussians:
                if g.opacity < epsilon_o or is_invalid_spectrum(g.opacity, g.covariance):
                    continue
                    
                grad_norm = frobenius_norm(g.gradient_mean_projected)
                if grad_norm > tau_loss:
                    proj_radius = compute_radius(g.covariance)
                    if proj_radius > tau_radius:
                        new_gaussians.extend(loss_based_split_gaussian(g))
                    else:
                        new_gaussians.append(loss_based_clone_gaussian(g))
                else:
                    new_gaussians.append(g)
                    
                if spectral_entropy(g.covariance) < tau_spectral:
                    new_gaussians.extend(spectral_based_split_gaussian(g))
            gaussians = new_gaussians
            
        if i in sh_increment_schedule:
            gaussians = increase_sh_order(gaussians)
            
    return gaussians

def rasterize(gaussians, cam):
    projected = [project_2d(g, cam) for g in gaussians]
    sorted_gaussians = sorted(projected, key=lambda g: g.depth)
    return composite_alpha_blend(sorted_gaussians)

def composite_alpha_blend(sorted_gaussians):
    image = [[0.0, 0.0, 0.0] for _ in range(cam.width * cam.height)]
    for g in sorted_gaussians:
        color = evaluate_sh(g.sh, cam.view_dir)
        alpha = evaluate_gaussian_2d(g.cov_2d, g.mu_2d)
        image = [blend_pixel(p, color, alpha) for p in image]
    return image

def evaluate_gaussian_2d(cov_2d, mu_2d):
    return exp(-0.5 * (mu_2d - mu_2d).T @ inv(cov_2d) @ (mu_2d - mu_2d))

def is_invalid_spectrum(opacity, covariance):
    return opacity <= 0.0 or not is_positive_definite(covariance)

def frobenius_norm(matrix):
    return sqrt(sum(x**2 for row in matrix for x in row))

def compute_radius(covariance):
    eigenvalues = eigvals(covariance)
    return sqrt(max(eigenvalues))

def spectral_entropy(covariance):
    eigenvalues = eigvals(covariance)
    p = eigenvalues / sum(eigenvalues)
    return -sum(p * log(p + 1e-8))

def loss_based_split_gaussian(g):
    return [clone_gaussian(g, offset=0.1), clone_gaussian(g, offset=-0.1)]

def loss_based_clone_gaussian(g):
    return clone_gaussian(g, offset=0.0)

def spectral_based_split_gaussian(g):
    return [clone_gaussian(g, offset=0.05), clone_gaussian(g, offset=-0.05)]

def increase_sh_order(gaussians):
    for g in gaussians:
        g.sh_order += 1
        g.sh = g.sh + [0.0] * (3 * (g.sh_order + 1)**2 - len(g.sh))
    return gaussians

def clone_gaussian(g, offset):
    new_g = copy(g)
    new_g.mu += offset
    return new_g
```

### Parameters and Typical Values
*   $\lambda$ (L1/SSIM balance): Typically 0.2 [S6, unofficial].
*   $\epsilon_o$ (Opacity threshold for pruning): Typically $10^{-5}$ [S1].
*   $\tau_{loss}$ (Gradient threshold for densification): Varies by scene, often derived from gradient statistics [S1].
*   $\tau_{radius}$ (Radius threshold for split vs. clone): Typically related to the screen-space radius threshold [S1].
*   $\tau_{spectral}$ (Spectral entropy threshold): Specific to Spectral-GS [S1].
*   SH Order Schedule: Starts at 0, increments to 1, 2, 3 at specific iteration counts (e.g., 5k, 15k, 30k) [G].

### Edge Cases and Pitfalls
*   **Gradient Collision:** Gradients from different viewpoints may cancel each other, preventing large Gaussians from splitting, leading to blur [S4].
*   **Needle-like Artifacts:** Caused by anisotropic Gaussians with high aspect ratios. Spectral-GS mitigates this by enforcing spectral entropy constraints [S1].
*   **Vanishing Gradients:** Weakly contributing Gaussians may not receive sufficient gradient updates. Uncertainty-guided residual learning can mitigate this [S1, sibling].
*   **Precision:** Floating-point precision in rasterization can affect gradient accuracy, especially for small Gaussians [S1].

## Subtopics

### [3D Gaussian Splatting Training Loop](15139-3d-gaussian-splatting-training-loop.md)
The core iterative optimization process minimizing photometric difference via gradient descent. Sets itself apart by using standard differentiable rasterization without specialized sampling or regularization. Choose for baseline high-fidelity reconstruction.

### [TurboGS](15697-turbogs.md)
Error-guided training framework using tile-wise sparse pixel sampling and Levenberg-Marquardt solver. Sets itself apart by dynamically focusing computation on perceptually informative pixels. Choose when training speed is critical and fine details are preserved via sparse supervision.

### [Error-Guided Sparse Pixel Sampling](15708-error-guided-sparse-pixel-sampling.md)
Restricts loss evaluation to a sparse subset of pixels per tile to focus on challenging regions. Sets itself apart from dense rasterization by skipping well-reconstructed areas. Choose to reduce redundant gradient computation.

### [Multi-View Regulated Gaussian Splatting](15783-multi-view-regulated-gaussian-splatting.md)
Aggregates gradients from multiple views to enforce multi-view coherence. Sets itself apart from single-view updates by reducing gradient variance. Choose when viewpoint consistency is paramount.

### [Mip-Splatting Training Loop & Evaluation Pipeline](17975-mip-splatting-training-loop-evaluation-pipeline.md)
Extends 3DGS with subpixel-aware rendering and hybrid loss to mitigate aliasing. Sets itself apart by introducing explicit subpixel jittering and specific SH degree schedules. Choose for high-resolution rendering without artifacts.

### [Distributed 3DGS Training Loop with Adaptive Workload Division](18650-distributed-3dgs-training-loop-with-adaptive-workload-divisi.md)
Distributed training workflow with adaptive workload division across GPUs. Sets itself apart from standard gradient accumulation by optionally scaling gradients by batch size. Choose for large-scale scenes requiring multi-GPU scaling.

### [Sparse SH Order Increment](18689-sparse-sh-order-increment.md)
Selectively assigns higher-order SH coefficients to reduce memory and storage. Sets itself apart from full-order initialization by promoting Gaussians based on view-dependent error. Choose when memory footprint is a constraint.

### [Gaussian Splatting Training with SDS Loss](18710-gaussian-splatting-training-with-sds-loss.md)
Uses Score Distillation Sampling (SDS) from Stable Diffusion for text/sparse-view reconstruction. Sets itself apart from supervised RGB training by leveraging diffusion priors. Choose when ground-truth images are unavailable.

### [Regression-based FisherRF](18747-regression-based-fisherrf.md)
Uses meta-regression to predict pixel-wise uncertainty from Gaussian parameter variances. Sets itself apart from direct variance summation by grouping parameters into feature maps. Choose for uncertainty-aware optimization.

### [Loss Function Design](19337-loss-function-design.md)
Defines objective functions including L1, SSIM, and regularization terms. Sets itself apart from scheduling/parallelization by focusing on mathematical error metrics. Choose to tailor optimization behavior to specific scene properties.

### [Geometric Initialization](19797-geometric-initialization.md)
Initializes Gaussians from CAD mesh surfaces instead of SfM points. Sets itself apart by enforcing strict adherence to known geometry. Choose when CAD data is available and surface fidelity is critical.

### [Immediate 3D Gaussian Splat Reconstruction](20247-immediate-3d-gaussian-splat-reconstruction.md)
Streaming pipeline for real-time reconstruction from unordered images with loop closure. Sets itself apart from batch methods by integrating SLAM-like features directly into optimization. Choose for incremental, pose-free reconstruction.

### [Active View Selection and Residual Learning for 3DGS](20899-active-view-selection-and-residual-learning-for-3dgs.md)
Combines active view selection with residual learning for sparse views. Sets itself apart by using hash-based candidate restriction for Fisher uncertainty. Choose when training from highly sparse input views.

### [Uncertainty-Guided Residual Learning for 3DGS](20901-uncertainty-guided-residual-learning-for-3dgs.md)
Targets supervision toward uncertain Gaussians to mitigate vanishing gradients. Sets itself apart from stochastic dropout by explicitly reinforcing under-optimized regions. Choose to improve convergence in weakly supervised areas.

### [Submap-based Gaussian SLAM Mapping](21005-submap-based-gaussian-slam-mapping.md)
Manages incremental construction via localized submaps in a SLAM framework. Sets itself apart by partitioning the scene and triggering model resets on new submaps. Choose for large-scale SLAM applications.

### [3D Gaussian Splatting Optimization](22286-3d-gaussian-splatting-optimization.md)
General training procedure converting random initialization to high-fidelity radiance field. Sets itself apart from implicit neural fields by using differentiable Gaussian rasterization. Choose for fast, high-quality novel view synthesis.

### [Gradient Modification](22461-gradient-modification.md)
Adjusts backpropagated gradients to address vanishing gradients or discontinuities. Sets itself apart from standard training by intercepting the backward pass. Choose to stabilize convergence in complex scenes.

### [Pose and Camera Optimization](23423-pose-and-camera-optimization.md)
Estimates camera extrinsics and handles photometric inconsistencies within the optimization loop. Sets itself apart by jointly optimizing poses alongside Gaussian attributes. Choose for casual captures or monocular sequences.

### [EntropyGS](24563-entropygs.md)
Learning-free entropy coding for compression, not a training loop variant. Sets itself apart by operating as an independent plug-in on static Gaussian sets. Choose for post-training model compression.

### [Rate-Adaptive Visual Encoding (RAVE)](24564-rate-adaptive-visual-encoding-rave.md)
Compression framework enabling continuous rate-distortion interpolation. Sets itself apart from fixed-rate methods by using local context-aware gradient ranking. Choose when flexible bitrate control is needed without retraining.

### [Training Schedule and Resolution](24566-training-schedule-and-resolution.md)
Details on resolution scaling and iteration schedules. Sets itself apart from hierarchical feature learning by adjusting output resolution only. Choose to accelerate training and improve convergence.

### DiffGS Framework
Applies an optimization process during Gaussian extraction to optimize Gaussians to exact locations [S2]. Uses a truncation function $\lambda$ when modeling GauPF (Gaussian Probability Function) and a projection function $\tau$ (either $\tau(x) = e^{-x}$ or linear) [S2]. Achieves PSNR 34.01, SSIM 0.9879, LPIPS 0.0149 with 350K Gaussians on ShapeNet [S2].

### PyGS Optimization
Uses a combined MSE and SSIM loss: $L = \lambda \cdot \text{MSE}(C, \hat{C}) + (1 - \lambda) \cdot \text{SSIM}(C, \hat{C})$ [S3, unofficial]. Applies splitting and cloning strategies from 3DGS, retaining newly split/cloned Gaussians in their original level and cluster [S3, unofficial]. Routinely reassesses and reassigns levels of Gaussians based on scales to preserve multi-scale characteristics [S3, unofficial].

### Frequency-Spectrum Regularization
Uses differences in frequency spectra of rendered and reference images to progressively regularize the model from coarse, low-frequency structures to fine, high-frequency details [S4].

### SuGaR Pipeline
A pipeline to extract meshes from 3DGS and build hybrid representations [S5, unofficial]. Steps: 1. Short vanilla 3DGS optimization (7k iterations) [S5, unofficial]. 2. SuGaR optimization (align Gaussians with surface) [S5, unofficial]. 3. Mesh extraction [S5, unofficial]. 4. SuGaR refinement (refine Gaussians and mesh together) [S5, unofficial]. 5. Textured mesh extraction (Optional) [S5, unofficial].

### C LUNO GS
A compact framework for Language 3DGS combining semantics-aware Gaussian sparsification and attribute vector quantization in a unified constrained objective [S6, unofficial]. Solves via alternating primal-dual procedure: 1) Primal Update (differentiable scene optimization), 2) Sparsification Update (cardinality projection on opacities), 3) Vector Quantization Update (quantization of attributes), 4) Dual Update (Lagrange multiplier updates) [S6, unofficial]. Uses rendering loss $L_{RGB} = (1 - \lambda)L_1 + \lambda L_{D-SSIM}$ [S6, unofficial].

### Gaussian Optimization with Photometric Gradients
Refines spherical harmonic coefficients and Gaussian structures using visual-derived photometric gradients to enhance photorealism and density [S7]. Optimizes SH coefficients using photometric gradients from captured images and refines LiDAR Gaussian structures with images from various perspectives [S7].

### Opacity Sparsity Loss
Modifies the training loss by adding an L1 sparsity term on opacity to encourage lower opacity values, facilitating effective culling [S8]. Applied every 1000 iterations during optimization [S8].

## Operating characteristics
*   **Time Complexity:** $O(N \cdot M)$ per iteration, where $N$ is the number of Gaussians and $M$ is the number of pixels/tiles. Densification adds overhead proportional to the number of Gaussians being split/cloned [G].
*   **Memory Complexity:** $O(N \cdot K)$, where $K$ is the number of SH coefficients. Memory usage grows with densification [G].
*   **Measured Performance:** Standard 3DGS training takes minutes to hours depending on scene size and resolution [G]. TurboGS accelerates optimization by focusing on perceptually informative pixels [S1, sibling].
*   **Strengths:** Fast convergence compared to NeRFs, high-quality rendering, differentiable end-to-end optimization [G].
*   **Limitations:** High memory usage for large scenes, potential for artifacts (needle-like, blur) without regularization, sensitivity to initialization and hyperparameters [G].
*   **When to Use:** When high-fidelity novel view synthesis is required from a set of images, and computational resources allow for GPU-based optimization [G].

## Background
The method builds on the differentiable rasterization of 3D Gaussians [G]. Subsequent works have extended the basic loop with various regularization and densification techniques [S1][S3, unofficial][S4][S5, S6, unofficial][S7, S8].

## Sources
[S1] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
[S2] DiffGS: Functional Gaussian Splatting Diffusion, https://arxiv.org/abs/2410.19657v2, fetched 2026-10-26
[S3] PyGS: Large-scale Scene Representation with Pyramidal 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2405.16829, fetched 2026-10-26 (unofficial)
[S4] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
[S5] Anttwo/SuGaR, https://github.com/Anttwo/SuGaR, fetched 2026-10-26 (unofficial)
[S6] ClunoGS: Compact Language 3D Gaussian Splatting via Unified Optimization, https://arxiv.org/abs/2610.30013, fetched 2026-10-26 (unofficial)
[S7] LIV-GaussMap: LiDAR-Inertial-Visual Fusion for Real-Time 3D Radiance Field Map Rendering, https://doi.org/10.1109/lra.2024.3400149, fetched 2026-10-26
[S8] Reducing the Memory Footprint of 3D Gaussian Splatting, https://doi.org/10.1145/3651282, fetched 2026-10-26
