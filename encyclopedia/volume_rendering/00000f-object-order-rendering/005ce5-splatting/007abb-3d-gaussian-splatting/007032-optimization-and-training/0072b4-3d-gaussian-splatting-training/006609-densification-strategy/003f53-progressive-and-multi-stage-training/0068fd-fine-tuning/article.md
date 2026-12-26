# Fine-tuning

Also called: 3DGS Fine-tuning, Fine-tuning Strategy, Gaussian Splatting Fine-tuning, Per-scene optimization

## Overview
Fine-tuning in 3D Gaussian Splatting (3DGS) refers to optimizing a pre-initialized or pre-trained Gaussian representation against a specific target scene or visual mode to achieve high-fidelity reconstruction or stylization [S1, S3][S4, unofficial][S5]. It bridges the gap between coarse, generative, or sparse initializations and the detailed requirements of novel view synthesis [S3]. Unlike standard training from random or sparse SfM points, fine-tuning leverages existing geometric or appearance priors, treating the optimization as a per-scene refinement task [S1]. It sets itself apart from sibling methods like [Hybrid Coarse-to-Fine Strategy](7173-hybrid-coarse-to-fine-strategy.md) by focusing on optimizing a single, already-formed representation rather than a hierarchical construction process, and from [Curriculum Learning with Slice and Voxel Supervision](12921-curriculum-learning-with-slice-and-voxel-supervision.md) by typically operating directly in image space rather than voxel space [S1][S4, unofficial].

## How it works
The fine-tuning process adapts depending on the initialization source (generative model, sparse point cloud, or stylized image) and the target domain (photorealistic reconstruction or artistic style). The general workflow initializes a set of 3D Gaussians, renders them to generate supervision signals, and optimizes the Gaussian parameters using differentiable rasterization.

### Inputs and Outputs
*   **Inputs:**
    *   Initial 3D Gaussian set $G_0$ derived from a feed-forward generative model, a point cloud converted to a voxel representation and mesh, or a physical volume [S1, S3][S4, unofficial].
    *   Target images $I_{target}$ consisting of scanned color frames, rendered novel views, or stylized images [S1, S3][S4, unofficial][S5].
    *   Camera poses $P$ corresponding to the target images, often predefined novel poses for generative initialization [S1, G].
*   **Outputs:**
    *   Optimized 3D Gaussian set $G_{final}$ with refined geometry and appearance [S1, S3][S4, unofficial].

### Data Structures
The core data structure is the set of 3D Gaussians $G = \{g_i\}_{i=1}^N$. Each Gaussian $g_i$ is defined by:
*   Mean position $\mu_i \in \mathbb{R}^3$ [S3].
*   Covariance matrix $\Sigma_i \in \mathbb{R}^{3 \times 3}$, parameterized by a rotation matrix $R_i \in SO(3)$ and a scaling vector $s_i \in \mathbb{R}^3$ such that $\Sigma_i = R_i S_i S_i^T R_i^T$ where $S_i = \text{diag}(s_i)$ [S3][S4, unofficial].
*   Opacity $\alpha_i \in [0, 1]$ [S3][S4, unofficial].
*   Spherical Harmonics (SH) coefficients $c_{i, l, m}$ for view-dependent color appearance, where $l$ is the degree and $m$ is the order [G].

### Steps
1.  **Initialization:** If starting from a generative model (e.g., EVolSplat), predict a set of 3D Gaussian primitives via a direct feed-forward process where geometry and color attributes are generated [S3]. If starting from a point cloud, convert points to a voxel representation using volume density samples along rays, reconstruct the mesh using marching cubes, and predict vertex colors from rendered nearest novel views using predefined poses [S1]. If performing image-space fine-tuning for volumes, generate multiple radiance fields $RF_h$ using transfer functions $TF_h$ applied to a physical field $F$ [S4, unofficial].
2.  **Rendering:** Render the current Gaussian set $G_t$ to image space using differentiable Gaussian splatting [S3][S4, unofficial]. For volume fine-tuning, render 64 images through volumetric integration for each radiance field $RF_h$ to provide supervision data [S4, unofficial].
3.  **Loss Computation:** Compute the image-space loss $\mathcal{L}$ between the rendered image $I_{rendered}$ and the target image $I_{target}$ [S4, unofficial]. Generative fine-tuning optimizes the reconstructed mesh using the rendering loss $L_{color}$ supervised by scanned color frames [S1]. The total loss combines color, SSIM, and entropy terms: $\mathcal{L} = \lambda_{color} \mathcal{L}_{color} + \lambda_{ssim} \mathcal{L}_{SSIM} + \lambda_e \mathcal{L}_{entropy}$ [S3].
4.  **Optimization:** Backpropagate the loss to update the Gaussian parameters $\mu_i, \Sigma_i, \alpha_i, c_{i,l,m}$ [S1, S3][S4, unofficial]. Use an optimizer such as Adam with a learning rate typically around $1 \times 10^{-3}$ [S3]. Enable growing (splitting/cloning) and pruning of 3D primitives during fine-tuning to adapt density and reduce redundancy from initial feed-forward predictions [S3]. For multi-mode volume fine-tuning, update the Gaussian set $G_h$ for each mode $h$ independently [S4, unofficial].
5.  **Post-Processing (Optional):** Concatenate Gaussians $G_h$ from different modes for global rendering or render them separately for local visibility [S4, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fine_tune_gaussians(initial_gaussians, target_images, camera_poses, num_iterations):
    """
    Fine-tune 3D Gaussian Splatting representation.
    
    Args:
        initial_gaussians: List of Gaussian objects with pos, cov, opacity, sh_coeffs.
        target_images: List of target RGB images.
        camera_poses: List of camera pose matrices.
        num_iterations: Number of optimization steps.
        
    Returns:
        optimized_gaussians: Refined list of Gaussian objects.
    """
    gaussians = [g.copy() for g in initial_gaussians]
    # Initialize Adam optimizer state
    m = [0.0] * len(gaussians)
    v = [0.0] * len(gaussians)
    t = 0
    lr = 1e-3
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    
    for step in range(num_iterations):
        t += 1
        # 1. Sample target image and pose
        idx = step % len(target_images)
        target_img = target_images[idx]
        pose = camera_poses[idx]
        
        # 2. Render current Gaussians
        rendered_img = rasterize(gaussians, pose)
        
        # 3. Compute Loss
        l1_loss = mean(abs(rendered_img - target_img))
        ssim_loss = 1.0 - structural_similarity(rendered_img, target_img)
        entropy_loss = compute_entropy(gaussians)
        total_loss = l1_loss + 0.2 * ssim_loss + 0.1 * entropy_loss
        
        # 4. Backpropagate and Update
        grads = compute_gradients(gaussians, total_loss)
        for i, g in enumerate(gaussians):
            m[i] = beta1 * m[i] + (1 - beta1) * grads[i]
            v[i] = beta2 * v[i] + (1 - beta2) * grads[i]**2
            m_hat = m[i] / (1 - beta1**t)
            v_hat = v[i] / (1 - beta2**t)
            g.pos -= lr * m_hat / (sqrt(v_hat) + eps)
            # Update covariance, opacity, and SH coefficients similarly
        
        # 5. Densification
        if step % 100 == 0:
            gaussians = densify_and_prune(gaussians, threshold=0.01)
            
    return gaussians

def volume_fine_tuning(physical_field, transfer_functions):
    """
    Fine-tune Gaussians for specific visual modes in a volume.
    
    Args:
        physical_field: 3D volume data.
        transfer_functions: List of TFs, each non-zero in specific intervals.
        
    Returns:
        List of optimized Gaussian sets for each mode.
    """
    gaussian_sets = []
    for h, tf in enumerate(transfer_functions):
        rf = apply_transfer_function(physical_field, tf)
        g_h = initialize_gaussians_from_rf(rf)
        supervision_images = render_volumetric(rf, num_images=64)
        g_h_optimized = fine_tune_gaussians(g_h, supervision_images, camera_poses, num_iterations=Not given in the sources)
        gaussian_sets.append(g_h_optimized)
    return gaussian_sets

# Standard mathematical and algorithmic operations
def rasterize(gaussians, pose):
    # Project 3D Gaussians to 2D screen space using camera pose and differentiable splatting
    pass

def structural_similarity(img1, img2):
    # Compute SSIM using sliding window correlation and variance
    pass

def compute_entropy(gaussians):
    # Calculate entropy of Gaussian opacity distribution
    pass

def compute_gradients(gaussians, loss):
    # Backpropagate loss through rasterization to get parameter gradients
    pass

def densify_and_prune(gaussians, threshold):
    # Split large Gaussians, clone small ones, prune low opacity primitives
    pass

def apply_transfer_function(volume, tf):
    # Apply transfer function to volume data to generate radiance field
    pass

def initialize_gaussians_from_rf(rf):
    # Initialize Gaussians from radiance field density samples
    pass

def render_volumetric(rf, num_images):
    # Render images via volumetric integration along rays
    pass
```

### Parameters
*   **Learning Rate:** $1 \times 10^{-3}$ is typical for the Adam optimizer [S3].
*   **Number of Transfer Functions:** 5 transfer functions are selected for each volume in practice [S4, unofficial].
*   **Supervision Images:** 64 images are rendered through volumetric integration for each radiance field [S4, unofficial].
*   **Densification Frequency:** Every 100 steps is a common interval [G].
*   **Number of Iterations:** Not given in the sources.

### Edge Cases and Pitfalls
*   **Redundancy:** Initial feed-forward Gaussians may be redundant, requiring aggressive pruning during fine-tuning to reduce memory consumption [S3].
*   **Style Consistency:** Training vanilla 3DGS on 2D stylized images (Ada-GS) may preserve details but requires training from scratch for every new style, limiting usability [S5].
*   **Multi-view Inconsistency:** Naive 2D stylization can lead to inconsistent novel views; fine-tuning must enforce multi-view consistency [S5].

## Subtopics

### [Exponentially Ascending Gradient Threshold](9684-exponentially-ascending-gradient-threshold.md)
A densification control mechanism for 3D Gaussian Splatting that uses an exponentially ascending gradient threshold $T_i$ to determine when to split or clone Gaussians. It solves the trade-off between slow convergence in early training (due to few Gaussians) and overfitting in late training (due to excessive densification) by allowing aggressive densification early and restricting it later. It sets itself apart from static threshold methods by dynamically adjusting the sensitivity of densification based on the training progress.

### [SplatFormer Training Objective & Refinement](11745-splatformer-training-objective-refinement.md)
SplatFormer is a learning-based, feed-forward 3D neural module that refines initial 3D Gaussian Splatting (3DGS) representations to enable robust novel view synthesis from out-of-distribution (OOD) camera angles. It addresses the bias of standard 3DGS optimization, which overfits to input views and fails to generalize to unseen high-elevation perspectives, by applying a point transformer network that predicts attribute residuals. Unlike 2D image restoration methods that suffer from multi-view inconsistencies, SplatFormer operates directly on 3D primitives, ensuring geometric consistency while recovering details lost in OOD views.

### [MCMC-based 3DGS / SGLD for 3DGS](11917-mcmc-based-3dgs-sgld-for-3dgs.md)
This method reformulates 3D Gaussian Splatting (3DGS) by treating the set of 3D Gaussians as random samples drawn from an underlying probability distribution describing the scene, specifically as Markov Chain Monte Carlo (MCMC) samples. It converts conventional 3DGS updates into Stochastic Gradient Langevin Dynamics (SGLD) updates by introducing a noise term to promote sample exploration, thereby removing the need for manual densification heuristics like cloning, splitting, and opacity resetting. Unlike sibling methods that rely on complex gradient thresholds or hard constraints, this approach relies on probabilistic state transitions and regularization to manage Gaussian population.

### [Deblurring 3D Gaussian Splatting](12318-deblurring-3d-gaussian-splatting.md)
Deblurring 3D Gaussian Splatting is a real-time deblurring framework that reconstructs sharp 3D scenes from blurry input images by manipulating the covariance matrices and means of 3D Gaussians using a small Multi-Layer Perceptron (MLP) during training. Unlike volumetric rendering-based methods like Deblur-NeRF which require seconds per image, this method uses differentiable rasterization to achieve real-time inference speeds exceeding 800 FPS while handling both defocus and camera motion blur. It addresses the sparse point clouds caused by blurry inputs through K-nearest-neighbor interpolation and depth-based pruning.

### [Augmented Radiance Field](13218-augmented-radiance-field.md)
Augmented Radiance Field is a post-enhancement framework that improves 3D Gaussian Splatting (3DGS) scenes by adding Gaussian kernels with view-dependent opacity to explicitly model specular components. It solves the problem that standard spherical harmonics (SH) cannot decouple diffuse and specular radiance, leading to poor reconstruction of sharp highlights and material artifacts. Unlike standard 3DGS which assigns SH coefficients to every primitive, this method uses distinct primitives for diffuse and specular components, avoiding the memory and stability issues of high-order SH.

### [Frequency Regularization for Densification](13484-frequency-regularization-for-densification.md)
Frequency Regularization for Densification (FreGS) addresses the over-reconstruction issue in 3D Gaussian Splatting, where high-variance image regions are covered by a few large Gaussians, leading to blur and artifacts. Unlike standard 3-GS which relies solely on pixel-wise L1 loss in the spatial domain, FreGS minimizes the discrepancy between the frequency spectrum of the rendered image and the ground truth in the Fourier space. This approach significantly increases pixel gradients within over-reconstruction regions, enabling a coarse-to-fine densification process guided by progressive frequency annealing.

### [Error-Guided Redistribution](14037-error-guided-redistribution.md)
Error-Guided Redistribution is a family of training optimization strategies for 3D Gaussian Splatting (3DGS) that addresses reconstruction artifacts by dynamically adjusting the spatial distribution of Gaussian primitives based on rendering errors or gradient statistics. Unlike standard densification which adds primitives globally, these methods specifically target regions with persistent coarse-scale errors or "hard" gradients, either by reallocating a fixed budget of Gaussians, growing defective primitives, or controlling density via online sparse statistics.

### CoherentGS
CoherentGS is a regularized optimization method for sparse novel view synthesis that introduces structural coherency to explicit 3D Gaussian representations by constraining Gaussian movement in 2D image space [G]. It solves the instability and needle-like artifacts common in standard 3D Gaussian Splatting when trained on extremely sparse input views by enforcing single-view and multi-view consistency, thereby preventing overfitting and allowing for the identification of occluded regions suitable for inpainting [G]. Unlike NeRF-based sparse methods that rely on implicit MLPs and produce blurry occluded regions, CoherentGS maintains an explicit representation that can be cleanly segmented for diffusion-based inpainting [G].

### [Pruning and Sparsity Control](14431-pruning-and-sparsity-control.md)
Pruning and Sparsity Control methods reduce the number of active 3D Gaussians in a radiance field to lower memory and storage costs while preserving rendering quality [G]. Unlike standard 3D Gaussian Splatting (3DGS), which relies on fixed opacity thresholds and halts densification mid-training, these techniques actively eliminate redundant primitives throughout optimization using learnable masks, geometric occlusion checks, or quadratic selection.

### [Rendering-Free Pruning via Hessian Importance](14447-rendering-free-pruning-via-hessian-importance.md)
Rendering-Free Pruning via Hessian Importance (REFINE) is a post-processing framework for 3D Gaussian Splatting (3DGS) that identifies and removes unimportant Gaussian primitives without performing forward rendering passes. It quantifies primitive importance using an analytically approximated Hessian field, which estimates the image-space quality degradation caused by removing a primitive based on parameter-space gradients. Unlike rendering-based methods such as PUP [14431-pruning-and-sparsity-control.md] or LightGaussian, REFINE bypasses rasterization entirely, relying on closed-form algebraic operations to achieve a 3,000× reduction in computational complexity and a ~20× speedup in device latency.

### [GoF-based Dynamic 3DGS Video Construction](14770-gof-based-dynamic-3dgs-video-construction.md)
This method constructs dynamic 3D Gaussian Splatting (3DGS) video by temporally segmenting input sequences into Groups of Frames (GoFs) and independently training Gaussian deformation fields within each segment. It solves the problem of motion drift and geometric inconsistencies that occur when modeling long-range temporal dependencies with a single global deformation field. By limiting the motion degree within short segments, it prevents the deformation field from struggling to adapt to complex, long-sequence dynamics. It sets itself apart from global optimization approaches by decoupling static and dynamic components via weighted MLP parameters and separating foreground/background content to reduce training complexity.

### [TIP-Editor](14859-tip-editor.md)
TIP-Editor is a method for editing existing 3D Gaussian Splatting (3DGS) scenes using intuitive text and image prompts. It solves the problem of achieving accurate local editing while maintaining multi-view consistency, which is often compromised in text-guided 3D editing. It distinguishes itself from sibling methods by employing a stepwise 2D personalization strategy with LoRA-based reference image alignment and localization loss.

### StylizedGS
StylizedGS is a controllable 3D stylization method for 3D Gaussian Splatting (3DGS) models that performs color matching with a reference style image while utilizing a 3DGS filter to remove artifacts [G]. It distinguishes itself from other stylization approaches by explicitly optimizing for nearest neighbor feature matching and depth preservation [G].

### [Point Densification](15375-point-densification.md)
Point densification is an adaptive optimization strategy in 3D Gaussian Splatting that dynamically controls the number of Gaussian primitives by converting a sparse initial set into a denser representation. It distinguishes between splitting large Gaussians for background reconstruction and cloning small Gaussians for thin structures. Later variants like HO-Gaussian apply densification at regular intervals to populate regions where sparse SfM initialization leaves holes.

### [SGD (Street View Synthesis with Gaussian Splatting and Diffusion Prior)](15522-sgd-street-view-synthesis-with-gaussian-splatting-and-diffus.md)
SGD is a novel view synthesis method for street scenes that enhances 3D Gaussian Splatting (3DGS) by fine-tuning a Stable Diffusion model on driving data and using it to regularize 3DGS training at unseen viewpoints, addressing the sparse-view reconstruction problem. It differs from prior sparse-view NVS methods that rely on object-centric multi-view datasets and relative camera poses; instead, it uses adjacent frames and LiDAR depth for direct fine-tuning on driving data, overcoming the domain gap.

### [Equivalent Distribution Reorganization](16968-equivalent-distribution-reorganization.md)
Equivalent Distribution Reorganization (ReorgGS) is a post-training reorganization method for converged 3D Gaussian Splatting (3DGS) models that addresses "parameterization degeneration," a failure mode where high-opacity floaters attenuate gradients to true surfaces and redundant overlapping clusters create strongly coupled parameter blocks. Unlike standard opacity reset, which only rescales opacity on the old overlap graph, ReorgGS rebuilds centers, covariances, and the visibility structure by resampling from the empirical distribution, thereby changing the graph itself. It preserves the original scene support asymptotically while reducing parameter coupling and opacity barriers, delivering up to 0.5 dB higher training PSNR and a 12.8% rendering speedup in representative settings.

### [S2Gaussian](17154-s2gaussian.md)
S2Gaussian is a two-stage framework for reconstructing high-quality 3D scenes from sparse and low-resolution input views, addressing the joint challenge of deficient perspectives and clarity. Unlike methods that treat sparsity and low resolution as isolated problems, S2Gaussian handles this hybrid scenario by initializing high-resolution Gaussians from a densified low-resolution representation and refining them using super-resolved supervision. It sets itself apart from its parent [Fine-tuning](9138-fine-tuning.md) by introducing a specific "Gaussian Shuffle Split" densification strategy and a "Blur-Free Inconsistency Modeling" scheme to mitigate multi-view artifacts.

### [FreeFix](17532-freefix.md)
FreeFix is a fine-tuning-free method to improve the rendering quality of extrapolated views in 3D Gaussian Splatting (3DGS) by leveraging pretrained 2D image diffusion models (IDMs). It solves the problem of artifacts in rendered RGBs and inconsistency across frames that arise when using Video Diffusion Models (VDMs) or naive 2D IDMs, avoiding the computational burden of temporal attention and the loss of per-pixel guidance due to 3D VAE down-sampling. It sets itself apart from siblings like [ViewExtrapolator](11917-mcmc-based-3dgs-sgld-for-3dgs.md) or [Difix3D+](11917-mcmc-based-3dgs-sgld-for-3dgs.md) by using a 2D–3D interleaved refinement strategy with per-pixel confidence masks derived from Fisher information, rather than relying on rendered opacity or warp masks which fail to identify artifact regions.

### [Localized Point Management (LPM)](17850-localized-point-management-lpm.md)
Localized Point Management (LPM) is a training optimization technique for 3D Gaussian Splatting that identifies error-contributing 3D zones via cross-view feature mapping and performs localized point addition, opacity reset, and pruning to correct under-optimized or ill-conditioned points. Unlike standard Adaptive Density Control (ADC) which relies on global gradient thresholds, LPM uses image rendering errors and multiview geometry constraints to target specific regions, improving reconstruction quality without the substantial training overhead of multi-view stereo or additional gradient propagation methods like GaussianPro or PixelGS.

### ParetoGS
ParetoGS is a continuous-budget 3D Gaussian Splatting (3DGS) representation that decodes any Gaussian count $K$ from a single asset without separate optimization per budget [G]. It achieves this by constructing a small set of sparse, adapted budget anchors with persistent member identities, encoding their parameter changes relative to a full model in a residual atlas, and interpolating shared parameters while gradually activating entering members at runtime [G]. Unlike prefix-based or hierarchical methods that require fixed orderings or complex transformation modules, ParetoGS explicitly optimizes nested anchors and connects their aligned states, offering superior quality at low budgets compared to FlexGS and NanoGS [G].

### [Multi-stage and Progressive Training](18485-multi-stage-and-progressive-training.md)
Multi-stage and progressive training strategies partition the optimization trajectory of 3D Gaussian Splatting into sequential phases to stabilize learning, enable incremental scene expansion, or amortize optimization for feed-forward predictors. Unlike single-phase optimization, these methods decouple parameter optimization across stages to prevent interference between distinct objectives.

### [Backbone and Latent Space Optimization](19060-backbone-and-latent-space-optimization.md)

### [Laplacian Frequency Hierarchy for 3DGS](20276-laplacian-frequency-hierarchy-for-3dgs.md)
This method reduces 3D Gaussian Splatting (3DGS) training time and memory usage by factorizing the scene representation into a hierarchy of frequency-specific Gaussian fields aligned with a Laplacian pyramid of training images. It optimizes these fields sequentially from coarse to fine, archiving completed fields to free GPU memory, and composes the final image in the image domain. Unlike simultaneous multi-field optimization, this approach reduces the number of active primitives on the GPU at any given stage, offering a speedup with minor quality trade-offs.

### Image-space Gaussian Fine-tuning
A fine-tuning process to account for different visual modes in the volume by generating multiple radiance fields using different transfer functions and optimizing the Gaussian set against rendered images [S4, unofficial]. It selects a series of transfer functions $\{TF_h\}$, where each $TF_h$ is non-zero only within specific value intervals of the physical field $F$, generates radiance fields $RF_h = TF_h(F)$ for each mode $h$, renders 64 images through volumetric integration for each radiance field to provide supervision data, computes image-space loss and backpropagates to update the Gaussian set $G_h$, and after fine-tuning, Gaussians $G_h$ for each mode can be concatenated or separately rendered for global and local visibility [S4, unofficial]. In practice, 5 transfer functions are selected for each volume [S4, unofficial].

### Ada-GS
A baseline method that trains vanilla 3D Gaussian Splatting directly on 2D stylized images [S5]. It trains vanilla 3DGS using 2D stylized views as ground truth supervision [S5]. It preserves better details than GS-Ada but requires training from scratch for every new style image, limiting practical usability compared to GSS [S5].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. The use of pretrained weights accelerates convergence compared to training from scratch [S3].
*   **Memory Complexity:** Memory usage depends on the number of Gaussians. Fine-tuning can reduce memory consumption by pruning redundant initial Gaussians [S3].
*   **Performance:** Fine-tuning achieves photorealism on par with or surpassing other methods [S3]. It handles diverse modalities and resolutions, ranging from dense physical simulations to medical scans [S4, unofficial].
*   **Strengths:** Leverages pretrained priors for faster convergence [S3]. Allows for per-scene optimization [S1]. Can handle multiple visual modes in volumes [S4, unofficial].
*   **Limitations:** Requires target images and camera poses [S1, G]. Training from scratch for every new style is computationally expensive [S5].
*   **When to use:** When high-fidelity reconstruction is needed for a specific scene or object [S1]. When adapting a generative model to a new domain [S3]. When visualizing specific modes in a volume [S4, unofficial].
*   **When not to use:** Not given in the sources.

## Background
Fine-tuning in 3D Gaussian Splatting originates from the broader field of neural rendering and NeRF optimization. The concept of treating a reconstructed scene as a single-scene NeRF for per-scene optimization was introduced in GPN (Generative Point-based NeRF) [S1]. The use of pretrained weights for accelerating 3DGS training was demonstrated in EVolSplat [S3]. The application of fine-tuning to volumetric visualization with multiple transfer functions was proposed in Variable Basis Mapping [S4, unofficial]. The use of 2D stylized images for fine-tuning was explored in Gaussian Splatting in Style [S5]. The technique is widely used in novel view synthesis, volume visualization, and 3D editing.

## Sources
[S1] GPN: Generative Point-Based NeRF, https://doi.org/10.1007/978-3-031-82021-2_20, fetched 2026-10-30
[S2] CNNs Based Viewpoint Estimation for Volume Visualization, https://doi.org/10.1145/3309993, fetched 2026-10-29
[S3] EVolSplat: Efficient Volume-based Gaussian Splatting for Urban View Synthesis, https://doi.org/10.1109/CVPR52734.2025.01054, fetched 2026-11-03
[S4] Variable Basis Mapping for Real-Time Volumetric Visualization, https://doi.org/10.48550/arxiv.2601.09417, fetched 2026-10-26 (unofficial)
[S5] Gaussian Splatting in Style, https://doi.org/10.1007/978-3-031-85187-2_15, fetched 2026-10-26
