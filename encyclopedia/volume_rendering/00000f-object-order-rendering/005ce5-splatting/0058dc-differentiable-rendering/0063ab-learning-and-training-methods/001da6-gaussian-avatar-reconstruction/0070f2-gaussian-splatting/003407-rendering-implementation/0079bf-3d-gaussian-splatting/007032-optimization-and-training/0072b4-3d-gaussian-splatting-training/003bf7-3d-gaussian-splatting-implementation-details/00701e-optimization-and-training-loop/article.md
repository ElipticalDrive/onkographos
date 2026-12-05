# Optimization and Training Loop

Also called: Spectral-GS Optimization Loop

## Overview
The optimization and training loop for 3D Gaussian Splatting (3DGS) is an iterative gradient-based procedure that minimizes the photometric difference between rendered images and ground-truth photographs by adjusting the parameters of a set of 3D Gaussian primitives [S2]. It differs from non-differentiable methods by using gradient descent to simultaneously update millions of parameters based on the differentiable rasterizer's output, rather than relying on blind search or Monte Carlo sampling [S2]. The loop integrates density control (splitting and cloning) and opacity management to adapt the representation complexity to the scene geometry and view-dependent appearance.

## How it works
The core optimization process iterates over a set of 3D Gaussians, each defined by mean position $\mu$, covariance $\Sigma$ (or scale $S$ and rotation $R$), spherical harmonic coefficients $c$, and opacity $o$. The loop performs differentiable rendering, computes a loss against ground-truth images, and updates parameters via an optimizer (typically Adam) [S1, S2].

### Inputs and Outputs
*   **Inputs:** A set of $N$ 3D Gaussians $\mathcal{G} = \{(\mu_i, \Sigma_i, c_i, o_i)\}_{i=1}^N$; a set of training views with known camera poses and ground-truth RGB images $I_{gt}$; optimization hyperparameters (learning rate, thresholds).
*   **Outputs:** Optimized Gaussian parameters $\mathcal{G}^*$; rendered images $I_{pred}$.

### Data Structures
Each Gaussian $i$ stores:
*   $\mu_i \in \mathbb{R}^3$: Mean position.
*   $\Sigma_i \in \mathbb{R}^{3 \times 3}$: Covariance matrix (often parameterized by scale $S_i \in \mathbb{R}^3$ and rotation quaternion $q_i \in \mathbb{R}^4$).
*   $c_i$: Spherical Harmonic coefficients for view-dependent color.
*   $o_i \in [0, 1]$: Opacity scalar.

### Numbered Steps
1.  **Initialization:** Initialize Gaussians from SfM points or CAD meshes. Set iteration counter $i = 0$.
2.  **Rendering:** For each training view, rasterize the Gaussians using a differentiable splatting kernel to produce predicted image $\hat{I}$.
3.  **Loss Computation:** Compute loss $L$ between $\hat{I}$ and ground truth $I_{gt}$. Standard loss is a combination of L1 and SSIM [S1][S8, unofficial]:
    $$ L_{RGB} = (1 - \lambda)L_1 + \lambda L_{D-SSIM} $$
    where $\lambda \in [0, 1]$ balances the terms [S8, unofficial]. Some variants use MSE and SSIM [S3, unofficial]:
    $$ L = \lambda \cdot \text{MSE}(C, \hat{C}) + (1 - \lambda) \cdot \text{SSIM}(C, \hat{C}) $$
    where $C$ is ground-truth color and $\hat{C}$ is rendered color [S3, unofficial].
4.  **Backpropagation:** Compute gradients $\nabla L$ with respect to all Gaussian parameters.
5.  **Parameter Update:** Update parameters using an optimizer (e.g., Adam) [S1].
6.  **Density Control (Conditional):** If the current iteration $i$ meets specific criteria (e.g., refinement iteration), perform densification and pruning [S1]:
    *   **Pruning:** For each Gaussian, check if opacity $o_i < \epsilon_o$ or if the spectrum is invalid. If true, remove the Gaussian [S1].
    *   **Densification (Loss-based):** Check if the Frobenius norm of the gradient of the projected loss with respect to mean $\|\nabla_{\mu_{proj}} L\|_F$ exceeds threshold $\tau_{loss}$. If true:
        *   If the radius $\rho(\Sigma)$ exceeds threshold $\tau_{radius}$, split the Gaussian [S1].
        *   Otherwise, clone the Gaussian [S1].
    *   **Densification (Spectral-based):** Check if spectral entropy $H(\Sigma)$ is below threshold $\tau_{spectral}$. If true, split the Gaussian [S1].
7.  **Increment:** Increment $i$ and repeat from Step 2 until convergence or max iterations [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def training_loop(Gaussians, Views, MaxIterations):
    i = 0
    while i < MaxIterations:
        # 1. Render and Compute Loss
        # Rasterize Gaussians for each view in Views
        PredictedImages = []
        for view in Views:
            PredImg = Rasterize(Gaussians, view.camera)
            PredictedImages.append(PredImg)
        
        # Compute Loss (Standard 3DGS formulation)
        Loss = 0
        for pred, gt in zip(PredictedImages, Views.gt_images):
            L1 = L1Loss(pred, gt)
            SSIM = SSIMLoss(pred, gt)
            Loss += (1 - lambda) * L1 + lambda * SSIM
        
        # 2. Backpropagate
        Gradients = ComputeGradients(Loss, Gaussians)
        
        # 3. Update Parameters
        Gaussians = AdamUpdate(Gaussians, Gradients)
        
        # 4. Density Control (Spectral-GS variant logic from [S1])
        if IsRefinementIteration(i):
            for G in Gaussians:
                # Pruning
                if G.opacity < epsilon_o or IsInvalidSpectrum(G.opacity, G.covariance):
                    SpectralBasedPruneGaussian(G)
                
                # Loss-based Densification
                if NormFrobenius(GradientOfLossWrtMean) > tau_loss:
                    if Radius(G.covariance) > tau_radius:
                        LossBasedSplitGaussian(G)
                    else:
                        LossBasedCloneGaussian(G)
                
                # Spectral-based Densification
                if SpectralEntropy(G.covariance) < tau_spectral:
                    SpectralBasedSplitGaussian(G)
        
        i = i + 1
```

### Parameters and Typical Values
*   $\lambda$: Balance between L1 and SSIM. Typical value: 0.2 [S8, unofficial].
*   $\epsilon_o$: Opacity threshold for pruning. Typical value: 0.005 [G].
*   $\tau_{loss}$: Gradient norm threshold for densification. Typical value: 0.0002 [G].
*   $\tau_{radius}$: Radius threshold for splitting vs cloning. Typical value: 0.01 [G].
*   $\tau_{spectral}$: Spectral entropy threshold. Not given in the sources.

### Edge Cases and Pitfalls
*   **Gradient Collision:** Gradients from different viewpoints or pixels may cancel each other, preventing large Gaussians from splitting, leading to missing details and blur [S5].
*   **Vanishing Gradients:** Weakly contributing, high-uncertainty Gaussians may receive insufficient supervision [20901-uncertainty-guided-residual-learning-for-3dgs.md].
*   **Needle-like Artifacts:** Standard 3DGS can produce needle-like artifacts; spectral entropy regularization helps eliminate these [S1].

## Subtopics

### [3D Gaussian Splatting Training Loop](15139-3d-gaussian-splatting-training-loop.md)
The standard iterative optimization process minimizing photometric difference using gradient descent.

### [TurboGS](15697-turbogs.md)
Error-guided framework accelerating optimization by focusing on perceptually informative pixels via tile-wise sparse sampling.

### [Error-Guided Sparse Pixel Sampling](15708-error-guided-sparse-pixel-sampling.md)
Restricts loss evaluation to a sparse subset of pixels per tile to reduce redundant gradient computation.

### [Frequency Guided Resolution Scheduler](15751-frequency-guided-resolution-scheduler.md)
Schedules rendering resolution based on frequency energy to reduce optimization complexity.

### [Multi-View Regulated Gaussian Splatting](15783-multi-view-regulated-gaussian-splatting.md)
Aggregates gradients from multiple views to enforce multi-view coherence and stabilize gradient descent.

### [Mip-Splatting Training Loop & Evaluation Pipeline](17975-mip-splatting-training-loop-evaluation-pipeline.md)
Extends 3DGS with subpixel-aware rendering and hybrid loss to mitigate aliasing.

### [Distributed 3DGS Training Loop with Adaptive Workload Division](18650-distributed-3dgs-training-loop-with-adaptive-workload-divisi.md)
Batches camera selection and divides rendering workloads across multiple GPUs.

### [Sparse SH Order Increment](18689-sparse-sh-order-increment.md)
Reduces memory by initializing all Gaussians with SH order 0 and incrementally promoting based on view-dependent error.

### [Gaussian Splatting Training with SDS Loss](18710-gaussian-splatting-training-with-sds-loss.md)
Optimizes from unpaired 2D images using Score Distillation Sampling (SDS) from a diffusion model.

### [Regression-based FisherRF](18747-regression-based-fisherrf.md)
Uses meta-regression to predict pixel-wise uncertainty from Gaussian parameter variances.

### [Gaussian Primitive Training Schedule](18977-gaussian-primitive-training-schedule.md)
Condenses optimization to 6,000 iterations using dense initialization and pseudo-view depth optimization.

### [Loss Function Design](19337-loss-function-design.md)
Defines objective functions, including L1, SSIM, MSE, and sparsity terms.

### [Immediate 3D Gaussian Splat Reconstruction](20247-immediate-3d-gaussian-splat-reconstruction.md)
Streaming pipeline for real-time incremental reconstruction with loop closure.

### [Active View Selection and Residual Learning for 3DGS](20899-active-view-selection-and-residual-learning-for-3dgs.md)
Combines active view selection with residual learning for sparse views.

### [Uncertainty-Guided Residual Learning for 3DGS](20901-uncertainty-guided-residual-learning-for-3dgs.md)
Mitigates vanishing gradients by targeting uncertain Gaussians.

### [Submap-based Gaussian SLAM Mapping](21005-submap-based-gaussian-slam-mapping.md)
Manages incremental construction via localized submaps to prevent catastrophic forgetting.

### [3D Gaussian Splatting Optimization](22286-3d-gaussian-splatting-optimization.md)
General training procedure converting sparse initialization to high-fidelity radiance field.

### [Gradient Modification](22461-gradient-modification.md)
Adjusts backpropagated gradients to address vanishing gradients or discontinuous boundaries.

### [Pose and Camera Optimization](23423-pose-and-camera-optimization.md)
Estimates camera extrinsics and handles photometric inconsistencies within the optimization loop.

### DiffGS Framework
Applies optimization during Gaussian extraction to optimize Gaussians to exact locations using a truncation function $\lambda$ and projection function $\tau$.

### PyGS Optimization
Uses combined MSE and SSIM loss with density control, preserving multi-scale structure by reassigning levels based on scales.

### Progressive Resolution Scheduling
Gradually increases rendering resolution from 540x960 to 1080x1920 using $R_t = R_{max} \cdot (t/T)^\gamma$.

### Frequency-Spectrum Regularization
Uses differences in frequency spectra to progressively regularize the model from coarse to fine details.

### SuGaR Pipeline
Extracts meshes from 3DGS via short vanilla optimization, SuGaR optimization, mesh extraction, and refinement.

### Geometric Initialization
Initializes Gaussians from CAD mesh surfaces with area-weighted sampling and normal-aligned rotations, avoiding standard densification.

### C LUNO GS
Compact framework combining semantics-aware sparsification and vector quantization via alternating primal-dual updates.

### Gaussian Optimization with Photometric Gradients
Refines SH coefficients and LiDAR Gaussian structures using visual-derived photometric gradients.

### Opacity Sparsity Loss
Adds L1 sparsity term on opacity to encourage lower values and effective culling.

### DiffGS Framework
Applies an optimization process during Gaussian extraction to optimize Gaussians to exact locations [S2]. It introduces a truncation function $\lambda$ when modeling Gaussian Probability Function (GauPF) and implements a projection function $\tau$ either as $\tau(x) = e^{-x}$ (Exponent) or as a linear projection [S2]. Performance scales with Gaussian count: 50K Gaussians yield PSNR 28.61, SSIM 0.9787, LPIPS 0.0251; 100K yield PSNR 30.35, SSIM 0.9838, LPIPS 0.0151; 350K yield PSNR 34.01, SSIM 0.9879, LPIPS 0.0149 [S2].

### PyGS Optimization
Uses a combined MSE and SSIM loss, along with density control strategies adapted from 3DGS, while preserving the multi-scale structure [S3, unofficial]. It applies splitting and cloning strategies from 3DGS, retaining newly split/cloned Gaussians in their original level and cluster [S3, unofficial]. It routinely reassesses and reassigns the levels of Gaussians based on their scales to preserve multi-scale characteristics and balanced distribution across levels [S3, unofficial]. The loss is $L = \lambda \cdot \text{MSE}(C, \hat{C}) + (1 - \lambda) \cdot \text{SSIM}(C, \hat{C})$ where $\lambda$ balances the terms, $C$ is ground-truth color, and $\hat{C}$ is rendered color [S3, unofficial].

### Progressive Resolution Scheduling
A training strategy that gradually increases rendering resolution during training to improve convergence speed and reduce computational overhead, starting from low resolution and increasing toward the target [S4]. The resolution at iteration $t$ is defined as $R_t = R_{max} \cdot (t/T)^\gamma$, where $R_t$ is the resolution at training step $t$, $R_{max}$ is the final resolution, $T$ is the total training steps, and $\gamma$ controls the growth rate [S4]. Typical initial resolution is 540x960 and final resolution is 1080x1920 [S4].

### Frequency-Spectrum Regularization
A method that uses differences in frequency spectra of rendered and reference images to progressively regularize the model from coarse, low-frequency structures to fine, high-frequency details [S5].

### SuGaR Pipeline
A pipeline to extract meshes from 3D Gaussian Splatting and build hybrid representations that enable easy composition and animation in Gaussian Splatting scenes by manipulating the mesh [S6, unofficial]. The steps are: 1. Short vanilla 3DGS optimization for 7k iterations to position Gaussians; 2. SuGaR optimization to align Gaussians with the scene surface; 3. Mesh extraction; 4. SuGaR refinement to build a hybrid Mesh+Gaussians representation; 5. Textured mesh extraction (Optional) for visualization in Blender [S6, unofficial].

### Geometric Initialization
Initializing 3D Gaussian primitives directly from the retrieved CAD mesh surface rather than SfM point clouds, providing strong inductive bias [S7, unofficial]. Steps: 1. Define target number of primitives $N_{splats}$; 2. Draw area-weighted uniform random sample of points from mesh surface to obtain initial canonical positions $\mu_{can}^{(i)}$; 3. Recover surface normals $n_i$ by casting ray from sample toward mesh interior and reading triangle normal of intersected face; 4. Initialize rotation quaternion $q_i$ to shortest-arc rotation aligning local z-axis with $n_i$, creating oriented disk tangent to mesh [S7, unofficial]. Pitfall: Standard 3DGS densification/pruning (cloning/splitting) is not employed to maintain strict adherence to the CAD surface geometry [S7, unofficial].

### C LUNO GS
A compact framework for Language 3DGS that combines semantics-aware Gaussian sparsification and attribute vector quantization in a unified constrained objective, solved via an alternating primal-dual procedure [S8, unofficial]. The optimization alternates among four updates: 1) Primal Update (differentiable scene optimization), 2) Sparsification Update (cardinality projection on opacities), 3) Vector Quantization Update (quantization of attributes), and 4) Dual Update (Lagrange multiplier updates) [S8, unofficial]. The rendering loss is $L_{RGB} = (1 - \lambda)L_1 + \lambda L_{D-SSIM}$, where $\lambda \in [0, 1]$ balances the terms [S8, unofficial].

### Gaussian Optimization with Photometric Gradients
A refinement step that optimizes the spherical harmonic coefficients and Gaussian structures using visual-derived photometric gradients to enhance photorealism and density [S9]. Steps: 1. Optimize the spherical harmonic coefficients of the Gaussians using photometric gradients derived from captured images; 2. Refine the LiDAR Gaussian structures using images captured from various perspectives [S9].

### Opacity Sparsity Loss
A modification to the training loss function that adds an L1 sparsity term on opacity to encourage lower opacity values, facilitating effective culling [S10]. Step: Add an L1 sparsity term on opacity to the loss function during optimization [S10].

## Operating characteristics
*   **Time Complexity:** Linear in the number of Gaussians $N$ and pixels $P$ per iteration, $O(N \cdot P)$, due to rasterization. Convergence typically requires 10,000–30,000 iterations for standard scenes [G].
*   **Memory Complexity:** $O(N)$ to store Gaussian parameters. Memory usage can be high due to spherical harmonics and intermediate gradients [S10].
*   **Measured Performance:** On ShapeNet, DiffGS achieves PSNR 34.01 with 350K Gaussians [S2]. PyGS achieves state-of-the-art accuracy on large-scale datasets like Mill19 and Urbanscene [S3, unofficial].
*   **Scaling:** Scales to large scenes with hierarchical or pyramidal structures (e.g., PyGS) [S3, unofficial] or distributed training (e.g., Distributed 3DGS) [18650-distributed-3dgs-training-loop-with-adaptive-workload-divisi.md].
*   **Strengths:** Fast convergence compared to NeRFs; high-quality rendering; differentiable end-to-end optimization [S2, S22286-3d-gaussian-splatting-optimization.md].
*   **Limitations:** Prone to gradient collision and vanishing gradients; requires careful tuning of densification thresholds; memory intensive for high-resolution scenes [S5, S10, 20901-uncertainty-guided-residual-learning-for-3dgs.md].
*   **When to Use:** When high-fidelity, real-time renderable scene representation is needed from multi-view images.
*   **When Not to Use:** When ground-truth images are unavailable (use SDS-based methods) or when strict geometric mesh extraction is required without hybrid representation (use SuGaR or CADSplat).

## Background
3D Gaussian Splatting was introduced by Kerbl et al. in SIGGRAPH 2023 [S6, unofficial]. The optimization loop builds on the differentiable rasterization of 3D Gaussians, adapting density control strategies from earlier point-based methods. Subsequent variants have addressed specific limitations such as memory footprint [S10], training speed [S4, S15697-turbogs.md], and geometric fidelity [S7, S6, unofficial].

## Sources
[S1] Spectral-GS: Taming 3D Gaussian Splatting with Spectral Entropy, https://doi.org/10.1145/3757377.3763907, fetched 2026-10-29
[S2] DiffGS: Functional Gaussian Splatting Diffusion, https://arxiv.org/abs/2410.19657v2, fetched 2026-10-26
[S3] PyGS: Large-scale Scene Representation with Pyramidal 3D Gaussian Splatting, https://doi.org/10.48550/arxiv.2405.16829, fetched 2026-10-26 (unofficial)
[S4] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
[S5] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
[S6] Anttwo/SuGaR, https://github.com/Anttwo/SuGaR, fetched 2026-10-26 (unofficial)
[S7] CADSplat: Sparse-View 3D Gaussian Splatting Aided by CAD Models for Robust, Photorealistic Digital-Twin Reconstruction, https://arxiv.org/abs/2609.18473, fetched 2026-10-30 (unofficial)
[S8] ClunoGS: Compact Language 3D Gaussian Splatting via Unified Optimization, https://arxiv.org/abs/2610.30013, fetched 2026-10-26 (unofficial)
[S9] LIV-GaussMap: LiDAR-Inertial-Visual Fusion for Real-Time 3D Radiance Field Map Rendering, https://doi.org/10.1109/lra.2024.3400149, fetched 2026-10-26
[S10] Reducing the Memory Footprint of 3D Gaussian Splatting, https://doi.org/10.1145/3651282, fetched 2026-10-26
