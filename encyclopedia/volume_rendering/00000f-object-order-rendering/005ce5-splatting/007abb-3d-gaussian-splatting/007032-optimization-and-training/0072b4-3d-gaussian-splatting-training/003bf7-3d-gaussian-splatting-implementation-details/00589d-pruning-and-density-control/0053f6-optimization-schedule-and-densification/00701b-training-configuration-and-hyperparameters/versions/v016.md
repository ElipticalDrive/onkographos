# Training Configuration and Hyperparameters

Also called: Decoder Training Setup, Hyperparameter Tuning, Training Configuration for Gaussian Splatting Decoder

## Overview
This article defines the specific hyperparameters, optimization schedules, and training protocols required to stabilize and converge 3D Gaussian Splatting (3DGS) models across various downstream tasks [S2][S3, unofficial][S5, S7, S8]. It addresses the problem of training instability, particularly when optimizing geometry and semantics simultaneously, or when initializing Gaussians from sparse Structure-from-Motion (SfM) point clouds [S4, unofficial][S8]. It sets apart from general densification strategies by focusing on the *configuration* of the optimizer (learning rates, batch sizes, iteration counts) and the *phasing* of loss components, rather than the structural modification of the Gaussian primitives themselves [G].

## How it works
The training process involves configuring the optimizer, defining loss weights, and managing the temporal schedule of parameter updates [S2][S3, unofficial][S5, S7, S8]. The specific configuration depends on the target application (e.g., generative decoding, semantic segmentation, or photometric stereo) [S2][S3, unofficial][S5, S7, S8].

### Inputs and Outputs
*   **Inputs:** Pre-trained or initialized Gaussian primitives (position $\mathbf{p}$, scale $\mathbf{s}$, rotation $\mathbf{q}$, opacity $\alpha$, SH coefficients $\mathbf{c}$), input images/depth maps, and camera poses [Parent, S4, unofficial, S6].
*   **Outputs:** Optimized Gaussian parameters and trained model weights [G].

### Data Structures
The training state maintains the standard 3DGS primitive attributes [Parent]. Additionally, for semantic tasks, a semantic embedding vector $\mathbf{e}_i$ is appended to each Gaussian [S8].

### Numbered Steps and Formulas

1.  **Initialization:**
    *   For generative or synthetic tasks, initialize Gaussians sparsely with large variance from SfM points or randomly within a bounding sphere [S4, unofficial][S6].
    *   For semantic tasks, initialize semantic embeddings $\mathbf{e}_i$ randomly or via a vision-language encoder [S8].

2.  **Optimization Schedule (Phased Approach):**
    *   To prevent unstable gradients and chaotic densification, separate geometric and semantic optimization into phases [S8].
    *   **Phase 1 (Geometry):** Set semantic learning rate $\eta_{sem} = 0$.
    *   Optimize only spatial geometry ($\mathbf{p}, \mathbf{s}, \mathbf{q}$) and photometric appearance ($\alpha, \mathbf{c}$) using visual loss functions [S8].
    *   **Phase 2 (Semantics):** Once geometric structure stabilizes, gradually warm up $\eta_{sem}$ to activate semantic embedding optimization [S8].

3.  **Loss Function Calculation:**
    *   The total loss $L$ is a weighted sum of components [S2, S5, S7].
    *   The specific components depend on the task [S2][S3, unofficial][S5, S7, S8].
    *   **Photometric Loss ($L_c$):** L1 loss between rendered and observed images [S5].
    *   **Geometric/Depth Loss ($L_{depth}$):** Encourages geometric accuracy [S1, unofficial].
    *   **Normal Regularization ($L_n$):** Ensures Gaussians align with the true object surface, calculated via the gradient of the depth map [S5].
    *   **Semantic Loss ($L_{sem}$):** Cross-modal alignment loss [S8].
    *   General form:
        $$ L = \lambda_1 L_c + \lambda_2 L_{depth} + \lambda_3 L_n + \lambda_4 L_{sem} + \dots $$
    *   Specific weights for generative decoding (PanoHead/EG3D): $(\lambda_1, \lambda_2, \lambda_3, \lambda_4, \lambda_5) = (0.2, 0.5, 1.0, 1.0, 0.2)$ [S2].
    *   Specific weights for Sparse2DGS: $L = L_{rgb} + \lambda_1 L_d + \lambda_2 L_n + \lambda_3 L_{dr} + \lambda_4 L_{fea}$ [S7].

4.  **Gradient Update:**
    *   Use the AdamW optimizer [S3, unofficial][S7].
    *   Update parameters using standard adaptive moment estimation rules [G].

5.  **Selective Update (Sparse Views):**
    *   In sparse view scenarios, continuous densification degrades geometry [S7].
    *   Instead, selectively update Gaussian positions using rendered geometric cues [S7].
    *   **Step 5a:** Warp an image patch from source view to target view using Gaussian primitive position $\mathbf{p}$ and orientation $\mathbf{R}$ (NCCG) [S7].
    *   **Step 5b:** Compute Normalized Cross-Correlation (NCC) for rendered depth/normal warping (NCCR):
        $$ NCC(x, y) = \frac{\sum_{l=1}^{n} (x_l - \bar{x})(y_l - \bar{y})}{\sqrt{\sum_{l=1}^{n} (x_l - \bar{x})^2 \sum_{l=1}^{n} (y_l - \bar{y})^2}} $$
        where $x, y$ are pixel patches [S7].
    *   **Step 5c:** If $NCCR > NCCG$, reproject rendered depth to 3D and update the Gaussian position $\mathbf{p}$ [S7].
    *   **Step 5d:** Perform this update every 100 training steps [S7].

### Parameters with Typical Values
*   **Iterations:** 500,000 for generative decoding [S2]; 300 epochs for downstream classification/segmentation [S3, unofficial].
*   **Learning Rate:**
    *   Generative Decoder: 0.0009 [S2].
    *   ModelNet (1K Gaussians): $10^{-3}$ [S3, unofficial].
    *   ShapeNet-Part (2K Gaussians): $10^{-4}$ [S3, unofficial].
*   **Batch Size:**
    *   Generative Decoder: Not specified [S2].
    *   ModelNet: 256 [S3, unofficial].
    *   ShapeNet-Part: 16 [S3, unofficial].
*   **Weight Decay:** 0.05 (ModelNet) [S3, unofficial].
*   **Warm-up:** 5 epochs [S3, unofficial].
*   **Voxel Size:** 0.002 meters (for voxel-aligned 3DGS) [S1, unofficial].
*   **Splits per Voxel:** 2 (optimal balance of geometry/appearance vs. computation) [S1, unofficial].
*   **TTO Iterations:** 20 (for Test-Time Optimization) [S1, unofficial].
*   **Update Frequency:** Every 100 steps for selective position updates [S7].

### Edge Cases and Pitfalls
*   **Simultaneous Optimization:** Allowing semantic features to optimize simultaneously with initial geometric formation causes unstable gradients, chaotic densification, poor spatial convergence, and failure to localize semantic concepts [S8].
*   **Sparse Views:** Standard densification degrades under sparse views as color overfits. Selective update based on rendered cues is required [S7].
*   **Initialization Sensitivity:** 3DGS is sensitive to initialization. Sparse initialization with large variance and progressive low-pass filtering helps avoid 2D projections smaller than a pixel [S4, unofficial].
*   **Depth Loss:** Removing depth loss slightly reduces geometric accuracy [S1, unofficial].

## Subtopics

### [Adaptive Gaussian Refinement Strategy](16570-adaptive-gaussian-refinement-strategy.md)
The Adaptive Gaussian Refinement Strategy is a densification and pruning mechanism for 3D Gaussian Splatting that dynamically adjusts the number and size of Gaussians during training based on 2D gradient magnitude and screen-space size. It solves the problem of fixed Gaussian counts by growing Gaussians in regions with high reconstruction error and pruning those that are redundant or overly large. It differs from standard densification by explicitly tracking screen-space radii to enable screen-aware splitting and pruning, and by using a reset-based accumulation of gradient statistics to avoid bias from early training steps.

### [Spectrum and Edge-based Gaussian Splat Count Estimation](19432-spectrum-and-edge-based-gaussian-splat-count-estimation.md)
This method determines the expected number of 3D Gaussian splats per semantic group by analyzing image spectral complexity and edge energy to control geometric detail. It differs from naive frequency magnitude statistics by using a high-pass threshold strategy (implemented via Canny edge detection) to isolate high-frequency signals, which directly dictate Gaussian refinement. This approach outperforms naive mean magnitude because it suppresses dominant low-frequency noise and targets the high-frequency geometric details that require denser Gaussian representation.

### [Densification and Splitting](20677-densification-and-splitting.md)
Densification and splitting is a training strategy for 3D Gaussian Splatting that adapts the primitive population to scene complexity during optimization. It addresses depth error and surface bumps or protrusions caused by standard densification methods by subdividing large Gaussians. Unlike sibling strategies that focus on reduction, it focuses on constructive growth guided by scale, gradient, or error thresholds.

### [LiDAR-Guided Structural Initialization](20693-lidar-guided-structural-initialization.md)
LiDAR-Guided Structural Initialization is a method for initializing the geometric structure and density priors of a sparse voxel grid for driving scene reconstruction within the DrivingVoxels framework.

### [Gaussian Pruning and Removal](21353-gaussian-pruning-and-removal.md)
Gaussian Pruning and Removal is a family of optimization techniques in 3D Gaussian Splatting (3DGS) that reduces the number of Gaussian primitives by eliminating redundant or low-contribution splats [G]. It solves the problem of excessive memory consumption and computational overhead caused by the large number of Gaussians generated during training. Unlike densification control which limits freedom, these methods are applied post-densification or during optimization to guarantee real-time rendering for large-scale scenes with nearly identical rendering quality while significantly reducing Gaussian count and storage.

### [Steepest Descent Density Control](23911-steepest-descent-density-control.md)
Steepest Descent Density Control defines the perturbed density as a weighted sum of component densities and derives exact analytical formulas for the gradients and Hessians of the loss with respect to perturbed parameters and weights at $\epsilon=0$. It distinguishes itself from sibling methods like [Adaptive Gaussian Refinement Strategy](16570-adaptive-gaussian-refinement-strategy.md), [Spectrum and Edge-based Gaussian Splat Count Estimation](19432-spectrum-and-edge-based-gaussian-splat-count-estimation.md), [Densification and Splitting](20677-densification-and-splitting.md), [LiDAR-Guided Structural Initialization](20693-lidar-guided-structural-initialization.md), and [Gaussian Pruning and Removal](21353-gaussian-pruning-and-removal.md) by explicitly modeling the interaction between component weights and the volume rendering equation through these analytical Hessian derivations.

### Standard Downstream Protocols
A standardized training and evaluation pipeline for classification and part segmentation tasks using Gaussian inputs [S3, unofficial]. For ModelNet10/40, use 1,024 Gaussians, 64 groups of 32, and all 14 attributes [S3, unofficial]. Run full fine-tuning, linear probing, and three-layer MLP probing for 300 epochs with AdamW, learning rate 1e-3, weight decay 0.05, 5 warm-up epochs, and total batch size 256 [S3, unofficial]. For linear and MLP probing, freeze the encoder and update only the classifier [S3, unofficial]. For ShapeNet-Part, use 2,048 Gaussians, 128 groups of 32, batch size 16, learning rate 1e-4, and 300 epochs [S3, unofficial].

### RAIN-GS
A method that initializes Gaussians sparsely with large variance from the SfM point cloud and progressively applies low-pass filtering to avoid 2D Gaussian projections smaller than a pixel, addressing sensitivity to initialization [S4, unofficial].

### Photometric Stereo with Gaussian Splatting
A calibrated photometric stereo method that reconstructs 3D normal maps from multiple images with different lighting by optimizing Gaussian Splatting parameters using inverse rendering and a Lambertian reflectance model [S5]. It uses the Lambertian model $I(x,y) \propto l^T \cdot n(x,y)$ to calculate self-occlusions (shadows) by analyzing if surfaces are aligned with the light direction, enabling view-dependent rendering despite a fixed camera [S5]. The loss function minimizes $L = L_c + L_n$, where $L_c$ is the L1 photometric loss and $L_n$ is a normal regularization term ensuring Gaussians align with the true object surface, calculated via the gradient of the depth map [S5].

### 3DGSR Initialization and Adaptive Control
For synthetic data, initialize the implicit function as a sphere and randomly initialize Gaussian positions [S6]. Increase the number of 3D Gaussian primitives during training following the adaptive control strategy in 3DGS [S6]. Implemented with CUDA and tinycudann, building upon the framework of 3DGS, with customized normal and depth maps CUDA rendering kernel [S6].

### Selective Gaussian Update
A strategy to selectively update Gaussian primitive positions using rendered geometric cues (depth/normal) instead of continuous densification, which degrades under sparse views [S7]. It warps an image patch from a source view to a target view using the Gaussian primitive's position $\mathbf{p}$ and orientation $\mathbf{R}$ along with camera pose [S7]. It computes NCC for Gaussian primitive warping (NCCG) and for warping using rendered pixel-wise depth and normals (NCCR) [S7]. If NCCR > NCCG, reproject the rendered depth into a 3D point and update the position of the corresponding Gaussian primitive [S7]. Update frequency is every 100 training steps [S7].

### Phased Optimization Schedule
A training strategy that separates geometric and semantic optimization into phases to prevent unstable gradients and chaotic densification caused by simultaneous optimization [S8]. Phase 1: Set semantic learning rate to zero [S8]. Optimize only spatial geometry and photometric appearance using visual loss functions [S8]. Wait for geometric structure to stabilize and Gaussian primitives to settle into approximate spatial locations [S8]. Phase 2: Gradually warm up the semantic learning rate to activate semantic embedding optimization [S8]. Simultaneous optimization of geometry and semantics from initialization causes unstable gradients, chaotic densification, poor spatial convergence, and failure to localize semantic concepts [S8].

## Operating characteristics
*   **Time Complexity:** Training time scales with the number of iterations (e.g., 500k for generative, 300 epochs for classification) and the number of Gaussians [S2][S3, unofficial].
*   **Memory Complexity:** Scales with the number of Gaussians and their attributes (position, scale, rotation, opacity, SH coefficients, and potentially semantic embeddings) [S8].
*   **Performance:**
    *   Generative Decoding: Achieves high image similarity (MSE, LPIPS, ID similarity) on 10k test images [S2].
    *   Classification: ModelNet10/40 results show variability; 1K Gaussians are sufficient for transfer learning [S3, unofficial].
*   **Strengths:** Phased optimization stabilizes semantic alignment [S8]. Selective updates improve geometry in sparse views [S7].
*   **Limitations:** Sensitive to initialization [S4, unofficial]. Simultaneous optimization fails [S8]. Sparse views require specialized handling [S7].

## Background
3D Gaussian Splatting was introduced as a real-time explicit scene representation [G]. Subsequent work has focused on optimizing its training configuration for various tasks, including generative modeling [S2], semantic understanding [S8], and photometric stereo [S5]. The challenges of training stability, particularly with semantic embeddings and sparse data, have led to the development of phased schedules and selective update strategies [S7, S8].

## Sources
[S1] VoxelTTO: Voxel-Aligned Feed-Forward 3D Gaussian Splatting with Test-Time Optimization, https://doi.org/10.48550/arxiv.2609.21498, fetched 2026-10-26 (unofficial)
[S2] Gaussian Splatting Decoder for 3D-aware Generative Adversarial Networks, https://doi.org/10.1109/cvprw63382.2024.00794, fetched 2026-10-29
[S3] Gaussian-JEPA: Joint-Embedding Predictive Learning for 3D Gaussian Splats, https://arxiv.org/abs/2608.15651v1, fetched 2026-10-26 (unofficial)
[S4] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S5] Photometric Stereo Using Gaussian Splatting And Inverse Rendering, https://hal.science/hal-05553367v1, fetched 2026-10-26
[S6] 3DGSR: Implicit Surface Reconstruction with 3D Gaussian Splatting, https://doi.org/10.1145/3687952, fetched 2026-10-26
[S7] Sparse2DGS: Geometry-Prioritized Gaussian Splatting for Surface Reconstruction from Sparse Views, https://doi.org/10.1109/CVPR52734.2025.01056, fetched 2026-10-29
[S8] Open-World 3D Vision-Language Scene Representation with Gaussian Splatting and Cross-Modal Alignment, https://doi.org/10.66238/jaiec72, fetched 2026-10-26
