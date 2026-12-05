# Progressive and Multi-stage Training

Also called: Multi-stage Optimization, Curriculum Learning for Gaussians, Progressive Densification

## Overview
Progressive and Multi-stage Training refers to a family of optimization strategies that partition the training of 3D Gaussian Splatting (3DGS) into discrete phases with distinct objectives, parameter sets, or supervision signals. It solves the problem of optimization instability, local minima, and inefficient primitive distribution that arise when attempting to simultaneously learn geometry, appearance, camera poses, and high-frequency details in a single monolithic pass [S1, unofficial][S2, S3, S4, S5, S6, S7]. Unlike single-stage training, which often suffers from poor initialization or conflicting gradient signals, these methods decouple complex tasks—such as pose estimation, coarse geometry, fine appearance, and dynamic updates—into sequential or interleaved stages [15018-multi-stage-training-with-pose-prediction.md][12921-curriculum-learning-with-slice-and-voxel-supervision.md].

## Shared principles
The family shares the core mechanism of **temporal decoupling**: the optimization trajectory is segmented into stages where specific subsets of parameters are active, frozen, or updated with different learning rates and loss functions [15018-multi-stage-training-with-pose-prediction.md][23984-two-stage-multi-update.md].

1.  **Stage Segmentation:** Training is divided into $K$ stages. Each stage $k$ has a specific goal (e.g., initialization, refinement, generalization) and a defined set of trainable parameters $\Theta_k \subseteq \Theta_{total}$ [15018-multi-stage-training-with-pose-prediction.md][23984-two-stage-multi-update.md].
2.  **Parameter Freezing/Unfreezing:** Parameters learned in earlier stages are often frozen in subsequent stages to preserve stable priors (e.g., geometry or pose) while refining others (e.g., color or pose-free attributes) [15018-multi-stage-training-with-pose-prediction.md].
3.  **Curriculum Progression:** The complexity of the supervision signal or the resolution of the data increases over time. For example, training may start with low-resolution images or sparse voxel supervision before transitioning to full-resolution photometric loss or slice-based supervision [12921-curriculum-learning-with-slice-and-voxel-supervision.md][7173-hybrid-coarse-to-fine-strategy.md].
4.  **Cadence Adjustment:** The frequency of parameter updates may change between stages. For instance, dense updates (every iteration) are used during initial densification, while multi-update schedules (every $N$ iterations) are applied post-densification to stabilize convergence [23984-two-stage-multi-update.md].

## Subtopics

### [Hybrid Coarse-to-Fine Strategy](7173-hybrid-coarse-to-fine-strategy.md)
*   **What it is:** A two-stage approach that separates coarse initialization from fine-grained refinement.
*   **Distinction:** Decouples the establishment of rough geometric structure from the recovery of high-frequency details, preventing the optimizer from getting stuck in local minima associated with poor initial geometry [7173-hybrid-coarse-to-fine-strategy.md].
*   **When to choose:** When single-stage training yields degraded performance due to initialization quality or when the scene has complex geometry requiring stable global structure before local detail [7173-hybrid-coarse-to-fine-strategy.md].

### [Training Objective and Densification](7448-training-objective-and-densification.md)
*   **What it is:** A strategy for MeshGS that integrates explicit mesh representation into the training loop.
*   **Distinction:** Modifies densification to sample primitives directly from mesh triangles for "tightly-bound" splats, rather than relying solely on gradient-based position updates, and introduces surface-aware losses (normal consistency, projection) [7448-training-objective-and-densification.md].
*   **When to choose:** When reconstructing scenes with explicit mesh geometry to prevent Gaussians from drifting away from the surface or expanding uncontrollably [7448-training-objective-and-densification.md].

### [Fine-tuning](9138-fine-tuning.md)
*   **What it is:** Per-scene optimization that refines an initial Gaussian representation (from generative or feed-forward sources) to achieve high-fidelity reconstruction.
*   **Distinction:** Focuses on the refinement phase after initialization, iteratively adjusting geometry, color, and opacity to minimize rendering loss, distinct from static initialization methods [9138-fine-tuning.md].
*   **When to choose:** When adapting a pre-trained model or generative point cloud to a specific scene or visual mode (e.g., stylization) [9138-fine-tuning.md].

### [Curriculum Learning with Slice and Voxel Supervision](12921-curriculum-learning-with-slice-and-voxel-supervision.md)
*   **What it is:** A two-stage curriculum for volume rendering that alternates between sparse voxel supervision and slice-based supervision.
*   **Distinction:** Explicitly leverages geometric alignment with the shear-warp rendering pipeline, decoupling global spatial structure learning from local planar details [12921-curriculum-learning-with-slice-and-voxel-supervision.md].
*   **When to choose:** For volumetric data (e.g., MRI) where standard view-based supervision leads to instability or incomplete coverage [12921-curriculum-learning-with-slice-and-voxel-supervision.md].

### [Multi-stage Training with Pose Prediction](15018-multi-stage-training-with-pose-prediction.md)
*   **What it is:** A three-stage process for feed-forward 3DGS that progressively unfreezes parameters and removes camera supervision.
*   **Distinction:** Decouples geometry/attribute learning from pose estimation to prevent error propagation, transitioning from pose-conditioned to pose-free inference [15018-multi-stage-training-with-pose-prediction.md].
*   **When to choose:** When jointly optimizing camera poses and Gaussian attributes causes instability or incorrect poses corrupt the Gaussian distribution [15018-multi-stage-training-with-pose-prediction.md].

### [Free-View Training (FVT)](15162-free-view-training-fvt.md)
*   **What it is:** A training strategy for generalizable 3DGS that adds geometrical constraints on Gaussian localization.
*   **Distinction:** Trains on long sequences with random context view sampling to disentangle model performance from the specific number of input views, enabling robust novel view synthesis across broader view ranges [15162-free-view-training-fvt.md].
*   **When to choose:** For generalizable models that must handle varying view densities and input counts [15162-free-view-training-fvt.md].

### [Training Loop with Mixed Losses and Post-Processing](17879-training-loop-with-mixed-losses-and-post-processing.md)
*   **What it is:** The core execution engine integrating photometric, geometric, and regularization losses with dynamic SH degree progression.
*   **Distinction:** Dynamically manages spherical harmonic degree, optional bilateral grid refinement, and visibility-aware optimizer stepping within the iterative loop [17879-training-loop-with-mixed-losses-and-post-processing.md].
*   **When to choose:** As the foundational training loop for other densification and multi-stage strategies [17879-training-loop-with-mixed-losses-and-post-processing.md].

### [Training Loop with Structure-Aware Densification](22986-training-loop-with-structure-aware-densification.md)
*   **What it is:** Accelerates training by replacing reactive densification with structure-aware densification using precomputed multi-scale structure tensors.
*   **Distinction:** Estimates local frequency requirements to densify only where high-frequency details exist, significantly reducing training iterations compared to standard gradient-based densification [22986-training-loop-with-structure-aware-densification.md].
*   **When to choose:** When standard 3DGS convergence is too slow or results in over-densification [22986-training-loop-with-structure-aware-densification.md].

### [Two-Stage Multi-Update](23984-two-stage-multi-update.md)
*   **What it is:** A technique that decouples the frequency of parameter updates from the iteration count, gating multi-update cadence to the post-densification phase.
*   **Distinction:** Uses dense updates ($N=1$) during pre-densification for rapid convergence, then switches to multi-update ($N=5$) post-densification to stabilize geometry and reduce overfitting [23984-two-stage-multi-update.md].
*   **When to choose:** To improve rendering fidelity by preventing the degradation in quality caused by applying multi-update schedules too early [23984-two-stage-multi-update.md].

### Progressive Propagation Strategy
*   **Definition:** Introduces a progressive propagation strategy to expand the Gaussian cloud, ensuring smooth expansion and better coverage [S1, unofficial].
*   **Context:** Used in GaussianPro to manage the growth of the point cloud during training [S1, unofficial].

### Interleaved Densification
*   **Step:** Alternates between spatial and temporal densification every 2 epochs to avoid Gaussians failing to reconstruct either motion or appearance detail [S2].
*   **Context:** Applied in adaptive spatio-temporal 3DGS for scenes with oscillatory motion [S2].

### Two-Stage Training Scheme for FWD-U
*   **Definition:** Decouples depth network initialization from full model training to improve stability and performance [S3].
*   **Step:** Stage 1 constructs RGB point clouds, projects them to target views, aggregates them, and optimizes the depth network using photometric loss. Stage 2 freezes or continues training the depth network and jointly trains the entire model (spatial feature network, MLP, renderer, transformer, refinement module) [S3].
*   **Parameter:** Performance improvement of approximately 0.4 dB PSNR gain [S3].
*   **Pitfall:** Jointly training the depth network and other components from scratch causes instability [S3].

### Two-Stage Triplane and MLP Training
*   **Step:** Stage 1 jointly trains triplanes and MLP on a subset of 500 randomly selected shapes (batch size 1 object, 500k occupancy points, 200 epochs, lr 1e-3). Stage 2 freezes the shared MLP and trains triplane features for each object individually (batch size 200k occupancy points, 30 epochs, lr 1e-3) [S4].
*   **Parameter:** Triplane feature dimension: $128 \times 128 \times 32 \times 3$. Triplane initialization: normal distribution with std 0.1. MLP: Fourier feature mapping (scale 1) + 3 FC layers of dim 128 with ReLU [S4].
*   **Number:** Stage 1 training time: ~1 day on RTX 2080ti. Stage 2: 10 minutes per shape on RTX 2080ti [S4].

### Continual Model Refinement
*   **Step:** Augments the initial model with larger sets of closer-up images (64 or 512) to simulate prolonged user interaction. Optimizes for up to 4000 iterations, including 400 iterations of densification [S5].
*   **Parameter:** Final Gaussian count grows to between 20k and 50k. Training proceeds at over 500 iterations per second [S5].
*   **Pitfall:** Improvement becomes marginal after 2000 iterations. Using foveated and subsequently undistorted views decreases quality metrics by 5-10% [S5].
*   **Comparison:** Fixed foveation center and variable foveation points yield less than 1% quality difference [S5].

### Projection-Based Frequency Violation Metric
*   **Definition:** A densification trigger applying a three-channel anisotropic criterion where each Gaussian axis is evaluated against its own directional frequency content [S6].
*   **Number:** On Mip-NeRF360, $\eta^{(proj)}$ achieves PSNR 27.20 and LPIPS 0.203, compared to the scalar metric's PSNR 27.25 and LPIPS 0.197 [S6].
*   **Comparison:** Theoretically more precise but yields worse perceptual quality (LPIPS) because it relies on accurate axis-direction alignment that is not yet optimized during training [S6].

### Two-Stage Pipeline Training
*   **Step:** Stage 1 trains the Neural Transformation Cache (NTC) for 150 iterations. Stage 2 trains the additional 3DGs for 100 iterations [S7].
*   **Parameter:** Learning rate for mean of 3DGs in Stage 2: 0.0024. Learning rate for rotation quaternion of 3DGs in Stage 2: 0.015 [S7].

## Background
Progressive and multi-stage training strategies emerged as 3D Gaussian Splatting evolved from a per-scene optimization technique to a generalizable, real-time, and dynamic rendering framework. The original 3DGS paper [16882-3d-gaussian-splatting-optimization-heuristics.md] utilized a single-stage optimization with periodic densification. However, as applications expanded to feed-forward generalizable models (e.g., [15018-multi-stage-training-with-pose-prediction.md], [15162-free-view-training-fvt.md]), volumetric data ([12921-curriculum-learning-with-slice-and-voxel-supervision.md]), and dynamic scenes ([S2]), the limitations of single-stage training became apparent. Issues such as pose-geometry coupling errors, instability in depth network initialization ([S3]), and inefficient densification ([22986-training-loop-with-structure-aware-densification.md]) necessitated the decoupling of training phases. Methods like GaussianPro ([S1, unofficial]) and GaussianPro-like strategies ([S1, unofficial]) introduced progressive propagation to manage cloud expansion, while others like FWD-U ([S3]) and 3DGStream ([S7]) adopted two-stage schemes to stabilize complex architectures. The family continues to grow with strategies addressing specific bottlenecks like update cadence ([23984-two-stage-multi-update.md]) and structural frequency awareness ([22986-training-loop-with-structure-aware-densification.md]).

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion, https://doi.org/10.1111/cgf.70410, fetched 2026-10-26
[S3] FWD: Real-time Novel View Synthesis with Forward Warping and Depth, https://doi.org/10.1109/cvpr52688.2022.01526, fetched 2026-10-29
[S4] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
[S5] Hybrid Foveated Path Tracing with Peripheral Gaussians for Immersive Anatomy, https://doi.org/10.1109/vr67842.2026.00078, fetched 2026-10-26
[S6] Faster 3D Gaussian Splatting Convergence via Structure-Aware Densification, https://doi.org/10.1145/3799902.3811212, fetched 2026-10-30
[S7] 3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52733.2024.01954, fetched 2026-11-01
