# Progressive and Multi-stage Training

Also called: Multi-stage Optimization, Curriculum Training for Gaussians

## Overview
Progressive and Multi-stage Training refers to a family of optimization strategies that partition the training of 3D Gaussian Splatting (3DGS) into distinct temporal phases or hierarchical stages [G]. It solves the problem of instability and suboptimal convergence that arises when attempting to optimize geometry, appearance, camera poses, and primitive density simultaneously in a single monolithic loop [G]. By decoupling these objectives—such as initializing coarse geometry before refining details, or stabilizing poses before optimizing Gaussians—it ensures robust convergence to high-fidelity novel view synthesis [G]. It sets itself apart from single-stage training methods by explicitly managing the complexity of the optimization landscape through staged constraints, differing from sibling methods like [GroupFlow](6351-groupflow.md) which focus on temporal coherence, or [3DGS-MCMC](7852-3dgs-mcmc.md) which uses sampling-based inference rather than staged gradient descent [G].

## Shared principles
The core mechanism involves partitioning the optimization timeline into sequential phases, where the set of trainable parameters, the loss functions, or the supervision signals change between phases [G]. Common principles include:
1.  **Decoupling of Objectives:** Separating the learning of extrinsic parameters (camera poses) from intrinsic parameters (Gaussian attributes) or separating geometry initialization from appearance refinement [G].
2.  **Progressive Constraint Relaxation:** Starting with strong constraints (e.g., ground-truth pose supervision, coarse geometry) and gradually relaxing them (e.g., pose-free optimization, fine detail densification) to guide the optimizer out of local minima [G].
3.  **Hierarchical Refinement:** Moving from low-frequency or global structural learning to high-frequency or local detail learning, often by adjusting the learning rate, the active Spherical Harmonic (SH) degree, or the densification frequency [G].

## Subtopics

### [Hybrid Coarse-to-Fine Strategy](7173-hybrid-coarse-to-fine-strategy.md)
A training strategy that partitions optimization into a coarse initialization phase and a fine refinement phase. It solves the challenge of initializing primitives without manual tuning by ensuring uniform distribution proportional to spatial impact. Unlike single-stage training, it decouples initialization from refinement, allowing topology to adapt to scene complexity.

### [Training Objective and Densification](7448-training-objective-and-densification.md)
Defines the optimization for **MeshGS**, a variant aligning primitives with an explicit mesh. It solves the problem of Gaussians drifting from geometry by introducing projection loss and scale regularization for "tightly-bound" splats. It differs from standard 3DGS by partitioning splats into tightly-bound ($G^t$) and loosely-bound ($G^l$) sets, applying mesh-aware constraints only to $G^t$.

### [Fine-tuning](9138-fine-tuning.md)
Refers to per-scene optimization applied after an initial representation (e.g., sparse point cloud or feed-forward prediction) is established. It solves the problem of initializing high-quality radiance fields from limited/noisy data. It sets itself apart from [Hybrid Coarse-to-Fine Strategy](7173-hybrid-coarse-to-fine-strategy.md) by focusing on the refinement phase of a single scene rather than hierarchical construction, and from [Curriculum Learning with Slice and Voxel Supervision](12921-curriculum-learning-with-slice-and-voxel-supervision.md) by operating in image space with standard losses.

### [Curriculum Learning with Slice and Voxel Supervision](12921-curriculum-learning-with-slice-and-voxel-supervision.md)
Addresses instability in shear-warp rendering by alternating between global spatial constraints (voxel supervision) and local structural continuity (slice supervision). It sets itself apart from [Hybrid Coarse-to-Fine Strategy](7173-hybrid-coarse-to-fine-strategy.md) by leveraging geometric alignment with the rendering pipeline rather than resolution hierarchies. Unlike [Training Objective and Densification](7448-training-objective-and-densification.md), it prioritizes global approximation stability.

### [Multi-stage Training with Pose Prediction](15018-multi-stage-training-with-pose-prediction.md)
Addresses instability in jointly optimizing Gaussian attributes and camera poses. It decouples learning into three phases: (1) Initial geometry/appearance learning with pose supervision; (2) Pose-corrected refinement using ground-truth poses; (3) End-to-end pose-free fine-tuning. This prevents gradient interference between geometry and extrinsic parameters.

### [Free-View Training (FVT)](15162-free-view-training-fvt.md)
A strategy for generalizable 3DGS that adds geometrical constraints on primitive localization. It disentangles model performance from the specific number of input views, enabling robust synthesis across broader view ranges. Unlike standard training, it supervises image renderings in broader view interpolations, contributing to depth estimation accuracy.

### [Training Loop with Mixed Losses and Post-Processing](17879-training-loop-with-mixed-losses-and-post-processing.md)
Defines the iterative optimization step integrating photometric reconstruction, depth supervision, bilateral grid appearance refinement, and parameter regularization. It distinguishes itself by explicitly handling multi-modal losses and post-rasterization corrections within the standard gradient descent loop, rather than as separate stages.

### [Training Loop with Structure-Aware Densification](22986-training-loop-with-structure-aware-densification.md)
Accelerates training by replacing reactive densification with a frequency-aware strategy that splits Gaussians based on local image structure. It solves slow convergence by ensuring primitives are placed early to capture high-frequency details, reducing training time by up to 18x. Unlike sibling methods relying on opacity/gradient thresholds, it precomputes multi-scale structure tensors.

### [Two-Stage Multi-Update](23984-two-stage-multi-update.md)
Applies Multi-Update (MU) operations in two distinct phases to prevent rendering quality degradation while reducing computational overhead. It distinguishes itself by decoupling the frequency of parameter optimization from the iteration count, leveraging the observation that optimization speed slows after densification stabilizes. Unlike [Hybrid Coarse-to-Fine Strategy](7173-hybrid-coarse-to-fine-strategy.md), it focuses on update cadence adjustment.

### Progressive Propagation Strategy
- **Definition:** Introduces a progressive propagation strategy to expand the Gaussian cloud, ensuring smooth expansion and better coverage [S1, unofficial].
- **Context:** Part of the GaussianPro method, which computes a local perceptual error map using a lightweight vision-transformer head and densifies only where SSIM falls below a dynamic threshold [S1, unofficial].

### Interleaved Densification
- **Step:** Alternates between spatial and temporal densification every 2 epochs to avoid Gaussians failing to reconstruct either motion or appearance detail [S2].

### Two-Stage Training Scheme for FWD-U
- **Definition:** A training strategy that decouples depth network initialization from full model training to improve stability and performance [S3].
- **Step:**
    1.  Construct RGB point clouds for each input view [S3].
    2.  Project point clouds to the target view using a differentiable point cloud renderer [S3].
    3.  Aggregate all point clouds from input views to render RGB images at the target view [S3].
    4.  Optimize the depth network using a photometric loss between rendered target views and ground truth target images [S3].
    5.  Freeze or continue training the initialized depth network and jointly train the entire model (spatial feature network, MLP, renderer, transformer, refinement module) [S3].
- **Parameter:** Performance improvement of approximately 0.4 dB PSNR gain [S3].
- **Pitfall:** Jointly training the depth network and other components from scratch causes instability [S3].

### Two-Stage Triplane and MLP Training
- **Step:**
    1.  Stage 1: Jointly train triplanes and MLP on a subset of 500 randomly selected shapes [S4]. Use a batch size of 1 object per iteration and 500k occupancy values points per object [S4]. Train for 200 epochs with a learning rate of $10^{-3}$ [S4].
    2.  Stage 2: Freeze the shared MLP. Train triplane features for each object individually using a batch size of 200k occupancy values per object [S4]. Train for 30 epochs with a learning rate of $10^{-3}$ [S4].
- **Parameter:** Triplane feature dimension: $128 \times 128 \times 32 \times 3$. Triplane initialization: values drawn from a normal distribution with standard deviation 0.1 [S4]. MLP architecture: Fourier feature mapping layer (scale factor 1) followed by 3 fully connected layers of dimension 128, each with ReLU activation [S4].
- **Number:** Stage 1 training time: approximately 1 day on a single RTX 2080ti. Stage 2 training time: 10 minutes per shape on an RTX 2080ti [S4].

### Continual Model Refinement
- **Step:** Augment the initial model with larger sets of closer-up images (64 or 512 images) to simulate prolonged user interaction [S5]. Optimize the model for up to 4000 iterations, including 400 iterations of densification to capture finer details [S5].
- **Parameter:** Final Gaussian count grows to between 20k and 50k [S5].
- **Pitfall:** Improvement becomes marginal after 2000 iterations. Using foveated and subsequently undistorted views for training decreases quality metrics by 5-10% depending on the scene [S5].
- **Complexity:** Training proceeds at over 500 iterations per second [S5].
- **Comparison:** Fixed foveation center and variable foveation points yield less than 1% quality difference [S5].

### Projection-Based Frequency Violation Metric
- **Definition:** A densification trigger applying a three-channel anisotropic criterion where each Gaussian axis is evaluated against its own directional frequency content [S6].
- **Number:** On Mip-NeRF360, $\eta^{(proj)}$ achieves PSNR 27.20 and LPIPS 0.203, compared to the scalar metric $\eta$ which achieves PSNR 27.25 and LPIPS 0.197 [S6].
- **Comparison:** Theoretically more precise than the scalar wavelength metric, but yields worse perceptual quality (LPIPS) in practice because it relies on accurate axis-direction alignment that is not yet optimized during training [S6].

### Two-Stage Pipeline Training
- **Step:**
    1.  Stage 1: Train the Neural Transformation Cache (NTC) for 150 iterations [S7].
    2.  Stage 2: Train the additional 3DGs for 100 iterations [S7].
- **Parameter:** Learning rate for mean of 3DGs in Stage 2: 0.0024. Learning rate for rotation quaternion of 3DGs in Stage 2: 0.015 [S7].

## Background
Progressive and multi-stage training strategies emerged as 3D Gaussian Splatting evolved from a static reconstruction technique to a dynamic, generalizable, and real-time rendering framework [G]. The original 3DGS paper [16882-3d-gaussian-splatting-optimization-heuristics.md] utilized a single-stage optimization with periodic densification [G]. However, as applications expanded to include feed-forward generalizable models (e.g., [15018-multi-stage-training-with-pose-prediction.md]), dynamic scenes (e.g., [S2]), and mesh-aligned representations (e.g., [7448-training-objective-and-densification.md]), researchers identified that joint optimization of geometry, appearance, and extrinsics led to instability [G]. Methods like [15018-multi-stage-training-with-pose-prediction.md] introduced staged pose learning to prevent gradient interference [G]. Similarly, [S4] and [S3] adopted two-stage schemes to initialize depth networks or triplane features before full model training [S4][S3]. The concept of curriculum learning, as seen in [12921-curriculum-learning-with-slice-and-voxel-supervision.md], was adapted from volume rendering to guide Gaussian initialization [G]. These strategies are now standard in advanced 3DGS variants to ensure convergence in complex optimization landscapes [G].

## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
[S2] Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion, https://doi.org/10.1111/cgf.70410, fetched 2026-10-26
[S3] FWD: Real-time Novel View Synthesis with Forward Warping and Depth, https://doi.org/10.1109/cvpr52688.2022.01526, fetched 2026-10-29
[S4] 3D Neural Field Generation Using Triplane Diffusion, https://doi.org/10.1109/cvpr52729.2023.02000, fetched 2026-10-26
[S5] Hybrid Foveated Path Tracing with Peripheral Gaussians for Immersive Anatomy, https://doi.org/10.1109/vr67842.2026.00078, fetched 2026-10-26
[S6] Faster 3D Gaussian Splatting Convergence via Structure-Aware Densification, https://doi.org/10.1145/3799902.3811212, fetched 2026-10-30
[S7] 3DGStream: On-the-Fly Training of 3D Gaussians for Efficient Streaming of Photo-Realistic Free-Viewpoint Videos, https://doi.org/10.1109/cvpr52733.2024.01954, fetched 2026-11-01
