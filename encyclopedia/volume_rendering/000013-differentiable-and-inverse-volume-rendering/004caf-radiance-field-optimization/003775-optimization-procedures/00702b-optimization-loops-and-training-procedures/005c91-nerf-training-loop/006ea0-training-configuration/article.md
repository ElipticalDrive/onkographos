# Training Configuration


## Overview
Training Configuration specifies the hyperparameters, optimization schedules, and procedural settings required to converge a Neural Radiance Field (NeRF) or implicit surface representation during differentiable volume rendering [S1, S3, S9, S10, S18, S19][S20, unofficial]. It defines learning rates, batch sizes, sampling strategies, and regularization terms [S1, S3, S9, S10, S18, S19][S20, unofficial]. It differs from [Learning Rate Scheduling](2701-learning-rate-scheduling.md) and [Mixed Precision Training](2766-mixed-precision-training.md) by focusing on the structural orchestration of the training state (e.g., which parameters are updated, how data is batched) rather than numerical precision or adaptive step sizing [G].

## How it works
### Inputs and Outputs
*   **Inputs:** Scene data (images, poses), model architecture definition, target resolution, and hardware constraints.
*   **Outputs:** A configured training environment including optimizer state, learning rate scheduler, and data loaders ready for the [Training Loop Setup](1522-training-loop-setup.md) [G].

### Data Structures and Layouts
The configuration is typically stored in a configuration object or command-line arguments [G]. Key fields include:
*   `optimizer`: String identifier (e.g., "Adam", "RMSProp") and hyperparameters (`betas`, `eps`, `weight_decay`) [S1, S3, S4, S5, S9, S10, S18, S19][S20, unofficial].
*   `learning_rate`: Initial scalar value, often split by parameter group (e.g., `lr0` for embeddings, `lr1` for networks) [S20, unofficial].
*   `batch_size`: Number of rays or pixels per iteration [S1, S3, S4, S6, S9, S10, S12, S16, S19].
*   `iterations`: Total number of optimization steps, varying by method (e.g., 10k [S4], 25k [S5], 100k [S10], 200k [S19]) [S4, S5, S10, S19][S20, unofficial].
*   `sampling_strategy`: Parameters for ray sampling (e.g., number of points per ray, coarse/fine stage splits) [S4, S6].

### Numbered Steps for Configuration
1.  **Initialize Optimizer:** Select the optimizer (typically Adam) and set hyperparameters. Common defaults are $\beta_1=0.9$, $\beta_2=0.99$ or $0.999$, and $\epsilon=10^{-15}$ [S5, S9, S10, S18][S20, unofficial].
2.  **Set Learning Rates:** Assign initial learning rates. For multi-component models (e.g., grids vs. MLPs), use different rates (e.g., $0.1$ for voxel grids, $10^{-3}$ for MLPs) [S4, S12]. For generalizable models, rates may be lower (e.g., $5 \times 10^{-4}$) [S21].
3.  **Configure Sampling:** Define the number of rays per batch and points per ray. For coarse-to-fine strategies, specify points for coarse ($N_c$) and fine ($N_f$) stages (e.g., 64 and 128) [S6]. Define point distribution (e.g., 2:2:1 split of surface, near, and uniform samples) [S1].
4.  **Apply Regularization:** Set weight decay for specific components (e.g., $0.1$ for hash grid values) [S9] or noise injection (e.g., $\sigma=0.1$ for SDF inputs) [S3].
5.  **Schedule Updates:** Define learning rate decay (e.g., exponential decay) and iteration-specific events (e.g., upsampling, pruning) [S4, S19][S20, unofficial].

### Formulas
*   **Learning Rate Decay (LambdaLR):**
    $$ \text{lr}(iter) = \text{init\_lr} \times 0.1^{\min(\frac{iter}{\text{total\_iters}}, 1)} $$
    [S20, unofficial]
*   **Dynamic Frequency Masking (FreeNeRF):**
    $$ \alpha_i(t, T, L) = \begin{cases} 1 & \text{if } i \le \lfloor \frac{t \cdot L}{T} \rfloor \\ \frac{t \cdot L}{T} - \lfloor \frac{t \cdot L}{T} \rfloor & \text{if } \lfloor \frac{t \cdot L}{T} \rfloor < i \le \lfloor \frac{t \cdot L}{T} \rfloor + 3 \\ 0 & \text{if } i > \lfloor \frac{t \cdot L}{T} \rfloor + 3 \end{cases} $$
    Where $t$ is current iteration, $T$ is total iterations, and $L$ is tensor component length [S22, unofficial].
*   **Loss Function (General):**
    $$ \mathcal{L} = \mathcal{L}_{L2} + \lambda_{SSIM} \mathcal{L}_{SSIM} $$
    [S8]

### Parameters with Typical Values
*   **Optimizer:** Adam [S1, S3, S4, S5, S9, S10, S18, S19][S20, unofficial].
*   **Learning Rate:** $10^{-4}$ to $10^{-2}$ depending on component [S3, S4, S5, S9, S12][S20, unofficial].
*   **Batch Size (Rays):** 1024 to 8192 [S3, S4, S6, S10, S16].
*   **Iterations:** 10,000 to 200,000 [S4, S10, S19][S20, unofficial].
*   **Weight Decay:** $0.05$ for latent codes [S3], $0.1$ for hash grids [S9], $2 \times 10^{-5}$ for MLPs [S18].

### Edge Cases and Pitfalls
*   **Optical Flow Errors:** Inaccurate optical flow estimation can cause training errors; handled by disabling multi-sampling in later training phases [S10].
*   **Overfitting:** High-frequency details may suffer from artifacts in complex scenes (e.g., "Drums" scene); dynamic frequency masking helps mitigate this [S22, unofficial].
*   **Convergence in Unbounded Scenes:** Eikonal regularizer may hinder convergence in complex unbounded scenes (e.g., TnT); it should be disabled [S25].
*   **Block Pruning:** Blocks at finer scales with residual L2 norm below $10^{-4}$ should be removed to maintain sparsity [S18].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def configure_training(model_params, config):
    """
    Configures the training loop for a NeRF model.
    Returns optimizer state, scheduler state, and sampling parameters.
    """
    # 1. Initialize Optimizer
    # Split parameters into groups if necessary (e.g., embeddings vs. networks)
    params = model_params.get_params(config.lr0, config.lr1)
    optimizer_state = {
        'params': params,
        'lr': config.initial_lr,
        'betas': (config.beta1, config.beta2),
        'eps': config.eps
    }
    
    # 2. Initialize Scheduler
    # Example: LambdaLR for exponential decay
    scheduler_state = {
        'type': 'LambdaLR',
        'decay_factor': config.decay_factor,
        'total_iters': config.total_iters
    }
    
    # 3. Configure Sampling Strategy
    # Example: Coarse-to-fine sampling
    coarse_points = config.coarse_samples # e.g., 64
    fine_points = config.fine_samples     # e.g., 128
    
    # 4. Setup Regularization
    # Example: Weight decay for specific components
    if config.use_hash_grid:
        optimizer_state['hash_grid_decay'] = config.hash_grid_decay # e.g., 0.1
    
    # 5. Setup Data Loader
    # Example: Random ray sampling configuration
    dataset_config = {
        'images': config.images,
        'poses': config.poses,
        'num_rays': config.batch_size_rays,
        'resolution': config.resolution
    }
    
    return optimizer_state, scheduler_state, dataset_config, coarse_points, fine_points
```

## Subtopics

### [Training Loop Setup](1522-training-loop-setup.md)
The method executes a single training iteration, including forward pass, loss computation, and optimizer update. It also sets up the training environment, including random seed fixing, data loading, log directory creation, and checkpoint reloading logic. It solves the problem of reproducibly managing the state required to train neural radiance fields or implicit surface representations by standardizing how models, optimizers, and datasets are loaded and how gradients are applied. It differs from [Learning Rate Scheduling](2701-learning-rate-scheduling.md) and [Mixed Precision Training](2766-mixed-precision-training.md) by focusing on the structural orchestration of the training state rather than numerical precision or adaptive step sizing [G].

### [Learning Rate Scheduling](2701-learning-rate-scheduling.md)
Learning Rate Scheduling adapts the step size of optimization parameters during the training of differentiable volume rendering models to stabilize convergence and accelerate detail refinement. Unlike [Training Schedule](3154-training-schedule.md), which manages the activation of loss terms and structural changes, this method focuses on the temporal decay or modulation of the learning rate magnitudes. It distinguishes itself from [Adam Optimisation with Adaptive Scaling](3093-adam-optimisation-with-adaptive-scaling.md) by applying a global or group-wise scalar multiplier to the optimizer's base step size, rather than relying on the optimizer's internal moment estimates.

### [Randomized Background Colors](2736-randomized-background-colors.md)
Randomized Background Colors is a training-time technique that replaces the fixed background color with a random sample from a uniform distribution during the compositing step. This method solves the problem of semi-transparent background artifacts and primitives that fail to cover regions matching the background color, thereby encouraging the model to reconstruct a fully opaque scene background. It is distinct from fixed-background approaches by forcing the neural field to explicitly model the background geometry rather than relying on a known constant.

### [Mixed Precision Training](2766-mixed-precision-training.md)
Mixed Precision Training accelerates NeRF optimization on CUDA devices by performing forward and backward passes in lower precision (FP16) while maintaining master weights in higher precision (FP32) to preserve numerical stability. It distinguishes itself from sibling methods by reducing memory bandwidth usage and leveraging tensor cores, whereas [Adam Optimisation with Adaptive Scaling](3093-adam-optimisation-with-adaptive-scaling.md) focuses on gradient adaptation and [Regularization and Priors](6281-regularization-and-priors.md) focuses on scene constraints [G].

### [Adam Optimisation with Adaptive Scaling](3093-adam-optimisation-with-adaptive-scaling.md)
Adam Optimisation with Adaptive Scaling is a gradient-based optimization algorithm used to update scene parameters in differentiable volume rendering and radiance field training. It solves the problem of slow or unstable convergence in high-dimensional, noisy optimization landscapes by combining the benefits of Momentum and RMSProp, adapting the learning rate for each parameter based on the history of its gradients. It sets itself apart from standard Stochastic Gradient Descent (SGD) by using adaptive learning rates that scale with the ratio of the first moment to the square root of the second moment, ensuring steady convergence even with noisy Monte Carlo gradients. Unlike siblings such as [AdamW Optimizer](9579-adamw-optimizer.md) which applies weight decay, standard Adam focuses purely on moment-based adaptive scaling, though it is often extended with specific scaling factors for different parameter types (e.g., position vs. amplitude) in Gaussian Splatting contexts.

### [Checkpoint Loading and Resume Training](3118-checkpoint-loading-and-resume-training.md)
Checkpoint loading and resume training is the procedure for restoring a model's internal state from disk to continue optimization from a previous point or to evaluate a trained model. It solves the problem of long training durations and potential interruptions by allowing the optimizer, model parameters, and auxiliary states to be reloaded exactly as they were, ensuring deterministic continuation of the training loop.

### [View Sampler](3864-view-sampler.md)
The View Sampler is an abstract base class that defines the interface for sampling context and target views during training or inference. It determines which input images (context) and which novel views (target) are used in each optimization step, enabling strategies that range from random sampling to geometry-aware selection.

### [Method-Specific Training Configurations](6267-method-specific-training-configurations.md)
This family encompasses the specific hyperparameter settings, architectural constraints, and optimization procedures required to train Neural Radiance Field (NeRF) variants and related implicit representations [G]. While the parent family [Training Configuration](2332-training-configuration.md) defines the general loop, these methods diverge in their specific choices for learning rates, batch sizes, sampling strategies, and regularization terms to balance rendering fidelity, training speed, and convergence stability.

### [Regularization and Priors](6281-regularization-and-priors.md)
Regularization and Priors impose constraints on the optimization of radiance fields to resolve ambiguities inherent in inverse rendering, such as scale ambiguity, geometric inconsistency, and ill-posedness in sparse-view or blurry inputs [G]. This family differs from sibling methods like [Learning Rate Scheduling](2701-learning-rate-scheduling.md) or [Adam Optimisation with Adaptive Scaling](3093-adam-optimisation-with-adaptive-scaling.md), which manage the optimization trajectory, by directly modifying the loss landscape or network outputs to enforce physical or perceptual consistency [G]. It builds on [Training Configuration](2332-training-configuration.md) by adding specific loss terms or architectural constraints [G].

### [Warm-start Encoding](8751-warm-start-encoding.md)
Warm-start encoding accelerates the training of neural volume representations for animated sparse volumes by initializing the network weights for each frame with the converged weights from the previous frame. It solves the problem of flickering artifacts caused by weight discontinuities in high-frequency details (e.g., thin smoke layers) when using naive cold-start training, while simultaneously reducing encoding time by a factor of 1.5–2.5 compared to independent frame training. Unlike standard cold-start methods, it leverages temporal coherency to preserve smooth transitions across frames.

### [Training Setup and Baselines](13740-training-setup-and-baselines.md)
This family defines the training configurations and baseline methods for optimizing Neural Radiance Fields (NeRF) and related volumetric representations [G]. It establishes performance upper bounds (e.g., NeRF-GT), adapts generative protocols (StyleGAN2), and implements specific architectural optimizations (Nerfstudio, NLR) to solve the problem of differentiable volume rendering optimization [G]. It differs from sibling articles by focusing on the specific hyperparameters, data pipelines, and baseline architectures rather than the general loop structure, scheduling, or loss functions [G].

### [Anchor-Based RPN Configuration](13809-anchor-based-rpn-configuration.md)
This method configures the Region Proposal Network (RPN) for object detection within NeRFs by defining a structured set of 3D bounding box anchors and a sampling strategy for loss computation. It differs from anchor-free variants by explicitly generating proposals from a predefined grid of aspect ratios and scales, requiring a positive/negative sampling ratio to balance the optimization signal.

### [NeRF Training Loss Functions](17782-nerf-training-loss-functions.md)
NeRF Training Loss Functions define the objective used to optimize the parameters of a Neural Radiance Field during the training loop [G]. The primary goal is to minimize the discrepancy between the volume-rendered images synthesized by the network and the ground-truth input images [G]. While the standard NeRF formulation relies exclusively on photometric consistency, variants extend this to include semantic, instance, or temporal constraints to handle dynamic scenes, sparse views, or multi-task learning.

### [Monte Carlo Re-localization](17785-monte-carlo-re-localization.md)
Monte Carlo re-localization is a strategy for handling outlier camera poses by employing a particle-based optimization method to find better initializations during the training phase of neural radiance fields. It specifically addresses mirror-symmetry ambiguities and other intractable cases where standard geometry constraints fail. Unlike standard pose optimization which updates all poses jointly, this method isolates outlier poses, samples candidate poses (particles) around a coarse scene axis, and selects the best candidate based on a signal-to-noise ratio (SNR) derived from color loss.

### [Rate-Constrained Quantization](18171-rate-constrained-quantization.md)
Rate-Constrained Quantization is a model compression technique for Neural Radiance Fields (NeRF) that reduces memory footprint and transmission bitrate by applying structured quantization to Tensor Train (TT) decomposed weights. It distinguishes itself from standard quantization by using a global codebook for non-uniform clustering of core weights and a sequential fine-tuning strategy to mitigate error accumulation across layers.

### [Model Architecture and Representation](19510-model-architecture-and-representation.md)
This family defines the neural network structures and data representations used to encode 3D scenes for differentiable volume rendering [G]. It solves the problem of mapping continuous 3D coordinates to physical properties (density, color, attenuation) required for ray marching [G]. Unlike standard NeRF which uses a dense MLP for all properties, this family includes methods that condition on input images [PixelNeRF](7471-pixelnerf.md), model physical X-ray absorption [Attenuation Field](9639-attenuation-field.md), or use tensor decompositions for efficiency [TensoRF Training Configuration](18549-tensorf-training-configuration.md) [G].

### [Distributed NeRF Optimization](21751-distributed-nerf-optimization.md)
Distributed NeRF Optimization (Di-NeRF) is a collaborative learning framework that enables multiple robots to jointly reconstruct a global Neural Radiance Field (NeRF) and refine their relative camera poses without sharing raw sensor data. It distinguishes itself from centralized training by using Consensus Alternating Direction Method of Multipliers (C-ADMM) to enforce agreement on global network parameters across a network of agents, while simultaneously optimizing local pose and depth distortion parameters.

### [Domain-Specific and Advanced Configurations](21917-domain-specific-and-advanced-configurations.md)
This family encompasses training configurations tailored to specific domains (e.g., dynamic humans, inverse rendering with PBR) or advanced optimization techniques (e.g., HDR supervision, personalization, and object detection) that deviate from standard NeRF training. It addresses problems such as computational bottlenecks in parametric model warping, the need for physically based material estimation, and the requirement for high-dynamic-range lighting realism. It sets itself apart from standard [Training Configuration](2332-training-configuration.md) by introducing domain-specific constraints, physics-based loss terms, and specialized data handling strategies [G].

### [Camera and Pose Optimization](21918-camera-and-pose-optimization.md)
This family of methods jointly optimizes camera poses (extrinsics and intrinsics) alongside the neural radiance field (NeRF) parameters during training, bypassing the need for Structure-from-Motion (SfM) preprocessing for forward-facing scenes. It distinguishes itself from prior approaches by treating camera parameters as differentiable variables updated via gradient descent alongside the scene representation.

### [Geometric Data Augmentation for NeRF](23991-geometric-data-augmentation-for-nerf.md)
Geometric Data Augmentation (GeoAug) is a training-time data augmentation method for Neural Radiance Fields (NeRF) that enriches the training dataset by synthesizing novel views from perturbed camera poses and supervising them via geometric warping constraints. Unlike methods that rely on explicit depth sensors or sparse depth supervision (e.g., DSNeRF), GeoAug provides implicit, dense depth supervision by enforcing photometric consistency between a rendered novel view and a nearby ground-truth training view. This approach reduces over-fitting in few-shot settings by introducing additional geometric regularizers without requiring external depth data.

### [NeRF-MIR](24440-nerf-mir.md)
NeRF-MIR is the first method designed to reconstruct 3D scenes from masked images, specifically targeting the restoration of scenes corrupted by interferers such as snow, rain, clutter, and pedestrians. It sets itself apart from standard NeRF training by integrating a self-training approach that progressively restores masked regions using a dynamically weighted loss and a ray-emitting strategy based on patch-based image entropy. Unlike standard NeRF which assumes clean input, NeRF-MIR actively mitigates the interference of invalid pixels while leveraging unmasked context to hallucinate plausible geometry and texture for masked areas.

### [Progressively Iterative Restoration (PIRE)](24443-progressively-iterative-restoration-pire.md)
Progressively Iterative Restoration (PIRE) is a self-training-like optimization procedure designed to restore masked or corrupted regions in Neural Radiance Fields (NeRF) by iteratively refining the model using its own predictions. It solves the problem of incomplete scene reconstruction in the presence of missing data by leveraging multi-view consistency to predict unlabeled patches, allowing masked regions to converge to high-quality restoration status. Unlike standard NeRF training which ignores masked areas, PIRE progressively fills these gaps by using rendering results from previous stages as initial values for subsequent stages, distinguishing it from methods that rely solely on static masks or transductive learning with unlabeled data.

### [Patch-Based Entropy for Ray Emitting](24447-patch-based-entropy-for-ray-emitting.md)
Patch-Based Entropy for Ray Emitting (PERE) is a ray emission strategy that assigns more rays to image patches with intricate textures (high entropy) and fewer to smooth backgrounds, to avoid wasting rays on masked regions and improve texture extraction.

### Dynamic Frequency Masking
A technique to mask tensor components (density or appearance feature) based on training iteration to enhance high-frequency details in later training stages and mitigate overfitting [S22, unofficial]. It calculates mask values using integer and fractional parts for smooth transition if $t < T$, and returns ones if $t \ge T$ [S22, unofficial]. Introduced in FreeNeRF [4] and used in Few TensoRF [S22, unofficial].

### Batch Size Configuration for Past Rays
Evaluates performance across different ratios of $m_p$ (past task rays) to $m_c$ (current task rays) [S23]. On Tanks and Temples/Barn with $m_c=4096$, $m_p=m_c/2$ yields PSNR 22.14 / MS-SSIM 0.836, chosen as the optimal trade-off between performance and computational efficiency [S23].

### Particle Removal and Re-sampling
A training procedure that alternately removes and re-samples particles to manage particle count and convergence behavior [S24]. The count of re-sampled particles gradually decreases to zero as the model converges (e.g., after 10K steps on D-NeRF dataset) [S24].

### SDFRaster Training Configuration
Densification occurs every 500 iterations from iteration 2,000 to 16,000; pruning every 500 iterations from 4,000 to 15,000 [S25]. For TnT dataset, mesh loss weight is increased by 5x [S25]. Trained for 18,000 iterations per dataset on single NVIDIA RTX 4090 (DTU) or L40 (TnT/Mip-NeRF 360) [S25]. Average training time is ~98 minutes per DTU scene and ~6 hours per TnT scene [S25]. For complex unbounded scenes like TnT, disable the Eikonal regularizer to improve convergence [S25].

## Operating characteristics
*   **Time Complexity:** Training time varies widely by method. MLP-based NeRFs may take hours to days (e.g., 1.5 hours for 10k steps on A6000 [S17], 1.5 days for 60k-80k iterations on 4x 2080 Ti [S3]). Voxel-based methods like Direct Voxel Grid Optimization can converge in minutes (e.g., 15 minutes [S4]).
*   **Memory Complexity:** Depends on batch size and scene representation [G].
*   **Performance:** Measured in PSNR, SSIM, and LPIPS. Typical training iterations range from 10,000 to 200,000 [S4, S10, S19].
*   **Strengths:** Configurable hyperparameters allow tuning for specific hardware and scene complexity.
*   **Limitations:** Poor configuration can lead to slow convergence, overfitting, or artifacts (e.g., in complex scenes like "Drums" [S22, unofficial]).

## Background
Training configuration is a fundamental aspect of differentiable volume rendering [G]. Subsequent works introduced adaptive learning rates [S4, S9], coarse-to-fine sampling [S4], and specialized regularizers [S3, S9]. The field has moved towards more efficient configurations, such as hash-based grids [S9] and voxel-based optimizations [S4].

## Sources
[S1] Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes, https://doi.org/10.1109/cvpr46437.2021.01120, fetched 2026-10-26
[S2] Multi-View Stereo Network Based on Attention Mechanism and Neural Volume Rendering, https://doi.org/10.3390/electronics12224603, fetched 2026-10-26
[S3] ARAH: Animatable Volume Rendering of Articulated Human SDFs, https://doi.org/10.1007/978-3-031-19824-3_1, fetched 2026-10-26
[S4] Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction, https://doi.org/10.1109/cvpr52688.2022.00538, fetched 2026-10-26
[S5] Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01804, fetched 2026-10-26
[S6] Decomposing NeRF for Editing Via Feature Field Distillation, https://doi.org/10.52202/068431-1694, fetched 2026-10-26
[S7] pixelNeRF: Neural Radiance Fields from One or Few Images, https://doi.org/10.1109/cvpr46437.2021.00455, fetched 2026-10-26
[S8] 3DGUT: Enabling Distorted Cameras and Secondary Rays in Gaussian Splatting, https://doi.org/10.1109/cvpr52734.2025.02425, fetched 2026-10-26
[S9] MERF: Memory-Efficient Radiance Fields for Real-time View Synthesis in Unbounded Scenes, https://doi.org/10.1145/3592426, fetched 2026-10-26
[S10] RS-NeRF: Neural Radiance Fields from Rolling Shutter Images, https://arxiv.org/abs/2407.10267v1, fetched 2026-10-26
[S11] Blended-NeRF: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields, https://arxiv.org/abs/2306.12760v2, fetched 2026-10-26
[S12] Ray-Distance Volume Rendering for Neural Scene Reconstruction, https://doi.org/10.1007/978-3-031-72630-9_22, fetched 2026-10-26
[S13] Deep Volumetric Ambient Occlusion, https://arxiv.org/abs/2008.08345v2, fetched 2026-10-26
[S14] Neural Deformable Voxel Grid for Fast Optimization of Dynamic View Synthesis, https://doi.org/10.1007/978-3-031-26319-4_27, fetched 2026-10-26
[S15] HumanNeRF: Efficiently Generated Human Radiance Field from Sparse Inputs, https://doi.org/10.1109/cvpr52688.2022.00759, fetched 2026-10-26
[S16] VMesh: Hybrid Volume-Mesh Representation for Efficient View Synthesis, https://core.ac.uk/download/560406650.pdf, fetched 2026-10-27
[S17] NeuralLift-360: Lifting an in-the-Wild 2D Photo to A 3D Object with 360° Views, https://doi.org/10.1109/cvpr52729.2023.00435, fetched 2026-10-26
[S18] ECNR: Efficient Compressive Neural Representation of Time-Varying Volumetric Datasets, https://doi.org/10.1109/pacificvis60374.2024.00017, fetched 2026-10-26
[S19] ExBluRF: Efficient Radiance Fields for Extreme Motion Blurred Images, https://arxiv.org/abs/2309.08957v3, fetched 2026-10-27
[S20] NeRF-Factory/IDDR-NGP, https://github.com/NeRF-Factory/IDDR-NGP, fetched 2026-10-27 (unofficial)
[S21] GGRt: Towards Pose-Free Generalizable 3D Gaussian Splatting in Real-Time, https://doi.org/10.1007/978-3-031-73209-6_19, fetched 2026-10-29
[S22] Few TensoRF: Enhance the Few-shot on Tensorial Radiance Fields, https://doi.org/10.48550/arxiv.2603.25008, fetched 2026-10-26 (unofficial)
[S23] MEIL-NeRF: Memory-Efficient Incremental Learning of Neural Radiance Fields, https://arxiv.org/abs/2212.08328v3, fetched 2026-10-26
[S24] Dynamic Appearance Particle Neural Radiance Field, https://doi.org/10.1109/tcsvt.2025.3540792, fetched 2026-11-05
[S25] Distance Field Rasterization for End-to-End Mesh Reconstruction, https://doi.org/10.1145/3799902.3811155, fetched 2026-10-26
