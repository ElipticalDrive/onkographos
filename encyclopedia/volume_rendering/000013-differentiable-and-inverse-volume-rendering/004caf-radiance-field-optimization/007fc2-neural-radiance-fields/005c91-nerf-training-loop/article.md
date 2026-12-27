# NeRF Training Loop

Also called: NeRF Optimization Loop, NeRF Training Procedure, Neural Radiance Field (NeRF) Training, Ray Sampling Strategy for Correspondence Disparity, Training Ray Sampling Strategy for Correspondence Disparity

## Overview
The NeRF Training Loop is the iterative optimization procedure that minimizes the photometric discrepancy between rendered images and ground-truth observations by updating the parameters of an implicit neural radiance field [S6, S16, unofficial]. It solves the inverse problem of reconstructing a continuous 3D scene representation from a discrete set of 2D images by differentiating the volume rendering integral with respect to the network weights [S6, S16, unofficial]. It sets itself apart from [Neural Volume Rendering Training (MSE)](3429-neural-volume-rendering-training-mse.md) by explicitly managing the stochastic sampling of rays and the batching of ray bundles to handle memory constraints, whereas the sibling method focuses on the loss function definition itself [S6, S16, unofficial]. It differs from [Optimization Configuration (Adam + Exponential Decay + Selective L2)](2133-optimization-configuration-adam-exponential-decay-selective-.md) by encompassing the full data pipeline (ray generation, forward pass, loss computation) rather than just the optimizer hyperparameters [S6, S16, unofficial].

## How it works
The training loop optimizes a coordinate MLP $\mathcal{M}_\theta$ that maps 3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$ to volume density $\sigma$ and color $\mathbf{c}$ [G]. The core mechanism involves sampling rays from training images, rendering them via differentiable volume integration, computing a loss against ground-truth pixels, and updating weights via gradient descent [S6, S16, unofficial].

### Inputs and Outputs
*   **Inputs:** A dataset of $N$ training images $\{I_k\}$ with known camera poses $P_k$ and intrinsics $K_k$ [S6, S16, unofficial].
*   **Outputs:** Optimized network weights $\theta$ and optionally a saved checkpoint state [S11, S12, unofficial].

### Data Structures
*   **Rays Bundle:** A tensor of shape $[B, 3, 3]$ or $[B, 6]$ (depending on implementation) containing $B$ rays [S6, S16, unofficial]. Each ray consists of origin $\mathbf{o} \in \mathbb{R}^3$, direction $\mathbf{d} \in \mathbb{R}^3$, and target color $\mathbf{c}_{gt} \in \mathbb{R}^3$.
*   **Pre-computed Rays Array:** In batching implementations, a numpy array `rays_rgb` of shape $[(N-1) \times H \times W, 3, 3]$ stores all possible rays from training images, where axis 1 is `[origin, direction, target_rgb]` and axis 2 is the component [S6, S16, unofficial].
*   **Checkpoint:** A dictionary containing `'model'` (state dict), `'optimizer'` (state dict), and `'epoch'` or `'step'` [S11, S12, unofficial].

### Numbered Steps
1.  **Initialization:** Initialize the neural network weights $\theta$ [G]. For coarse-to-fine variants, initialize both coarse and fine networks [S12, unofficial]. Initialize the optimizer (typically Adam) and learning rate scheduler [S6, S12, unofficial]. Load training and validation datasets [S12, unofficial].
2.  **Ray Sampling:** For each iteration, sample a batch of $N_{rand}$ rays [S3, unofficial]. This is done by randomly selecting pixel coordinates from training images, converting them to ray bundles using camera intrinsics, and gathering the corresponding ground-truth RGB values [S6, S16, unofficial]. If pre-computed rays are used, slice the `rays_rgb` array and shuffle when exhausted [S6, S16, unofficial].
3.  **Forward Pass (Rendering):** Pass the ray origins, directions, and sampled 3D points (determined by near/far bounds and sampling strategy) through the network to get $\sigma$ and $\mathbf{c}$ [S6, S16, unofficial]. Compute the rendered color $\hat{\mathbf{c}}(r)$ using volume rendering integration:
    $$ \hat{c}(r) = \sum_{i=1}^{\Gamma} s(i) (1 - e^{-\hat{\sigma}(r)_i \delta_i}) \hat{c}(r)_i $$
    where $s(i) = e^{-\sum_{j=1}^{i-1} \hat{\sigma}(r)_j \delta_j}$ is the accumulated transmittance, $\delta_i$ is the distance between samples, and $\Gamma$ is the number of samples [S2][S6, unofficial].
4.  **Loss Computation:** Compute the Mean Squared Error (MSE) between the rendered color $\hat{\mathbf{c}}(r)$ and the ground-truth color $\mathbf{c}_{gt}(r)$:
    $$ \mathcal{L} = \frac{1}{N} \sum_{r} \|\hat{\mathbf{c}}(r) - \mathbf{c}_{gt}(r)\|^2 $$
    [S16, S19, unofficial]. For coarse-to-fine training, sum the MSE losses from both coarse and fine networks [S12, unofficial].
5.  **Backpropagation and Update:** Compute gradients $\nabla_\theta \mathcal{L}$ and update the network weights using the optimizer [S6, S16, unofficial].
6.  **Logging and Checkpointing:** Log loss metrics (e.g., PSNR) and render validation images at specified intervals [S5, unofficial]. Save model checkpoints periodically [S12, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_nerf_loop(model, optimizer, dataloader, num_epochs, render_interval, checkpoint_interval):
    """
    Standard NeRF training loop.
    
    Args:
        model: Neural Radiance Field MLP.
        optimizer: Optimizer instance with zero_grad(), step() methods.
        dataloader: Iterator yielding batches of (rays_o, rays_d, target_rgb).
        num_epochs: Total number of training epochs.
        render_interval: Epochs between validation renders.
        checkpoint_interval: Epochs between checkpoint saves.
    """
    def mse_loss(pred, target):
        return sum((p - t) ** 2 for p, t in zip(pred, target)) / len(pred)

    for epoch in range(num_epochs):
        model.set_training_mode()
        for rays_o, rays_d, target_rgb in dataloader:
            # 1. Zero gradients
            optimizer.zero_grad()
            
            # 2. Forward pass: Render rays
            # model.render_rays returns predicted RGB, depth, etc.
            # rays_o: [B, 3], rays_d: [B, 3]
            rendered_rgb, extras = model.render_rays(rays_o, rays_d)
            
            # 3. Compute Loss
            # Standard MSE loss
            loss = mse_loss(rendered_rgb, target_rgb)
            
            # Optional: Add coarse loss if using coarse-to-fine rendering
            if 'rgb_coarse' in extras:
                loss += mse_loss(extras['rgb_coarse'], target_rgb)
                
            # 4. Backpropagation
            loss.backward()
            
            # 5. Update weights
            optimizer.step()
            
        # End of epoch
        # Update epoch-based schedulers if applicable
        # Scheduler implementation varies by framework; standard step() call is used here
        if optimizer.scheduler is not None:
            optimizer.scheduler.step()
            
        # Logging
        current_loss = loss.item()
        print(f"Epoch {epoch}: Loss = {current_loss}")
        
        # Validation and Checkpointing
        if epoch % render_interval == 0:
            # Validation rendering logic not given in the sources.
            pass
        if epoch % checkpoint_interval == 0:
            # Checkpoint saving logic not given in the sources.
            pass
```

### Parameters
*   **Learning Rate (`lr`):** Typically $5 \times 10^{-4}$ for Adam [S12, unofficial].
*   **Batch Size (`N_rand`):** Number of rays sampled per iteration, typically 1024 or 2048 [S6, S12, unofficial].
*   **Number of Iterations (`n_iters`):** Often 100,000 to 1,000,000 steps [S12, S16, unofficial].
*   **Decay:** Exponential decay with `decay_rate` = 0.1 and `decay_steps` = `lrate_decay` * 1000 [S6, S20, unofficial].
*   **Near/Far Bounds:** Scene-dependent. For Blender synthetic data, near=2.0, far=6.0 [S15, S16, unofficial]. For LLFF, computed from bounding depths [S3, unofficial].

### Edge Cases and Pitfalls
*   **VRAM Overflow:** Rendering large batches can exceed GPU memory. Mitigated by chunking rays during the forward pass (`chunk=args.chunk`) [S6, unofficial].
*   **Gradient Computation Order:** Higher-order derivatives (for logging gradients/laplacians) must be computed *before* `loss.backward()` to avoid freeing the autograd graph [S4, unofficial].
*   **Resuming Training:** When loading a checkpoint, the scheduler's last epoch must be set to `start_epoch - 1` to ensure correct scheduling [S10, unofficial].
*   **Empty Checkpoints:** If a checkpoint is loaded but the step counter is 0, it is treated as an error [S17, unofficial].

## Subtopics

### [Training Ray Marching and Integration](2199-training-ray-marching-and-integration.md)
Training Ray Marching and Integration is the differentiable forward pass that synthesizes a 2D image pixel color from a 3D implicit scene representation by integrating radiance along camera rays [G]. It solves the problem of mapping a continuous 5D implicit function to a 2D image by discretizing the ray integral [G]. It sets itself apart from [NeRF Evaluation and Metric Calculation](3079-nerf-evaluation-and-metric-calculation.md) by using stochastic sampling, adaptive step sizing, and occupancy grid pruning to optimize training efficiency, whereas evaluation uses deterministic rendering.

### [Training Configuration](2332-training-configuration.md)
Training Configuration defines the precise hyperparameters, architectural choices, and optimization strategies required to train a Neural Radiance Field $\mathcal{M}_\theta$ from multi-view images [G]. It addresses the sensitivity of differentiable volume rendering to initialization, sampling density, and memory constraints, which can lead to artifacts such as floaters, view-dependent flickering, or slow convergence if not properly tuned. It sets apart from generic optimization procedures by providing specific configurations tailored to different datasets and architectural variants to stabilize gradient-based minimization [G].

### [Neural Volume Scene Setup](4168-neural-volume-scene-setup.md)
Constructs a Mitsuba scene containing a volumetric cube and a custom neural radiance field integrator, initializing the density grid and spherical harmonics coefficients. It differs from generic training setups by directly binding the neural network parameters to the scene graph's heterogeneous volume and integrator components.

### [Regularization and Loss Functions](8586-regularization-and-loss-functions.md)
Regularization and Loss Functions define the objective functions used to optimize the parameters of neural radiance fields and related 3D representations [G]. They solve the problem of guiding the network to learn accurate geometry and appearance by minimizing discrepancies between rendered outputs and target signals, such as photometric errors. This family is distinguished from sibling methods like [Diffusion-regularized NeRF](7381-diffusion-regularized-nerf.md) or [Multi-view SDS](8941-multi-view-sds.md) by operating directly on the differentiable volume rendering outputs (color, depth, density) rather than relying on external generative priors or latent space distances [G]. It builds on [NeRF Training Loop](970-nerf-training-loop.md) by providing the concrete mathematical definitions and computational graphs for these objectives [G].

### [KNN-NeRF](8672-knn-nerf.md)
KNN-NeRF is a baseline method for training Neural Radiance Fields (NeRFs) using sparse 3D point clouds as supervision instead of multi-view images. It solves the problem of generating ground-truth color labels for rays that do not pass through existing points by assigning the color of the nearest point in the cloud to the ray. Unlike standard NeRF which relies on pixel colors from images, KNN-NeRF constructs a dense training signal from sparse geometry, though it struggles with sharp object borders due to the low-frequency bias of neural networks and the sparsity of the input.

### [Progressive and Dynamic Scene Growth](8869-progressive-and-dynamic-scene-growth.md)
Progressive and Dynamic Scene Growth refers to training procedures that adaptively increase model capacity or expand the training dataset during optimization, rather than using a fixed architecture and static data subset. It sets itself apart from static NeRF training by dynamically allocating representational power (via network branches, octree leaves, or block attachments) to regions of high uncertainty or novelty, and by incrementally incorporating new observations to prevent catastrophic forgetting or to handle unbounded data streams.

### [Sparse View and Initialization Methods](9394-sparse-view-and-initialization-methods.md)
This family of methods addresses training Neural Radiance Fields (NeRF) with a limited number of input views by incorporating external priors or frame selection strategies. It differs from [Training Ray Marching and Integration](2199-training-ray-marching-and-integration.md) by focusing on *what* to supervise (geometry/visibility) rather than *how* to sample, and from [Progressive and Dynamic Scene Growth](8869-progressive-and-dynamic-scene-growth.md) by initializing or constraining the field from the start rather than growing it over time [G].

### [Scene Representation and Architecture](11368-scene-representation-and-architecture.md)
Scene Representation and Architecture defines the foundational mechanism for Neural Radiance Fields (NeRF), mapping 6D input coordinates (3D position $\mathbf{x}$ and viewing direction $\mathbf{d}$) to 4D output values (volume density $\sigma$ and color $\mathbf{c}$) using a differentiable neural network [G]. This mapping enables the radiance field to be optimized through the volumetric rendering integral, allowing for photorealistic novel view synthesis [G]. It sets itself apart from its siblings by establishing the global, implicit representation where geometry emerges solely from high-density regions in the learned field, whereas siblings like [Specific Model Architectures](8585-specific-model-architectures.md) address specific limitations such as semantic editing or computational efficiency, and [Scene Representation and Partitioning](9444-scene-representation-and-partitioning.md) decomposes the scene into multiple smaller representations [G].

### [Acceleration and Sparse Structures](11405-acceleration-and-sparse-structures.md)
[G] This family of methods accelerates NeRF training and rendering by reducing the volume of space queried by the neural network, thereby lowering memory usage and computational cost. [G] It addresses the bottleneck where standard NeRFs sample uniformly across a large bounding box, evaluating the MLP in empty space or on transient objects. [G] It sets itself apart from [Training Ray Marching and Integration](2199-training-ray-marching-and-integration.md) by modifying *where* samples are taken (spatial constraints) rather than *how* they are integrated, and from Adaptive Ray Sampling by using static or pre-computed geometric priors (hulls, blocks) rather than dynamic error metrics during training.

### [Camera Pose and Extrinsic/Intrinsic Optimization](12051-camera-pose-and-extrinsic-intrinsic-optimization.md)
This family of methods addresses the problem of reconstructing a 3D scene from images when the camera parameters (extrinsic poses and/or intrinsic properties like focal length) are unknown, noisy, or require refinement [G]. Unlike standard NeRF training which assumes ground-truth camera poses are provided, these methods treat camera parameters as learnable variables, jointly optimizing them with the radiance field weights to minimize photometric and geometric consistency errors [G]. What sets this family apart is the formulation of camera pose as a differentiable optimization target, allowing gradients from the rendering loss to flow back to the pose parameters, thereby correcting misalignments and recovering geometry simultaneously [G].

### [Monocular Depth Estimation Adaptation and Supervision](12353-monocular-depth-estimation-adaptation-and-supervision.md)
This family of methods integrates pre-trained monocular depth estimation (MDE) networks into neural rendering optimization loops to resolve geometric ambiguities in sparse-view or few-shot settings. Unlike standard photometric supervision, these methods use MDE outputs as supervisory signals or sampling guides to enforce metric depth consistency and mitigate the ill-posed nature of single-image depth prediction.

### [NeRF Editing and Inpainting Procedures](12494-nerf-editing-and-inpainting-procedures.md)
NeRF Editing and Inpainting Procedures modify a pre-trained Neural Radiance Field (NeRF) to achieve visual changes such as object removal, colorization, geometric transformation, or stylization by optimizing its parameters to align with external 2D priors or geometric constraints [G]. Unlike standard NeRF training which reconstructs the entire scene from scratch, these methods focus on modifying specific regions defined by user masks or prompts while preserving the integrity of the unmasked background [G]. They distinguish themselves from siblings like [Progressive Inpainting-and-Erasing](8658-progressive-inpainting-and-erasing.md) and [Deceptive-NeRF/3DGS Pipeline](11860-deceptive-nerf-3dgs-pipeline.md) by their reliance on joint optimization of the NeRF parameters against multi-view consistency constraints, rather than iterative erasing or explicit geometry reconstruction pipelines [G].

### [FlipNeRF Training Pipeline](12501-flipnerf-training-pipeline.md)
FlipNeRF is a training procedure for few-shot novel view synthesis that enhances the standard mip-NeRF representation by introducing flipped reflection rays and consistency-based regularization. It solves the problem of overfitting and unreliable depth estimation in sparse-view settings by enforcing geometric and feature consistency between original viewing rays and their hypothetical flipped counterparts. Unlike standard NeRF training which relies solely on photometric loss from observed views, FlipNeRF distinguishes itself by leveraging reflection symmetry priors and bottleneck feature consistency to regularize the radiance field, achieving higher reliability and lower negative log-likelihood (NLL) than mixture-model baselines like MixNeRF.

### [MLI-NeRF](12709-mli-nerf.md)
MLI-NeRF is a two-stage optimization procedure that learns an intrinsic-aware Neural Radiance Field (NeRF) capable of novel view synthesis, relighting, and intrinsic decomposition (separating reflectance and shading) without relying on statistical priors or ground-truth intrinsic labels. It differs from standard NeRF variants by explicitly modeling multiple light sources to generate physics-based pseudo-labels, and it differs from prior intrinsic NeRF methods by leveraging 3D geometric constraints and multi-light visibility rather than chromaticity or semantic statistical constraints. The method solves the ill-posed nature of inverse rendering by decoupling the geometry learning (Stage 1) from the intrinsic component separation (Stage 2), using pseudo-labels derived from the Stage 1 model to guide the decomposition.

### [Diffusion-guided Optimization](13230-diffusion-guided-optimization.md)
Diffusion-guided optimization methods train Neural Radiance Fields (NeRFs) by leveraging pretrained 2D or 3D diffusion models as priors to guide the optimization of 3D geometry and texture [G]. These methods solve the problem of 3D data scarcity and underconstrained reconstruction by distilling generative knowledge from 2D image distributions into 3D scene representations [G]. They set themselves apart from standard NeRF training by backpropagating gradients from a frozen or jointly trained diffusion model through a differentiable renderer, rather than relying solely on photometric reconstruction losses from input images [G]. Builds on [NeRF Training Loop](970-nerf-training-loop.md).

### [Application-Specific Methods](13294-application-specific-methods.md)
Application-Specific Methods adapt the general NeRF training loop to solve domain-specific inverse problems by modifying the neural field architecture, loss functions, and optimization strategy [Application-Specific Pipelines](11200-application-specific-pipelines.md). Unlike standard NeRF, which optimizes a single MLP for photometric reconstruction, these pipelines decompose fields to isolate physical properties, enforce domain priors (geometric, semantic, or physical), and employ iterative multi-stage optimization to handle complex constraints [Application-Specific Pipelines](11200-application-specific-pipelines.md).

### [PlanarNeRF](13791-planarnerf.md)
PlanarNeRF is an online learning framework for detecting dense 3D planar primitives from monocular RGB and depth sequences. It combines plane segmentation rendering, an efficient plane fitting module, and a global memory bank to learn plane primitives in an online fashion using neural field representation, appearance, and geometry knowledge. It distinguishes itself from standard NeRF training loops by explicitly modeling planar instances via a dedicated rendering branch and maintaining a global memory bank for consistent plane tracking across views.

### [Progressive Camera Placement for NeRF](13844-progressive-camera-placement-for-nerf.md)
This method is a greedy optimization algorithm that selects camera positions to maximize a reconstruction quality metric $E(C, B_{32})$, which combines observation frequency and angular uniformity, to improve NeRF reconstruction quality with fewer images. Unlike uncertainty-based methods (e.g., ActiveNeRF), this method does not require additional image acquisition to estimate reconstruction quality, making it cheaper to compute. It builds on [NeRF Training Loop](970-nerf-training-loop.md) by dynamically selecting the next best view based on the current state of the occupancy grid and camera set.

### [Neural Refractive Radiance Field (NeRRF)](13882-neural-refractive-radiance-field-nerrf.md)
Neural Refractive Radiance Field (NeRRF) is an inverse rendering method for transparent scenes that reconstructs surface geometry and a radiance field from multi-view images without prior knowledge of the object's Index of Refraction (IOR). It solves the problem of incorrect radiance field learning and visual artifacts that occur when standard NeRF or SDF-based methods attempt to model refraction with a fixed or unknown IOR. NeRRF distinguishes itself by automatically searching for the optimal IOR during training and correcting the calculation of refractive effects, specifically enabling accurate rendering of foreground darkening caused by refraction at object edges.

### [NeRF-Neural ODE](13904-nerf-neural-ode.md)
NeRF-Neural ODE replaces the discrete quadrature summation of standard NeRF with a continuous Neural Ordinary Differential Equation (Neural ODE) solver to integrate radiance and transmittance along rays. It treats ray integration as a continuous dynamical system solved via adaptive ODE solvers rather than fixed-step numerical integration.

### [LOLNeRF](14071-lolnerf.md)
LOLNeRF is a method for single-shot view synthesis of human faces that learns a generative 3D model from single-view images without relying on explicit geometric information like depth or point clouds. It differs from adversarial approaches like $\pi$-GAN by using Generative Latent Optimization (GLO) to learn a per-image table of latent codes, allowing it to reconstruct specific training images with high fidelity while avoiding the resolution limits imposed by GAN discriminators.

### [Robustness and Generalization](14094-robustness-and-generalization.md)
This family encompasses methods that improve NeRF training stability against adversarial perturbations [Aug-NeRF](10294-aug-nerf.md), novel view synthesis quality through ensemble compression [NeRF Ensemble with Conjoint Pruning](12608-nerf-ensemble-with-conjoint-pruning.md), and handling of unconstrained "in-the-wild" data with transient occluders or synthetic-to-real domain gaps [NeRF in the Wild](13541-nerf-in-the-wild.md), [ContraNeRF](13659-contranerf.md). Unlike standard NeRF training which assumes a static, consistently lit scene, these methods introduce mechanisms for implicit regularization, multi-model aggregation, or explicit disentanglement of static and transient scene components [G].

### [FusedRF](14268-fusedrf.md)
FusedRF is a method to fuse multiple teacher Radiance Fields (RFs) into a single, compact student RF representation using distillation, allowing for composited scene rendering with the memory and time complexity of a single RF. Unlike naive composition which requires parallel tracing into multiple RFs (increasing memory and render time linearly with scene count), FusedRF fuses them into one RF, maintaining constant memory and render time. Unlike retraining from scratch using rendered RGB views, FusedRF uses 3D distillation from existing RFs, reducing training time by 3x.

### [MEIL-NeRF](14629-meil-nerf.md)
MEIL-NeRF is a memory-efficient incremental learning algorithm for Neural Radiance Fields that prevents catastrophic forgetting without increasing memory usage by treating the NeRF network itself as a memory storage for pixel RGB values. Unlike replay-based methods that suffer from monotonically increasing memory due to storing past data, MEIL-NeRF maintains constant memory consumption by using a Ray Generator Network (RGN) to retrieve past task information from the NeRF network itself, rather than storing raw data or exemplars. It builds on [NeRF Training Loop](970-nerf-training-loop.md) by introducing a self-distillation mechanism guided by generated rays.

### [NeRF-HuGS](14802-nerf-hugs.md)
NeRF-HuGS is a training procedure for Neural Radiance Fields (NeRF) that mitigates artifacts caused by transient distractors (e.g., moving objects, shadows) in non-static scenes. It solves the problem of distinguishing static geometry from transient elements by combining hand-crafted heuristics with the Segment Anything Model (SAM). Unlike prior segmentation-based methods that require semantic class priors or heuristic-only methods that miss low-frequency static details, HuGS fuses Structure-from-Motion (SfM) features (high-frequency textures) and color residuals from a partially trained NeRF (low-frequency textures) to guide SAM in generating precise static masks.

### [DFF](14876-dff.md)
DFF (Direct Feature Field) is a 2D-teacher-3D-student framework that distills knowledge from pre-trained 2D feature extractors into a NeRF student network to create a scene-specific 3D feature field. It enables self-supervised 3D segmentation, allowing for the extraction and deletion of target objects based on image patches or text prompts. Unlike methods requiring extensive manual annotation, DFF leverages the semantic richness of 2D foundation models to guide 3D representation learning.

### [SGCNeRF](14984-sgcnerf.md)
SGCNeRF is a few-shot neural rendering architecture for novel view synthesis that addresses the performance decline of standard frequency regularization in high-frequency regions (rich textures or geometry variations) where methods like FreeNeRF suffer from excessive smoothing. It distinguishes itself by integrating a feature-matching-based sparse geometry regularization module with spatially consistent geometry filtering and frequency-guided geometric regularization, thereby preserving high-frequency details while preventing overfitting.

### [NeRF Volumetric Rendering](15005-nerf-volumetric-rendering.md)
NeRF Volumetric Rendering synthesizes final pixel color and expected depth from sampled radiance field properties along camera rays. It models scene geometry using an opacity field that reflects the probability of an object’s presence, accumulating color and transmittance via alpha compositing. It differs from sibling methods by explicitly computing the volume rendering equation to produce differentiable color and depth outputs for training supervision.

### [Semantic and Open-Vocabulary Understanding](17023-semantic-and-open-vocabulary-understanding.md)
This family extends NeRF training to predict semantic features or segmentation logits alongside color and density, enabling object-level understanding and editing [G]. It differs from standard NeRF training by incorporating external vision-language models (e.g., CLIP) or foundation models (e.g., SAM) to provide semantic supervision, addressing the challenge of view-inconsistent 2D labels through 3D-consistent refinement strategies like Cross-view Self-enhancement (CSE) and Region Semantic Ranking (RSR) [G].

## Operating characteristics
*   **Time Complexity:** $O(N_{iters} \cdot N_{rand} \cdot N_{samples})$, where $N_{iters}$ is the number of iterations, $N_{rand}$ is the batch size (rays per step), and $N_{samples}$ is the number of points sampled per ray [S6, S16, unofficial].
*   **Memory Complexity:** VRAM usage is a primary constraint, often requiring chunking of ray batches [S6, S16, unofficial].
*   **Measured Performance:** Standard NeRF training on synthetic Blender scenes (800x800) takes several hours to 100,000 iterations on a single GPU [S6, S12, unofficial].
*   **Strengths:** End-to-end differentiable, handles complex geometry and appearance [S6, unofficial][S2].

## Background
The NeRF Training Loop was introduced by Mildenhall et al. in "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis" (2020) [S6, unofficial]. It established the paradigm of optimizing a continuous 6D function (3D position and 3D viewing direction) to a 4D output (volume density and color) via differentiable volume rendering [S6, unofficial][S2]. The method has since been adapted for various datasets (LLFF, DeepVoxels) and accelerated with hash grids (Instant NGP) [S8, S17, unofficial].

## Sources
[S1] Recursive-NeRF: An Efficient and Dynamically Growing NeRF, https://doi.org/10.1109/tvcg.2022.3204608, fetched 2026-10-26
[S2] VM-NeRF: Tackling Sparsity in NeRF with View Morphing, https://doi.org/10.1007/978-3-031-43153-1_6, fetched 2026-10-26
[S3] GreatDrake/reparameterized-volume-sampling, https://github.com/GreatDrake/reparameterized-volume-sampling, fetched 2026-10-26 (unofficial)
[S4] Yonghao-Lee/differentiable-rendering, https://github.com/Yonghao-Lee/differentiable-rendering, fetched 2026-10-26 (unofficial)
[S5] omkarchittar/Neural_Radiance_Fields, https://github.com/omkarchittar/Neural_Radiance_Fields, fetched 2026-10-26 (unofficial)
[S6] bmild/nerf, https://github.com/bmild/nerf, fetched 2026-10-26 (unofficial)
[S7] yenchenlin/nerf-pytorch, https://github.com/yenchenlin/nerf-pytorch, fetched 2026-10-26 (unofficial)
[S8] yashbhalgat/HashNeRF-pytorch, https://github.com/yashbhalgat/HashNeRF-pytorch, fetched 2026-10-26 (unofficial)
[S9] learning3d/assignment3, https://github.com/learning3d/assignment3, fetched 2026-10-26
[S10] samirangode/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/samirangode/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S11] Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, https://github.com/Shyam-pi/Volume-Rendering-and-Neural-Radiance-Fields, fetched 2026-10-26 (unofficial)
[S12] yashtmy/nerf-3d-vision, https://github.com/yashtmy/nerf-3d-vision, fetched 2026-10-26 (unofficial)
[S13] 3D volumetric rendering with NeRF - Keras, https://keras.io/examples/vision/nerf/, fetched 2026-10-26
[S14] mdmubarak/OctaNeRF, https://github.com/mdmubarak/OctaNeRF, fetched 2026-10-27 (unofficial)
[S15] suvadityamuk/NeRF-Experiments, https://github.com/suvadityamuk/NeRF-Experiments, fetched 2026-10-27 (unofficial)
[S16] dgsmith7/nerf-mlp, https://github.com/dgsmith7/nerf-mlp, fetched 2026-10-27 (unofficial)
[S17] blurgyy/jaxngp, https://github.com/blurgyy/jaxngp, fetched 2026-10-27 (unofficial)
[S18] DESY-FS-PETRA/HoloINR, https://github.com/DESY-FS-PETRA/HoloINR, fetched 2026-10-27 (unofficial)
[S19] 7.6. Neural Radiance Fields for Drones, https://www.roboticsbook.org/S76_drone_learning.html, fetched 2026-10-29 (unofficial)
[S20] NeRF: A Volume Rendering Perspective | Yue Yu - GitHub Pages, https://yconquesty.github.io/blog/ml/nerf/nerf_rendering.html, fetched 2026-10-29 (unofficial)
[S21] TöRF: Time-of-Flight Radiance Fields for Dynamic Scene View Synthesis, https://doi.org/10.48550/arxiv.2109.15271, fetched 2026-10-29 (unofficial)
[S22] SGCNeRF: Few-Shot Neural Rendering via Sparse Geometric Consistency Guidance, https://doi.org/10.1109/tcsvt.2025.3610950, fetched 2026-10-30
[S23] Overview of NeRF technology and applications, https://www.jcad.cn/en/article/doi/10.3724/SP.J.1089.2023-00759, fetched 2026-10-31
[S24] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00580, fetched 2026-10-26
[S25] NeRF in detail: Learning to sample for view synthesis, https://doi.org/10.48550/arxiv.2106.05264, fetched 2026-10-27 (unofficial)
[S26] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S27] DM-NeRF: 3D Scene Geometry Decomposition and Manipulation from 2D Images, https://arxiv.org/abs/2208.07227v2, fetched 2026-10-26 (unofficial)
[S28] MEIL-NeRF: Memory-Efficient Incremental Learning of Neural Radiance Fields, https://arxiv.org/abs/2212.08328v3, fetched 2026-10-26
