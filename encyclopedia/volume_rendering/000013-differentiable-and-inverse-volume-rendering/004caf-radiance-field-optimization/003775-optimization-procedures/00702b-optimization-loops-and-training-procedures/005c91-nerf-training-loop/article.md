# NeRF Training Loop

Also called: NeRF Optimization Loop, NeRF Training Procedure, Neural Radiance Field (NeRF) Training, Ray Sampling Strategy for Correspondence Disparity, Training Ray Sampling Strategy for Correspondence Disparity

## Overview
The NeRF Training Loop is the iterative optimization procedure that minimizes the photometric discrepancy between rendered images and ground-truth training views by updating the parameters of an implicit neural radiance field [S6, S16, unofficial]. It solves the inverse problem of reconstructing a continuous 3D scene representation from discrete 2D observations by differentiating the volume rendering integral with respect to the network weights [S6, S7, unofficial]. It sets itself apart from sibling methods like [Neural Volume Rendering Training (MSE)](3429-neural-volume-rendering-training-mse.md) by explicitly managing the stochastic ray sampling, coarse-to-fine multi-stage rendering, and specific learning rate schedules (e.g., exponential decay or cosine annealing) required to stabilize the optimization of high-frequency details in coordinate-based MLPs [S6, S12, unofficial].

## How it works
The training loop optimizes a coordinate MLP (or hash-based variant) that maps 3D positions and viewing directions to volume density $\sigma$ and color $\mathbf{c}$ [G]. The core mechanism involves sampling rays, rendering them via differentiable volume integration, computing a loss against ground truth, and updating weights via gradient descent [S6, S7, unofficial].

### Inputs and Outputs
*   **Inputs:** A set of $N$ training images with known camera poses (extrinsics) and intrinsics. Ground truth RGB values for each pixel [S6, S16, unofficial].
*   **Outputs:** Optimized network weights that minimize the reconstruction error [S6, S16, unofficial].

### Data Structures
*   **Rays:** A batch of rays is typically pre-computed or generated on-the-fly. A common layout for pre-computed rays is a numpy array `rays_rgb` of shape `[(N-1)*H*W, 3, 3]` where axis 0 is the flattened pixel index, axis 1 represents `[origin, direction, target_rgb]`, and axis 2 contains the XYZ/RGB components [S6, S16, unofficial].
*   **Checkpoint:** A dictionary containing the model state (`state_dict`), optimizer state (`state_dict`), and current step/epoch [S11, S12, unofficial]. For coarse-to-fine models, it includes separate states for coarse and fine networks [S12, unofficial].

### Numbered Steps
1.  **Initialization:** Initialize the neural network weights. Common practices include initializing density weights to zero or using specific schemes like SIREN initialization [S17, S4, unofficial]. Initialize the optimizer (typically Adam) and learning rate scheduler [S6, S12, unofficial]. If resuming, load checkpoint and set scheduler last epoch to `start_epoch - 1` [S10, unofficial].
2.  **Ray Sampling:** For each iteration, sample a batch of $N_{rand}$ rays [S3, unofficial]. This can be done by randomly selecting pixel coordinates from training images and constructing ray bundles using camera intrinsics [S5, S16, unofficial]. If using batching, slice from a pre-computed shuffled array of all possible rays [S6, S16, unofficial].
3.  **Forward Pass (Rendering):** Pass the ray origins, directions, and potentially view directions through the neural network to predict density and color at sampled points along the ray [S7, unofficial]. Integrate these predictions using the volume rendering equation to produce predicted RGB color $\hat{c}(r)$ and optionally depth [S2][S6, unofficial].
    *   *Coarse-to-Fine:* If using a coarse-to-fine strategy, first render with a coarse network, then sample additional points based on coarse weights (importance sampling) and render with a fine network [S6, S12, unofficial].
4.  **Loss Calculation:** Compute the loss between the predicted RGB $\hat{c}(r)$ and the ground truth color $c(r)$ [S7, unofficial]. The standard loss is Mean Squared Error (MSE) [S6, S16, unofficial]:
    $$ \mathcal{L}_{MSE} = \frac{1}{N} \sum_{i=1}^{N} (\hat{c}_i - c_i)^2 $$
    If a coarse network is used, the total loss often includes the coarse prediction loss as well [S12, S20, unofficial]. Other losses may include Total Variation (TV) for regularization [S8, unofficial] or Eikonal loss for SDF-based variants [S9].
5.  **Backpropagation and Update:** Compute gradients of the loss with respect to the network parameters. Zero the gradients, perform the backward pass, and step the optimizer [S5, S6, S19, unofficial].
6.  **Logging and Checkpointing:** Log metrics (PSNR, loss) at specified intervals. Render validation images and save model checkpoints at specified intervals [S8, S12, unofficial].

### Formulas
*   **Volume Rendering (Color):**
    $$ \hat{c}(r) = \sum_{i=1}^{\Gamma} s(i) (1 - e^{-\hat{\sigma}(r)_i \delta_i}) \hat{c}(r)_i $$
    where $\hat{c}(r)_i$ is predicted color, $\hat{\sigma}(r)_i$ is predicted density, $\delta_i = t_{i+1} - t_i$ is the distance between samples, and $s(i) = e^{-\sum_{j=1}^{i-1} \hat{\sigma}(r)_j \delta_j}$ is the accumulated transmittance [S2].
*   **MSE Loss:**
    $$ \text{img2mse}(x, y) = \text{mean}((x - y)^2) $$
    [S16, unofficial]
*   **PSNR:**
    $$ \text{mse2psnr}(x) = -10 \cdot \log_{10}(x) $$
    [S16, unofficial]
*   **Learning Rate Decay (Exponential):**
    $$ \text{new\_lrate} = \text{initial\_lrate} \cdot (\text{decay\_rate})^{\lfloor \text{global\_step} / \text{decay\_steps} \rfloor} $$
    where `decay_steps` is often `args.lrate_decay * 1000` and `decay_rate` is typically 0.1 [S6, S20, unofficial].

### Parameters
*   **Learning Rate (`lr`):** Typically $5 \times 10^{-4}$ for Adam [S12, unofficial] or $10^{-3}$ [S14, unofficial].
*   **Batch Size (`N_rand`):** Number of rays sampled per iteration. Common values are 1024 or 2048 [S6, S12, unofficial].
*   **Number of Iterations (`n_iters`):** Typically 100,000 to 1,000,000 steps [S12, S16, unofficial].
*   **Positional Encoding Frequencies:** `pos_freq` (for position) is typically 10, and `dir_freq` (for direction) is typically 4 [S12, unofficial].
*   **Near/Far Bounds:** Scene-dependent. For Blender synthetic data, near=2.0, far=6.0 [S15, unofficial]. For LLFF, computed from bounding depths [S3, unofficial].

### Edge Cases and Pitfalls
*   **VRAM Overflow:** Rendering large batches can exceed GPU memory. Mitigated by chunking rays during the forward pass (e.g., `chunk=args.chunk`) [S6, S16, unofficial].
*   **Gradient Computation Order:** When computing higher-order derivatives for logging (e.g., gradients, Laplacians), these must be computed *before* calling `loss.backward()`, as the backward pass frees the autograd graph [S4, unofficial].
*   **Empty Checkpoints:** If a checkpoint is loaded but the step counter is 0, it is considered empty and should trigger an error or re-initialization [S17, unofficial].
*   **Ray Shuffling:** Ray indices should be shuffled at the start of each epoch or when the batch iterator resets to ensure random sampling order and prevent overfitting to specific spatial regions [S12, S16, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def train_nerf_loop(model, optimizer, dataloader, num_epochs, 
                    render_interval, checkpoint_interval):
    """
    Standard NeRF training loop.
    """
    def mse_loss(preds, targets):
        return sum((p - t) ** 2 for p, t in zip(preds, targets)) / len(preds)
    
    for epoch in range(num_epochs):
        model.set_training_mode(True)
        for batch in dataloader:
            rays_o = batch['rays_o']
            rays_d = batch['rays_d']
            targets = batch['targets']
            
            optimizer.zero_gradients()
            
            outputs = model.forward(rays_o, rays_d)
            preds = outputs['rgb']
            
            loss = mse_loss(preds, targets)
            if 'rgb_coarse' in outputs:
                loss += mse_loss(outputs['rgb_coarse'], targets)
                
            loss.backward()
            optimizer.step()
            
            if epoch % render_interval == 0:
                # Render validation images (implementation specific)
                pass
                
            if epoch % checkpoint_interval == 0:
                # Save model and optimizer state to disk (implementation specific)
                pass
```

## Subtopics

### [Training Ray Marching and Integration](2199-training-ray-marching-and-integration.md)
The differentiable forward pass that synthesizes a 2D image pixel color from a 3D implicit scene representation by integrating radiance along camera rays [G]. It solves the problem of mapping a continuous 5D implicit function to a 2D image by discretizing the ray integral [G]. It sets itself apart from [NeRF Evaluation and Metric Calculation](3079-nerf-evaluation-and-metric-calculation.md) by using stochastic sampling, adaptive step sizing, and occupancy grid pruning to optimize training efficiency, whereas evaluation uses deterministic rendering. It differs from [NeRF Evaluation and Metric Calculation](3079-nerf-evaluation-and-metric-calculation.md) by focusing strictly on the geometric integration and compositing logic rather than loss computation or metric evaluation [G].

### [Training Configuration](2332-training-configuration.md)
Training Configuration defines the hyperparameter sets, architectural constraints, and optimization routines required to train specific Neural Radiance Field (NeRF) variants from input images [G]. It solves the problem of translating generic differentiable rendering pipelines into stable, high-fidelity reconstructions by tuning the trade-off between reconstruction fidelity, training stability, and computational cost [G]. It differs from [Learning Rate Scheduling](2701-learning-rate-scheduling.md) and [Mixed Precision Training](2766-mixed-precision-training.md) by focusing on the structural orchestration of the training state rather than numerical precision or adaptive step sizing [G].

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
This family of methods integrates pre-trained monocular depth estimation (MDE) networks into the Neural Radiance Field (NeRF) optimization loop to resolve the shape-radiance ambiguity and improve geometric accuracy, particularly in sparse-view or few-shot settings. Unlike standard NeRF which relies solely on photometric consistency across input views, these methods use MDE outputs as supervisory signals or sampling guides to enforce metric depth consistency.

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

### Supersampling Baseline
A baseline method for evaluating NeRF on multiscale data by training on full-resolution images and using brute-force supersampling during evaluation, or training on multiscale data with supersampling during both training and evaluation [S24]. For every pixel, multiple jittered rays are sampled uniformly at random through the spatial footprint of the pixel [S24]. The mean of those rendered values is used as the predicted color in the loss function [S24]. This baseline relies on 'oracle' scale information that does not exist for most datasets [S24]. The 16x supersampling baseline performs worse than mip-NeRF and is significantly more expensive during both training and evaluation [S24].

### Two-stage training for proposers
A training schedule split into two equal-duration phases to stabilize learning of a trainable proposer network in NeRF-ID [S25, unofficial]. Phase 1 trains the learnt proposer to mimic the heuristic proposer by minimizing the L2 matching loss between their proposal sets [S25, unofficial]. Phase 2 trains all network components end-to-end, resetting the optimizer state and performing a linear warmup for 1,000 SGD steps to reduce shock from switching regimes [S25, unofficial]. Training from scratch sometimes works but often fails; two-stage training is consistently effective [S25, unofficial].

### JaxNeRF
A re-implementation of the original NeRF in JAX, used as a benchmark comparison for early works seeking to improve on training and rendering speed [S26]. It is slightly faster and more suited for distributed computing than the original TensorFlow implementation of NeRF [S26].

### Gradient Detachment in Training
A training strategy where the object field component is detached from the backbone to prevent gradient backpropagation to the rendering part, ensuring independent optimization [S27, unofficial]. With detach, gradients do not backpropagate to the NeRF backbone; without detach, gradients from the object field component backpropagate to the NeRF backbone, causing mutual influence [S27, unofficial]. With detach achieves better scene rendering and decomposition quality, while without detach causes a significant drop in rendering quality [S27, unofficial]. The hyper-parameter $\Delta d$ for empty 3D point losses is typically 0.05 meters [S27, unofficial].

### Ray Generator Network (RGN)
Used in MEIL-NeRF for incremental learning of NeRF [S28]. During training on task $T$, the RGN $f_T^{RGN}$ learns to map past principal rays from $f_{T-1}^{RGN}$ and current GT principal rays [S28]. During inference, a principal ray is generated using RGN, and non-principal rays are randomly generated around it using camera intrinsics $K$ to form a cone [S28]. The network architecture has 3 hidden layers with 16, 64, and 32 hidden units respectively [S28]. Estimated camera poses accumulate errors over tasks, but the generated approximate rays still effectively direct to the scene of interest near past task cameras, so exact reconstruction of past rays is not required [S28].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of training iterations and the number of rays sampled per iteration. The forward pass is $O(N_{rays} \cdot N_{samples})$ where $N_{samples}$ is the number of points per ray [G].
*   **Memory Complexity:** Proportional to the number of network parameters and the batch size (number of rays). VRAM usage is a critical constraint, often requiring chunking of ray batches [S6, S16, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales poorly with resolution due to the $O(H \cdot W)$ number of rays. Techniques like mip-NeRF [S24] address anti-aliasing, while hash-based encodings [S8, unofficial] modify the scene representation.
*   **Strengths:** High-fidelity novel view synthesis; handles complex geometry and appearance.
*   **Limitations:** Slow training and rendering; prone to overfitting with sparse views; requires careful hyperparameter tuning [S2][S19, unofficial].

## Background
The NeRF training loop was introduced in the seminal paper "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis" by Mildenhall et al. in 2020 [S6, S12, unofficial]. It established the standard approach of optimizing a coordinate MLP via stochastic gradient descent to minimize photometric loss [S6, S12, unofficial]. Subsequent works have refined this loop with specific sampling strategies like view morphing [S2], architectural changes such as hash-based encodings [S8, unofficial], and coarse-to-fine optimization schedules [S12, unofficial].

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
