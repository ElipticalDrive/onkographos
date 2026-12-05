# NeRF Hyperparameters

Also called: Hyperparameters, NeRF Training Hyperparameters, Training Hyperparameters, ViCA-NeRF Training

## Overview

NeRF hyperparameters define the specific configuration of the optimization loop, network architecture, and sampling strategies required to train a Neural Radiance Field (NeRF) from a set of posed images. This method addresses the problem of configuring the differentiable volume rendering pipeline to minimize photometric error between rendered and ground-truth images [G]. What sets this collection apart from sibling methods is its focus on the static and dynamic settings—such as learning rates, batch sizes, sample counts, and regularization weights—that govern the convergence and quality of the canonical NeRF and its variants, rather than the fundamental architectural changes or novel loss formulations introduced by specific extensions like [DONeRF](4461-donerf.md) or [AR-NeRF Training Configuration](12407-ar-nerf-training-configuration.md).

## How it works

### Inputs and Outputs
*   **Inputs:** A dataset of $N$ images with known camera poses (intrinsics and extrinsics), typically normalized to $[0, 1]$ or $[-1, 1]$ ranges.
*   **Outputs:** A trained neural network $F_\Theta$ (typically an MLP) mapping 3D coordinates $\mathbf{x}$ and viewing directions $\mathbf{d}$ to volume density $\sigma$ and view-dependent color $\mathbf{c}$, along with optimized camera poses if joint optimization is enabled.

### Data Structures
The core data structure is the ray bundle, defined for each pixel $(u, v)$ in an image with focal length $f$ and principal point $(c_x, c_y)$:
1.  **Ray Origin:** $\mathbf{o} = \mathbf{C} - R \cdot [u - c_x, v - c_y, f]^T / f$, where $\mathbf{C}$ is the camera center and $R$ is the rotation matrix.
2.  **Ray Direction:** $\mathbf{d} = R \cdot [u - c_x, v - c_y, f]^T / f$, normalized to unit length.
3.  **Query Points:** A tensor of shape $(B, S, 3)$ containing $S$ sample points along $B$ rays, computed as $\mathbf{x}_i = \mathbf{o} + t_i \mathbf{d}$, where $t_i$ are depths sampled between near and far clipping planes.

### Numbered Steps

1.  **Data Loading and Preprocessing:**
    *   Load images and camera parameters.
    *   Normalize pixel values to $[0, 1]$ by dividing by 255.0 [S9, unofficial].
    *   Reserve a subset of images for validation/testing (e.g., index 99 or 101) [S9, unofficial].
    *   Apply tone mapping (gamma function) to predicted radiance if motion blur or physical priors are involved, ensuring the blur operation applies to scene irradiance [S4].

2.  **Ray Sampling:**
    *   For each training batch, generate $B$ random rays (e.g., $B=1024$ [S4][S7, unofficial] or $B=3072$ [S5, unofficial]).
    *   Sample $S_c$ coarse points and $S_f$ fine points along each ray. Common configurations include $S_c=64, S_f=128$ [S7, S8, unofficial] or $S_c=64, S_f=64$ for LLFF datasets [S8, unofficial].
    *   For unbounded scenes, sample background points separately (e.g., 16 coarse, 16 fine) [S19].

3.  **Network Forward Pass:**
    *   Query the NeRF MLP with query points $\mathbf{x}$ and directions $\mathbf{d}$.
    *   Apply positional encoding $\gamma(\mathbf{x})$ and $\gamma(\mathbf{d})$. Standard settings use 10 frequencies for position and 4 for direction [S7, unofficial].
    *   Output density $\sigma$ and color $\mathbf{c}$.

4.  **Volume Rendering:**
    *   Compute opacity $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$, where $\delta_i$ is the distance between samples.
    *   Compute final color $C(\mathbf{r}) = \sum_{i=1}^S T_i \alpha_i \mathbf{c}_i$, where $T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)$ [G].

5.  **Loss Computation:**
    *   Calculate photometric loss, typically L1 or L2 between rendered color $C(\mathbf{r})$ and ground truth $I(\mathbf{r})$ [S7, unofficial][S14].
    *   Add regularization terms if applicable (e.g., LPIPS [S3], Total Variation [S14], Eikonal [S20]).

6.  **Optimization Update:**
    *   Compute gradients via backpropagation.
    *   Update parameters using an optimizer (typically Adam) [S5, S8, unofficial].
    *   Apply learning rate decay schedules [S4, S6].

### Formulas

**Positional Encoding (Standard):**
$$ \gamma(\mathbf{x}) = [\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x})] $$
where $L$ is the number of frequencies [S18, unofficial].

**BARF Gating Scalar:**
$$ \alpha(t) = \begin{cases} 0, & t < T_s \\ \frac{1}{2}(1 - \cos(\pi s)), & T_s \le t \le T_e \\ 1, & t > T_e \end{cases} $$
where $s = \frac{t - T_s}{T_e - T_s}$ [S13].

**Reliability-Aware Cross-View Loss:**
$$ L_{vc} = \frac{\sum_{i \in \text{views}} \sum_p w_{ij}(p) [\|C_i(p) - C_j(\pi_{ji}(p))\| + 0.1\|\nabla C_i(p) - \nabla C_j(\pi_{ji}(p))\|]}{\sum_{i \in \text{views}} \sum_p w_{ij}(p) + 10^{-6}} $$
where $w_{ij}(p) = m_i(p) m_j(\pi_{ji}(p))$ and $m$ is a binary reliability mask [S12].

**EWC Regularization:**
$$ L_{EWC}(\theta_t) = L_{NeRF}(\theta_t) + \sum_i \frac{\lambda}{2} F_i (\theta_{t,i} - \theta_{t-1,i})^2 $$
where $F_i$ is the Fisher information matrix diagonal [S16].

### Parameters and Typical Values

*   **Learning Rate ($\eta$):** Initial value typically $5 \times 10^{-4}$ [S4][S7, S8, unofficial]. Decays exponentially to $5 \times 10^{-5}$ [S5, unofficial] or $8 \times 10^{-5}$ [S4].
*   **Optimizer:** Adam with $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-7}$ [S5, S8, unofficial].
*   **Batch Size (Rays):** 1024 [S4][S7, unofficial], 3072 [S5, unofficial], or 1000 [S8, unofficial].
*   **Samples per Ray:** Coarse: 64 [S7, S8, unofficial][S19]; Fine: 64 [S4][S8, unofficial] or 128 [S7, unofficial][S19].
*   **MLP Architecture:** 8 layers, 256 hidden units [S1][S7, S8, unofficial]. Variants use 4 layers/128 units for direction [S8, unofficial] or 4 layers/256 units for color [S20].
*   **Training Iterations:** 200,000 [S4][S7, unofficial], 300,000 [S8, unofficial], or 40,960 [S9, unofficial].
*   **Chunk Size:** 4096 points per minibatch to manage memory [S9, unofficial].
*   **Clipping Planes:** Near: 2.0, Far: 6.0 [S9, unofficial].

### Edge Cases and Pitfalls

*   **Overfitting View-Dependent Artifacts:** On synthetic datasets, the view-dependent MLP may overfit, causing direction-dependent flickering. Mitigation includes reducing Fourier encoding dimensionality for directions ($L=1$ instead of $4$) or using a smaller direction-dependent cache ($16^3$ to $64^3$) [S8, unofficial].
*   **Jaggies:** High-resolution inputs projected into low-resolution latent spaces cause jagged edges. Resolution refinement (linearly doubling from 64 to 128) mitigates this [S15, unofficial].
*   **Transparent Surfaces and Floaters:** Occlusion regularization can cause artifacts; disabling it may be necessary for specific datasets [S17].
*   **Frequency Domain Consistency:** If the positional encoding frequency is too high, the model may overfit to noise. Tuning the frequency based on a threshold of frequency domain differences between slightly varied viewpoints can prevent this [S18, unofficial].

## Subtopics

### [NeRF Initialization Strategies](8674-nerf-initialization-strategies.md)
NeRF Initialization Strategies address the problem of slow convergence in standard Neural Radiance Field (NeRF) training, which requires tens of thousands of epochs to reach high-quality reconstruction. This method sets apart from random initialization by leveraging pre-trained weights from related tasks—specifically, generating NeRF weights from 3D point clouds via a hypernetwork or initializing latent codes using 3D Morphable Models (3DMM) for parametric heads—to significantly reduce the required training time.

### [Mega-NeRF Training Configuration](8766-mega-nerf-training-configuration.md)
Mega-NeRF is a training configuration for Neural Radiance Fields (NeRF) designed to accelerate training and reduce model query costs for large-scale scenes. It differs from standard NeRF by using a single shared Multi-Layer Perceptron (MLP) for both coarse and fine sampling stages, which reduces model size and saves 25% of model queries per ray by reusing coarse outputs during the fine rendering stage.

### [Alpha Invariance / Inverse Scaling](10127-alpha-invariance-inverse-scaling.md)
Alpha invariance is a property in neural volume rendering where the opacity (alpha value) of a discretized segment remains constant despite changes in the scene's physical scale. It solves the problem that the magnitude of the optimized volume density $\sigma(\mathbf{x})$ is intrinsically tied to the domain of integration (distance along the ray), meaning that scaling the scene requires inversely scaling the density to preserve the visual appearance of local geometry. Unlike Multi-Plane Images (MPIs) which fix discretization in advance, NeRF's continuous density parameterization allows flexible resampling but requires this specific handling to maintain robust view synthesis across arbitrary scene scales.

### [Batch size scaling for computational parity](10942-batch-size-scaling-for-computational-parity.md)

### [Model Architecture Modifications](11313-model-architecture-modifications.md)
Model Architecture Modifications alter the continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$ by modifying the input space, network topology, or output space to address challenges such as dynamic scenes, noise, semantic understanding, or computational efficiency. Unlike the baseline NeRF [Parent](3065-nerf-hyperparameters.md) which uses a monolithic MLP, these architectures employ specialized branches, hybrid structures, or multi-input/output designs to improve rendering quality, training speed, or semantic consistency.

### [Regularization Techniques](11314-regularization-techniques.md)
Regularization techniques in NeRF training are loss terms or constraints added to the optimization objective to mitigate artifacts (such as floaters, noise, or blur) and improve geometry reconstruction, particularly in sparse-view or ill-posed settings. They differ from [NeRF Initialization Strategies](8674-nerf-initialization-strategies.md) by acting during the optimization loop rather than at setup, and from [Model Architecture Modifications](11313-model-architecture-modifications.md) by modifying the loss function rather than the network structure. They address the ambiguity of inverse volume rendering by biasing the solution toward physically plausible or statistically natural distributions.

### [NeRF Pre-processing](12110-nerf-pre-processing.md)
NeRF pre-processing stabilizes training by constraining the dynamic range of image features and normalizing camera geometry before optimization. It addresses feature fluctuations caused by varying exposure, illumination, and occlusions, which otherwise lead to unstable MLP training. Unlike sibling methods that modify architecture or loss functions, this approach treats normalization as a conventional data preparation step to ensure inputs fall within the effective range of positional encodings.

### [Exponential Learning Rate Decay with Delay](12969-exponential-learning-rate-decay-with-delay.md)
Exponential Learning Rate Decay with Delay is a continuous learning rate schedule function used in NeRF optimization that interpolates between an initial and final learning rate over a specified number of steps, with an optional initial delay period. It distinguishes itself from standard exponential decay by applying a reverse cosine decay multiplier during the delay phase before transitioning to the main log-linear decay trajectory.

### [Adaptive Time-step Training Framework](13342-adaptive-time-step-training-framework.md)
Adaptive Time-step Training (PATA) is a training strategy for spike-based Neural Radiance Fields (NeRF) that reduces inference time steps by learning a scene-wise target time step $t^*$ while maintaining rendering quality through distillation and loss functions. Unlike sample-level or layer-level dynamic inference strategies which cause irregular execution, PATA uses a scene-wise temporal budget to preserve the parallel rendering pattern required by dense ray sampling. It converts time-step selection from a manually tuned hyperparameter into a learned scene-wise budget, reducing temporal computation while preserving rendering behavior.

### [Model Architecture and Encoding](13550-model-architecture-and-encoding.md)
The Model Architecture and Encoding family defines the neural network components that map spatial coordinates and viewing directions to volume density and view-dependent radiance in neural radiance fields [18457, 18459, 18217, 18221]. It solves the problem of representing continuous 3D scenes as differentiable functions, enabling novel view synthesis through volume rendering [18457, 18459, 18217, 18221]. What sets the canonical architecture apart from its siblings is its strict dual-branch design: a view-independent density branch and a view-dependent color branch, connected by a bottleneck feature vector, which balances computational efficiency with the ability to model complex view-dependent effects [18457].

### [Sampling and Rendering Pipeline Configuration](15626-sampling-and-rendering-pipeline-configuration.md)
This configuration defines the parameters and logic for generating rays and querying the neural radiance field during training and inference. It solves the problem of balancing rendering fidelity with computational cost by controlling sample density, noise injection, and multi-resolution strategies [G]. It differs from sibling configurations by focusing specifically on the ray-sampling mechanics and the structure of the rendering kwargs dictionary, rather than initialization weights, architecture, or regularization terms [G].

### [Method-Specific Training Pipelines](15627-method-specific-training-pipelines.md)
This family covers specialized training configurations and optimization loops for Neural Radiance Fields (NeRF) that deviate from standard baselines to handle specific input conditions or scene structures [G]. Unlike generic NeRF training, these pipelines integrate domain-specific constraints—such as physical exposure models for motion blur, generative adversarial frameworks for single-image synthesis, or coordinate contraction for large-scale stratified environments—directly into the optimization loop [BAD-NeRF](13523-bad-nerf.md), [Pix2NeRF Training Configuration](14803-pix2nerf-training-configuration.md), and [Strata-NeRF Training Configuration](#strata-nerf-training-configuration) [G].

### [Iterative 3D Super-Resolution](16434-iterative-3d-super-resolution.md)
Iterative 3D Super-Resolution (I3DS) is a two-stage alternating training framework designed to super-resolve Neural Radiance Fields (NeRFs) by disentangling 2D image upscaling from 3D NeRF synchronization. Unlike direct score distillation methods that produce blurred details due to local ray supervision, I3DS uses a diffusion-based upscaler to generate high-resolution, low-resolution-consistent images in Stage 1, then synchronizes these images into the 3D representation in Stage 2 to enforce multi-view consistency. It is distinguished from NeRF editing approaches by optimizing both stages concurrently and replacing all training images in a single batch, achieving a 4× reduction in optimization duration.

### [Random Patch Sampling](16594-random-patch-sampling.md)
Random patch sampling is a training strategy for Neural Radiance Field (NeRF) models, specifically those employing Super-Resolution (SR) modules or handling defocus blur, where image patches are extracted from random positions in the ray space rather than a fixed grid. It addresses the overfitting of CNN-based SR modules on small NeRF datasets by ensuring convolutional kernels see diverse patterns, and models defocus blur interference by sampling neighboring rays within a patch. Unlike grid-based patch sampling, it avoids cutting ray space strictly, allowing kernels to capture variations between grid boundaries. In deblurring contexts, it also reduces training time by allowing neighboring pixels to share ray computations.

### [Equal-Event Event Binning](16911-equal-event-event-binning.md)
Equal-Event Event Binning divides an event stream into bins containing an equal number of events to leverage the temporal blur prior for event loss optimization in HDR NeRF training. It sets itself apart from uniform time-step binning by adapting bin boundaries to event density, ensuring that each bin contributes equally to the temporal integration of the blur model.

### [MI-shaping](18674-mi-shaping.md)
MI-shaping is a training technique that improves the suitability of a NeRF for semantic label propagation by applying a contrastive loss on the gradients of pixel gray values with respect to the network weights. It specifically targets the RGB linear layer to increase the mutual information between perturbed responses of semantically similar rays. Unlike standard NeRF training which only minimizes photometric error, MI-shaping explicitly aligns the gradient space of the network to reflect semantic similarity, as measured by DINO features.

### [NeRF Model Setup and Configuration](20253-nerf-model-setup-and-configuration.md)
This method initializes the NeRF model's geometry and texture modules, scene bounding volume, occupancy grids, and sampling parameters based on whether a learned background is enabled. It establishes the coordinate space and sampling constants required before the first training iteration, distinguishing itself from sibling methods by configuring static scene representations (AABB vs. unbounded sphere) and derived sampling values rather than dynamic weight updates or architectural changes.

### [Magic123 Coarse Stage](20303-magic123-coarse-stage.md)
The Magic123 Coarse Stage trains a Neural Radiance Field (NeRF) to reconstruct a foreground object from a single reference image. It distinguishes itself by combining Instant-NGP acceleration with multi-modal regularization priors derived from off-the-shelf 2D models to prevent geometric collapse and high-frequency artifacts. Unlike standard NeRF training which relies primarily on photometric loss, this method integrates novel view guidance from diffusion priors to constrain unobserved geometry.

### DietNeRF
A method proposed by Jain et al. to enhance few-shot quality via an auxiliary semantic consistency loss.

### NeRF Training Configuration for View-Dependent Artifacts
Mitigates direction-dependent flickering artifacts on synthetic datasets caused by overfitting of the view-dependent MLP [S8, unofficial]. It sets itself apart by adjusting the Fourier feature encoding of view directions (setting $L=1$ instead of $4$) or using a smaller direction-dependent cache ($16^3$ to $64^3$) [S8, unofficial]. PSNR with $L=1$ is 29.748dB, compared to 29.449dB for $L=3$ [S8, unofficial].

### RoGUENeRF Training and Loss
Pre-trains on LLFF dataset using NeRF renders for 3000 epochs (~5 days), then fine-tunes on new scenes for 1 hour per scene [S10]. It uses a loss function $L = |\hat{H}_i - H_i|_1 + 10^{-3}|\omega(\hat{H}_i) - \omega(H_i)|_1$, where $\omega$ is a pre-trained VGG-19 [S10]. Batch size is 4, learning rate is $1 \times 10^{-4}$, optimized with Adam on 4x Nvidia V100 GPUs [S10].

### Learned Exposure Scaling
A mechanism to learn exposure scaling offsets for RawNeRF, parameterized as an offset from 1, constrained to be zero for exposure index 0 [S11, unofficial]. If enabled, it creates an embedding `exposure_scaling_offsets` and multiplies RGB by `1 + mask * exposure_scaling_offsets(exposure_idx)` during rendering [S11, unofficial].

### Reliability-aware NeRF
Incorporates scene-reliability information into pose-aligned cross-view supervision to suppress contradictory supervision from occluded, reflective, and unstable background regions [S12]. It filters view pairs with overlapping valid regions >30% and correspondences with reprojection error <2 pixels [S12]. The loss $L_{vc}$ weights pixels by reliability masks $m_i(p)$ [S12].

### BARF (Blending Artificially Realized Frequency)
Coarse-to-fine positional encoding schedule that stabilizes early pose optimization by gating higher frequency bands with a cosine-annealed scalar $\alpha(t)$ [S13]. The gating scalar is 0 before $T_s$, interpolates between $T_s$ and $T_e$, and is 1 after $T_e$ [S13]. Applied to both position and direction encodings [S13].

### LU-NeRF-1
A small NeRF model that jointly optimizes camera poses as extra parameters to estimate relative poses for mini-scenes (typically three to five images) [S14]. It uses a 4-layer MLP without positional encoding or view direction conditioning [S14]. It freezes one camera pose at identity and applies a total variation loss for depth regularization, weighted 10 times larger than the photometric $\ell_2$ loss [S14].

### Dimension Refinement
A post-processing or late-stage refinement step that linearly doubles the NeRF rendering resolution to resolve jagged edges (jaggies) caused by high-resolution input into low-resolution latent space [S15, unofficial]. It initializes rendering dimension at 64 and linearly increases it to 128 during the refinement stage [S15, unofficial].

### Elastic Weight Consolidation (EWC)
A regularization technique that constrains the current model parameters to remain close to the previous model parameters, weighted by the importance of each parameter (Fisher information matrix) [S16]. The regularization strength $\lambda$ is tuned via grid search, typically around $10^5$ [S16].

### FreeNeRF Frequency Regularization
Adaptation of FreeNeRF that implements frequency regularization with a specific schedule (90%) while disabling occlusion regularization to prevent artifacts like transparent surfaces and floaters [S17].

### Frequency Domain Consistency Regularization
A strategy to tune the frequency of Positional Encoding (P.E.) by enforcing consistency in the frequency domain of rendered 2D images from slightly different viewpoints, avoiding overfitting without extra data [S18, unofficial]. It assumes that slightly changing the viewpoint should not significantly impact the frequency domain if the scene is free of high-frequency floating artifacts [S18, unofficial].

### Nerflets Training Configuration
Uses a higher semantic loss weight early in training to encourage better nerflet positioning [S19]. It uses 512 nerflets, scaling parameter $\eta=5$, and temperature $\tau$ decaying by 0.9 each epoch [S19]. Ray sampling uses 64 coarse and 128 fine samples [S19]. Contrastive ray pairs are sampled within a $32 \times 32$ pixel window [S19].

### OmniSDF Training and Loss
Uses a total loss $L_{total} = L_{RGB} + \omega_{eik} L_{eik} + \omega_{mask} L_{mask}$ [S20]. The SDF network has 8 layers of 256 neurons, and the color network has 4 layers of 256 neurons [S20]. Positional encoding uses 6 frequency bands for SDF and 10 for background NeRF [S20]. Sample counts include 32 samples for whole-space sphere, coarse voxel, adaptive fine voxel stages, and background, plus 32 for importance sampling within sphoxels [S20].

## Operating characteristics

*   **Time Complexity:** Training time scales with the number of iterations, batch size, and samples per ray. Convergence typically requires 200,000–300,000 iterations [S4][S7, S8, unofficial]. On an NVIDIA RTX 3090, training can take 17–25 hours for 200–300k iterations [S5, unofficial].
*   **Memory Complexity:** Memory usage is dominated by the MLP parameters and the storage of intermediate gradients. Chunking (e.g., 4096 points) is used to manage GPU memory during the forward pass [S9, unofficial].
*   **Performance:** Standard NeRF configurations achieve PSNR ~31-32 dB on Blender synthetic scenes after 200k iterations [S7, unofficial]. Mip-NeRF 360 variants can achieve PSNR 33.09 with 0.61M parameters in 2.89 hours [S1].
*   **Scaling:** Training time quadruples when increasing sampling resolution from 32x32 to 64x64 [S6]. The relative speedup of optimized models (like Mip-NeRF 360) increases as model capacity rises [S1].
*   **Strengths:** High-quality novel view synthesis; flexible resolution; differentiable rendering allows gradient-based optimization.
*   **Limitations:** Slow training convergence; prone to artifacts like floaters and view-dependent flickering if hyperparameters are not tuned; sensitive to positional encoding frequency [S8, S18, unofficial].

## Background

NeRF hyperparameters originated with the seminal "Neural Radiance Fields" paper by Mildenhall et al. (2020) [G], which established the baseline configuration of an 8-layer MLP with 256 hidden units, 10 positional encoding frequencies for position, 4 for direction, and Adam optimization with a learning rate of $5 \times 10^{-4}$ [G]. Subsequent works have refined these parameters to address specific challenges: Mip-NeRF 360 introduced anti-aliasing and unbounded scene handling [S1], FastNeRF optimized for speed with reduced sample counts and direction caches [S8, unofficial], and BARF introduced coarse-to-fine encoding schedules for pose optimization [S13]. The field has evolved to include specialized configurations for few-shot learning [S18, unofficial], dynamic scenes [S4], and large-scale environments [S1].

## Sources

[S1] Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields, https://doi.org/10.1109/cvpr52688.2022.00539, fetched 2026-10-26
[S2] StegaNeRF: Embedding Invisible Information within Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.00047, fetched 2026-10-26
[S3] ViCA-NeRF: View-Consistency-Aware 3D Editing of Neural Radiance Fields, https://arxiv.org/abs/2402.00864v1, fetched 2026-10-26
[S4] DP-NeRF: Deblurred Neural Radiance Field with Physical Scene Priors, https://arxiv.org/abs/2211.12046v4, fetched 2026-10-26
[S5] DM-NeRF: 3D Scene Geometry Decomposition and Manipulation from 2D Images, https://arxiv.org/abs/2208.07227v2, fetched 2026-10-26 (unofficial)
[S6] Non-line-of-Sight Imaging via Neural Transient Fields, https://doi.org/10.1109/tpami.2021.3076062, fetched 2026-10-26
[S7] damn8daniel/nerf-from-scratch, https://github.com/damn8daniel/nerf-from-scratch, fetched 2026-10-26 (unofficial)
[S8] FastNeRF by Garbin et al., https://arxiv.org/abs/2103.10380, fetched 2026-10-26 (unofficial)
[S9] rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, https://github.com/rigved-sanku/NeRF-Implementation-for-Efficient-3D-Scene-Reconstruction, fetched 2026-10-27 (unofficial)
[S10] RoGUENeRF: A Robust Geometry-Consistent Universal Enhancer for NeRF, https://doi.org/10.1007/978-3-031-73254-6_4, fetched 2026-10-29
[S11] google-research/multinerf, https://github.com/google-research/multinerf, fetched 2026-10-26 (unofficial)
[S12] High fidelity three dimensional reconstruction and interactive visualization of public art sculptures using neural radiance fields, https://link.springer.com/article/10.1007/s44163-026-02441-3, fetched 2026-10-26
[S13] MZEN: Multi-zoom Enhanced NeRF for 3-D Reconstruction with Unknown Camera Poses, https://link.springer.com/article/10.1007/s10994-026-07114-x, fetched 2026-10-26
[S14] LU-NeRF: Scene and Pose Estimation by Synchronizing Local Unposed NeRFs, https://doi.org/10.1109/iccv51070.2023.01679, fetched 2026-10-26
[S15] DITTO-NeRF: Diffusion-based Iterative Text To Omni-directional 3D Model, https://arxiv.org/abs/2304.02827v1, fetched 2026-10-26 (unofficial)
[S16] CLNeRF: Continual Learning Meets NeRF, https://doi.org/10.1109/iccv51070.2023.02119, fetched 2026-10-26
[S17] Preface: A Data-driven Volumetric Prior for Few-shot Ultra High-resolution Face Synthesis, https://doi.org/10.1109/iccv51070.2023.00315, fetched 2026-10-27
[S18] Harnessing Low-Frequency Neural Fields for Few-Shot View Synthesis, https://doi.org/10.48550/arxiv.2303.08370, fetched 2026-10-29 (unofficial)
[S19] Nerflets: Local Radiance Fields for Efficient Structure-Aware 3D Scene Representation from 2D Supervision, https://doi.org/10.1109/cvpr52729.2023.00800, fetched 2026-10-26
[S20] OmniSDF: Scene Reconstruction Using Omnidirectional Signed Distance Functions and Adaptive Binoctrees, https://doi.org/10.1109/cvpr52733.2024.01912, fetched 2026-10-26
