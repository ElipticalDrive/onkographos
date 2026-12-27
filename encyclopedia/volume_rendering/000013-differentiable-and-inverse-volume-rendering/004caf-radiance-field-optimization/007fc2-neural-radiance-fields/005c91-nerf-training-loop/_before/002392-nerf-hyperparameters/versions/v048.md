# NeRF Hyperparameters

Also called: Hyperparameters, NeRF Training Hyperparameters, Training Hyperparameters, ViCA-NeRF Training

## Overview
NeRF hyperparameters define the configuration of the optimization loop, network architecture, sampling strategies, and loss functions required to train a Neural Radiance Field (NeRF) from input images [S1, S4][S8, unofficial]. This method specifies the concrete values and schedules for parameters such as learning rates, batch sizes, sample counts, and regularization weights, which are critical for converging to a high-fidelity 3D representation [S1, S2, S3, S4, S6][S8, unofficial][S10]. It sets itself apart from sibling methods by providing the specific numerical configurations and procedural steps for standard and variant NeRF training pipelines, rather than proposing new architectural primitives or sampling algorithms [G].

## How it works
The training process minimizes the photometric error between rendered and ground-truth images by optimizing the network parameters $\Theta$ via gradient descent [G]. The specific hyperparameters control the data pipeline, network capacity, and optimization trajectory [G].

### Inputs and Outputs
*   **Inputs:** A set of $N$ calibrated images with known camera poses (intrinsics and extrinsics), typically stored in a JSON format (e.g., Blender, LLFF, NeRF-360) [S9, S11, unofficial].
*   **Outputs:** A trained neural network (MLP) mapping 3D coordinates $\mathbf{x}$ and viewing directions $\mathbf{d}$ to volume density $\sigma$ and color $\mathbf{c}$ [S1]. Optimized camera poses are included as outputs when joint optimization is enabled [S14].

### Data Structures
*   **Dataset:** A loader (e.g., `NeRFDatasetLoader`) that yields batches of rays [S9, unofficial]. Each ray is defined by origin $\mathbf{o}$, direction $\mathbf{d}$, and near/far clipping planes $t_{\text{near}}, t_{\text{far}}$ [S9, unofficial].
*   **Batch:** Ray origins and directions are initially stacked into a bundle with shape $(H, W, 3)$ corresponding to image dimensions, then flattened to $(B, 3)$ where $B$ is the batch size in rays [S9, unofficial].
*   **Query Points:** For each ray, $K$ samples are drawn along the depth interval [G]. The query points tensor has shape $(B, K, 3)$ [S9, unofficial].
*   **Model Parameters:** Weights and biases for the MLP layers, including position and direction encoders and the density/color MLPs [S1].

### Numbered Steps

1.  **Data Loading and Preprocessing:**
    *   Load images and camera transforms [S9, unofficial].
    *   Normalize pixel values to $[0, 1]$ by dividing by 255.0 [S9, unofficial].
    *   Reserve one image for validation/testing [S9, unofficial].
    *   Generate rays for each pixel in the training images [S9, unofficial].

2.  **Ray Sampling:**
    *   For each ray in the batch, sample $K_c$ points uniformly or hierarchically between $t_{\text{near}}$ and $t_{\text{far}}$ [S1][S9, unofficial].
    *   Typical values: $K_c = 64$ (coarse), $K_f = 128$ (fine) [S1][S7, S8, unofficial].
    *   For unbounded scenes or background modeling, sample additional points from a background distribution (e.g., 16 coarse, 16 fine) [S19].

3.  **Positional Encoding (IPE):**
    *   Apply hierarchical positional encoding to coordinates $\mathbf{x}$ and directions $\mathbf{d}$ [S1][S7, unofficial].
    *   For position: $L_x$ frequency bands. Default $L_x = 10$ [S7, unofficial].
    *   For direction: $L_d$ frequency bands. Default $L_d = 4$ [S7, unofficial].
    *   The encoded vector is concatenated: $[\mathbf{x}, \sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x})]$ [S18, unofficial].
    *   *Variant (BARF):* Apply a gating scalar $\alpha(t)$ to higher frequency bands to stabilize pose optimization [S13].
        $$ \alpha(t) = \begin{cases} 0, & t < T_s \\ \frac{1}{2}(1 - \cos(\pi s)), & T_s \le t \le T_e \\ 1, & t > T_e \end{cases} $$
        where $s = \frac{t - T_s}{T_e - T_s}$ [S13].

4.  **Network Query:**
    *   Split query points into chunks of size `chunksize` (e.g., 4096) to manage memory [S9, unofficial].
    *   Forward pass through the MLP to obtain $\sigma$ and $\mathbf{c}$ for each sample [S9, unofficial].
    *   *Variant (Mega-NeRF):* Use a single shared MLP for both coarse and fine stages, reusing coarse outputs [S1].

5.  **Volume Rendering:**
    *   Compute opacity $\alpha_i$ and weight $w_i$ for each sample $i$ along the ray:
        $$ \alpha_i = 1 - \exp(-\sigma_i \delta_i) $$
        $$ w_i = \alpha_i \prod_{j=1}^{i-1} (1 - \alpha_j) $$
        where $\delta_i$ is the distance between samples [G].
    *   Render color $\hat{C}$ and depth $D$:
        $$ \hat{C} = \sum_{i=1}^{K} w_i \mathbf{c}_i, \quad D = \sum_{i=1}^{K} w_i t_i $$
    *   *Variant (DP-NeRF):* Apply tone mapping (gamma function) to predicted radiance before blur operations [S4].

6.  **Loss Computation:**
    *   Compute photometric loss (L1 or L2) between $\hat{C}$ and ground truth $C_{\text{gt}}$ [S1, S3][S9, unofficial].
    *   *Variant (ViCA-NeRF):* Add LPIPS loss [S3].
    *   *Variant (RoGUENeRF):* Add perceptual loss using VGG-19 features [S10].
    *   *Variant (Reliability-aware):* Apply reliability weights $w_{ij}(p)$ to suppress contradictory supervision from occluded/reflective regions [S12].
        $$ L_{\text{vc}} = \frac{\sum_{i,j} \sum_p w_{ij}(p) [\|C_i(p) - C_j(\pi_{ji}(p))\| + 0.1\|\nabla C_i(p) - \nabla C_j(\pi_{ji}(p))\|]}{\sum_{i,j} \sum_p w_{ij}(p) + 10^{-6}} $$
    *   *Variant (LU-NeRF-1):* Add total variation loss on depth for regularization [S14].
        $$ L_{\text{tv}} = \frac{1}{|R|} \sum_{r \in R} \sum_{i,j=1}^{K} (d_\theta(r_{i,j}) - d_\theta(r_{i,j+1}))^2 + (d_\theta(r_{i,j}) - d_\theta(r_{i+1,j}))^2 $$

7.  **Optimization Update:**
    *   Update parameters $\Theta$ using Adam optimizer with $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-7}$ [S5, S8, unofficial].
    *   Apply learning rate schedule (e.g., exponential decay) [S5, S8, unofficial].
    *   *Variant (EWC):* Add regularization term to keep parameters close to previous state [S16].
        $$ L_{\text{EWC}}(\theta_t) = L_{\text{NeRF}}(\theta_t) + \sum_i \frac{\lambda}{2} F_i (\theta_{t,i} - \theta_{t-1,i})^2 $$
    *   *Variant (Nerflets):* Adjust semantic loss weights dynamically [S19].

### Parameters and Typical Values

| Parameter | Symbol/Name | Typical Value(s) | Source |
| :--- | :--- | :--- | :--- |
| **Batch Size** | Rays per batch | 1024 [S4][S7, unofficial], 3072 [S5, unofficial], 4 [S10] | [S4][S5, S7, unofficial][S10] |
| **Coarse Samples** | $K_c$ | 64 [S1][S7, S8, unofficial], 32 [S9, unofficial] | [S1][S7, S8, S9, unofficial] |
| **Fine Samples** | $K_f$ | 128 [S1][S7, S8, unofficial], 64 [S4][S8, unofficial] | [S1, S4][S7, S8, unofficial] |
| **MLP Depth** | Layers | 8 [S1][S7, unofficial], 4 [S14] | [S1][S7, unofficial][S14] |
| **MLP Width** | Hidden units | 256 [S1][S7, unofficial], 512 [S1], 128 [S9, unofficial] | [S1][S7, S9, unofficial] |
| **Pos. Enc. Freq** | $L_x, L_d$ | $L_x=10, L_d=4$ [S7, unofficial] | [S7, unofficial] |
| **Learning Rate** | $\eta_0$ | $5 \times 10^{-4}$ [S5, S7, S8, unofficial] | [S5, S7, S8, unofficial] |
| **LR Decay** | Target | $5 \times 10^{-5}$ [S5, unofficial], $8 \times 10^{-5}$ [S4] | [S4][S5, unofficial] |
| **Iterations** | Total | 200k [S4][S7, unofficial], 300k [S8, unofficial], 4096 [S9, unofficial] | [S4][S7, S8, S9, unofficial] |
| **Chunk Size** | Minibatch | 4096 [S9, unofficial] | [S9, unofficial] |
| **Near/Far Clip** | $t_{\text{near}}, t_{\text{far}}$ | 2.0, 6.0 [S9, unofficial] | [S9, unofficial] |
| **Direction Cache** | Resolution | $16^3$ to $64^3$ [S8, unofficial] | [S8, unofficial] |
| **Direction Enc.** | $L_d$ (FastNeRF) | 1 [S8, unofficial] | [S8, unofficial] |
| **Loss Weights** | $\lambda_s, \lambda_e$ | 0.9, 0.1 [S4] | [S4] |
| **Detection Loss** | $\lambda_0, \lambda_1, \lambda_2$ | Varies by dataset [S2] | [S2] |
| **Exposure Scaling** | `learned_exposure_scaling` | False (default) [S11, unofficial] | [S11, unofficial] |
| **View Pairs** | Overlap threshold | > 30% [S12] | [S12] |
| **Reprojection** | Error threshold | < 2 pixels [S12] | [S12] |
| **Nerflets Count** | $N$ | 512 [S19] | [S19] |
| **Nerflets Temp** | $\tau$ | Init 1, decay 0.9/epoch [S19] | [S19] |
| **OmniSDF Layers** | SDF/Color | 8/256, 4/256 [S20] | [S20] |
| **OmniSDF Samples** | Per stage | 32 [S20] | [S20] |

### Edge Cases and Pitfalls
*   **Overfitting View-Dependent Artifacts:** On synthetic datasets, the view-dependent MLP may overfit, causing direction-dependent flickering. Mitigate by reducing direction encoding frequency ($L_d=1$) or using a smaller direction cache ($16^3$ to $64^3$) [S8, unofficial].
*   **Jaggies Artifacts:** High-resolution inputs projected into low-resolution latent spaces cause jagged edges. Resolve by linearly doubling the rendering resolution during a refinement stage (e.g., from 64 to 128) [S15, unofficial].
*   **Frequency Domain Overfitting:** High-frequency positional encoding can lead to poor interpolation. Tune the frequency of P.E. by enforcing consistency in the frequency domain of rendered images from slightly different viewpoints [S18, unofficial].
*   **Transparent Surfaces/Floaters:** Occlusion regularization can cause artifacts. Disable occlusion regularization in FreeNeRF variants [S17].
*   **Memory Limits:** Large batch sizes or high sample counts require chunking the forward pass (e.g., `chunksize=4096`) to avoid OOM errors [S9, unofficial].

## Subtopics

### [NeRF Initialization Strategies](8674-nerf-initialization-strategies.md)
Addresses slow convergence by leveraging pre-trained weights from 3D point clouds via a hypernetwork or initializing latent codes using 3D Morphable Models (3DMM) for parametric heads. Significantly reduces training time compared to random initialization.

### [Mega-NeRF Training Configuration](8766-mega-nerf-training-configuration.md)
Accelerates training for large-scale scenes by using a single shared MLP for coarse and fine sampling stages, reducing model queries by 25%.

### [Alpha Invariance / Inverse Scaling](10127-alpha-invariance-inverse-scaling.md)
Ensures opacity remains constant under scene scaling by inversely scaling volume density $\sigma(\mathbf{x})$ to preserve visual appearance across arbitrary scales.

### [Batch size scaling for computational parity](10942-batch-size-scaling-for-computational-parity.md)

### [Model Architecture Modifications](11313-model-architecture-modifications.md)
Alters the continuous volumetric scene representation $F_\Theta: (\mathbf{x}, \mathbf{d}) \rightarrow (\sigma, \mathbf{c})$ using specialized branches, hybrid structures, or multi-input/output designs to improve rendering quality, training speed, or semantic consistency.

### [Regularization Techniques](11314-regularization-techniques.md)
Mitigates artifacts (floaters, blur) in sparse-view scenarios by imposing structural, perceptual, or consistency constraints on density, normals, or image features, modifying the loss landscape rather than the data pipeline.

### [NeRF Pre-processing](12110-nerf-pre-processing.md)
Stabilizes training by normalizing image features and camera geometry, ensuring inputs fall within the effective range of positional encodings.

### [Exponential Learning Rate Decay with Delay](12969-exponential-learning-rate-decay-with-delay.md)
Interpolates between initial and final learning rates with an optional delay period, applying a reverse cosine decay multiplier during the delay phase before transitioning to log-linear decay.

### [Adaptive Time-step Training Framework](13342-adaptive-time-step-training-framework.md)
Reduces inference time steps in spike-based NeRFs by learning a scene-wise target time step $t^*$ while maintaining rendering quality through distillation.

### [Model Architecture and Encoding](13550-model-architecture-and-encoding.md)
Defines the canonical NeRF architecture using a monolithic MLP and hierarchical positional encoding, distinguishing it from hash grids or Gaussian primitives [G].

### [Sampling and Rendering Pipeline Configuration](15626-sampling-and-rendering-pipeline-configuration.md)
Controls ray-sampling mechanics, sample density, noise injection, and multi-resolution strategies to balance fidelity and computational cost [G].

### [Method-Specific Training Pipelines](15627-method-specific-training-pipelines.md)
Integrates domain-specific constraints (e.g., physical exposure models, generative adversarial frameworks) into the optimization loop [G].

### [Iterative 3D Super-Resolution](16434-iterative-3d-super-resolution.md)
Two-stage alternating framework using diffusion-based upscaling and 3D synchronization to achieve 4× reduction in optimization duration.

### [Random Patch Sampling](16594-random-patch-sampling.md)
Extracts image patches from random positions in ray space to prevent overfitting of CNN-based SR modules and model defocus blur.

### [Equal-Event Event Binning](16911-equal-event-event-binning.md)
Divides event streams into bins with equal event counts to leverage temporal blur prior for HDR NeRF training.

### [MI-shaping](18674-mi-shaping.md)
Applies contrastive loss on gradients of pixel gray values with respect to network weights to improve semantic label propagation.

### [NeRF Model Setup and Configuration](20253-nerf-model-setup-and-configuration.md)
Initializes geometry, texture modules, scene bounding volume, and sampling parameters before training.

### [Magic123 Coarse Stage](20303-magic123-coarse-stage.md)
Trains a NeRF from a single image using Instant-NGP acceleration and multi-modal regularization priors from 2D diffusion models.

### [DietNeRF](22404-dietnerf.md)
Enhances few-shot quality via an auxiliary semantic consistency loss.

### NeRF Training Configuration for View-Dependent Artifacts
Mitigates direction-dependent flickering on synthetic datasets by using a smaller direction-dependent cache ($16^3$ to $64^3$) or reducing Fourier encoding dimensionality for directions ($L=1$) [S8, unofficial].

### RoGUENeRF Training and Loss
Pre-trains on LLFF for 3000 epochs (~5 days), then fine-tunes for 1 hour per scene [S10]. Uses L1 photometric loss plus VGG-19 perceptual loss ($10^{-3}$ weight) [S10]. Batch size 4, LR $10^{-4}$, 4x V100 GPUs [S10].

### Learned Exposure Scaling
Learns exposure scaling offsets for RawNeRF, parameterized as an embedding initialized to zero, applied only for exposure indices > 0 [S11, unofficial].

### Reliability-aware NeRF
Suppresses contradictory supervision from unreliable regions (occluded, reflective) by filtering view pairs (>30% overlap) and correspondences (<2px reprojection error), applying reliability weights to cross-view loss [S12].

### BARF (Blending Artificially Realized Frequency)
Stabilizes early pose optimization using a coarse-to-fine positional encoding schedule gated by $\alpha(t)$, which anneals from 0 to 1 between $T_s$ and $T_e$ [S13].

### LU-NeRF-1
Jointly optimizes camera poses for mini-scenes (3-5 images) using a lightweight 4-layer MLP without positional encoding or view dependency [S14]. Uses total variation depth regularization (10x photometric loss) [S14].

### Dimension Refinement
Resolves jagged edges by linearly doubling the NeRF rendering resolution from 64 to 128 during a late-stage refinement phase [S15, unofficial].

### Elastic Weight Consolidation (EWC)
Regularizes current parameters $\theta_t$ to stay close to previous parameters $\theta_{t-1}$, weighted by Fisher information matrix elements $F_i$ [S16].

### FreeNeRF Frequency Regularization
Implements frequency regularization with a 90% schedule while disabling occlusion regularization to prevent transparent surface artifacts [S17].

### Frequency Domain Consistency Regularization
Tunes positional encoding frequency by enforcing consistency in the frequency domain of rendered images from slightly different viewpoints, avoiding overfitting without extra data [S18, unofficial].

### Nerflets Training Configuration
Uses 512 nerflets with scaling parameter $\eta=5$ [S19]. Ray sampling: 64 coarse/128 fine. Loss weights: $L_{\text{rgb}}$ increases from 0 to 1, $L_{\text{reg}}=0.1$ [S19]. Contrastive pairs sampled in 32x32 windows [S19].

### OmniSDF Training and Loss
Uses 8-layer/256-unit SDF network and 4-layer/256-unit color network [S20]. Total loss combines L1 photometric, eikonal, and mask losses [S20]. Samples 32 points per stage [S20].

## Operating characteristics
*   **Time Complexity:** Training time scales with the number of iterations, batch size, and sample counts [G]. Quadruples when increasing sampling resolution from 32x32 to 64x64 [S6]. Typical convergence takes 17–25 hours on an NVIDIA RTX 3090 for 200–300k iterations [S5, unofficial].
*   **Memory Complexity:** Memory usage is dominated by the MLP parameters and the activation cache for gradients [G]. Chunking (e.g., 4096 points) is necessary to fit large batches into GPU memory [S9, unofficial].
*   **Performance:** Standard NeRF achieves ~31-32 dB PSNR on Blender Lego after 200k iterations [S7, unofficial]. Mip-NeRF variants offer improved anti-aliasing but require more parameters and time [S1].
*   **Strengths:** High-fidelity novel view synthesis; differentiable nature allows end-to-end optimization [G].
*   **Limitations:** Sensitive to hyperparameter choices (e.g., learning rate, sample counts); prone to artifacts (floaters, jaggies) if not regularized [S1][S15, unofficial][S17].
*   **When to Use:** When high-quality novel views are required from a moderate number of input images and computational resources allow for lengthy optimization [G].
*   **When Not to Use:** For real-time applications requiring immediate reconstruction; for scenes with extreme dynamic content without specialized extensions [G].

## Background
NeRF represents a continuous 3D scene as a differentiable function mapping coordinates and viewing directions to density and color, optimized via gradient descent [G]. The method has spawned numerous variants addressing scalability, speed, and specific artifacts, leading to a complex landscape of training configurations [S1, S4][S8, unofficial].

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
