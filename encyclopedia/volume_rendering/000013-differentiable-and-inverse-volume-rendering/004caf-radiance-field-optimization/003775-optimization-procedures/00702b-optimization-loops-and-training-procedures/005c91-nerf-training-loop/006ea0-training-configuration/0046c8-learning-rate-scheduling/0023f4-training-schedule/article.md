# Training Schedule

Also called: DCCVT Training Configuration, NeuS2 Training Details

## Overview
Training schedules define the temporal progression of hyperparameters, loss functions, and structural updates during the optimization of differentiable volume rendering models [S1][S4, unofficial][S10, unofficial]. They solve the problem of unstable convergence, local minima, and slow training times inherent in high-dimensional radiance field optimization by decoupling coarse geometry learning from fine detail refinement [S1][S4, unofficial][S10, unofficial]. Unlike [Learning Rate Scheduling](2701-learning-rate-scheduling.md), which focuses solely on step-size adaptation, this method encompasses the activation/deactivation of specific loss terms, structural densification/pruning cycles, and resolution scaling [S1][S4, unofficial][S10, unofficial].

## How it works
The method comprises several distinct scheduling strategies applied to different aspects of the training loop. Implementers must select the appropriate schedule based on the scene type (static/dynamic) and representation (NeRF, Gaussian Splatting, etc.).

### Static Scene Reconstruction (NeuS2)
For static scenes, the training is divided into a single continuous phase with specific iteration counts [S1].
1. **Initialization**: Initialize point sizes with the average distance to the four nearest neighbors [S3].
2. **Optimization**: Optimize point position, size, and features, camera model and poses, neural network weights, and tone mapper parameters [S3].
3. **Iteration Count**: Train for 15,000 iterations [S1].

### Dynamic Scene Reconstruction (NeuS2)
Dynamic scenes use a multi-stage approach to handle temporal coherence and deformation [S1].
1. **First Frame Training**:
   * Train the first frame from scratch for 2,000 iterations (4,000 iterations for complex geometries like the Lego sequence) [S1].
   * Optimize global transformation independently for the first 100 iterations [S1].
   * Fine-tune network parameters and global deformation together for the remaining iterations [S1].
2. **Subsequent Frame Training**:
   * Train each subsequent frame for 1,100 iterations [S1].
   * Optimize global transformation independently for the first 100 iterations [S1].
   * Fine-tune network parameters and global deformation together for the remaining iterations [S1].

### Surface Splatting Training (3DSS / TRIPS)
This schedule manages the lifecycle of surfels/points through three distinct phases [S3][S4, unofficial].
1. **Warm-up Phase**:
   * Duration: 20 epochs [S3].
   * Losses: Activate only photometric and silhouette losses [S4, unofficial].
   * Resolution: Train with half image resolutions [S3].
   * Purpose: Allow the surfel set to deform toward observed images under initial sparse coverage [S4, unofficial].
2. **Densification Phase**:
   * Duration: Until 14–25% of the training process [S2, unofficial].
   * Actions: Enable adaptive density control (splitting/pruning) [S4, unofficial].
   * Losses: Disable silhouette loss; activate geometric regularizers ($L_{cons}$, $L_{nc}$) [S4, unofficial].
   * Densification Frequency: Perform densification every 4 epochs [S2, unofficial].
   * Optional Pruning: If ground-truth masks are available, periodically remove floater surfels that consistently project outside the foreground mask across a majority of training views [S4, unofficial].
   * Random Zoom: Randomly zoom in and out each epoch to train all convolution weights (not shared) to contribute to the final result [S3].
   * Loss Schedule: Use a combination of MSE and SSIM in the first 50 epochs to speed up training, then switch to VGG-loss [S3].
3. **Refinement Phase**:
   * Actions: Freeze densification [S4, unofficial].
   * Losses: Fine-tune with all remaining losses until convergence [S4, unofficial].
   * Pruning: Structure-aware importance score pruning is applied at 42–50% of the training process [S2, unofficial].
   * Final Pruning: For heterogeneous regions (e.g., BigBrain cerebellar chunks), prune three times: twice during densification at epochs 200 and 300 (ratio 0.8), and once after densification at epoch 800 (ratio 0.85) [S2, unofficial].

### NeRFLight Training Schedule
This schedule manages the transition from implicit MLP to explicit grid representations [S5].
1. **Coarse Stage**:
   * Duration: 1,000 epochs [S5].
   * Optimizer: Adam [S5].
   * Learning Rate: $1 \times 10^{-3}$ [S5].
   * Voxel Grid Resolution: $256^3$ for NeRF-synthetic, $320^3$ for Tanks and Temples [S5].
   * Batch Size: 16,384 for NeRF-synthetic, 8,192 for Tanks and Temples [S5].
   * Sparsity Regularization: $\lambda_s = 1 \times 10^{-5}$ [S5].
   * Alpha Threshold for Pruning: $\tau_\alpha = 0.01$ [S5].
   * Hardware: NVIDIA A100 GPU [S5].
2. **Fine Stage**:
   * Duration: 1,000 epochs [S5].
   * Learning Rate: $5 \times 10^{-4}$ [S5].
   * Rendering Threshold: $\tau_t = 0.01$ [S5].
   * Pruning: Prune voxels after the coarse stage and after the fine stage [S5].

## Subtopics

### [Hierarchical Spherical Harmonics Optimization](5444-hierarchical-spherical-harmonics-optimization.md)
Hierarchical Spherical Harmonics (SH) Optimization is a training schedule strategy that iteratively optimizes the scene representation by activating SH bands sequentially from a designated start band up to a target maximum band. It addresses the problem of optimizing high-frequency appearance details in radiance fields by decoupling the optimization of different frequency components, allowing the model to converge on coarse geometry and color before refining fine details. Unlike [Coarse-to-Fine Model Initialization](6793-coarse-to-fine-model-initialization.md), which adjusts the spatial resolution or density of the scene representation, this method specifically targets the frequency domain of the radiance field's color representation.

### [Coarse-to-Fine Model Initialization](6793-coarse-to-fine-model-initialization.md)
Coarse-to-Fine Model Initialization is a training protocol that initializes a high-resolution neural radiance field (or deformable voxel grid) using the optimized parameters from a lower-resolution counterpart. It shortens training time and improves final performance by establishing a coherent global structure before fitting high-frequency features. It differs from standard full-resolution training by deferring the fitting of fine features until the global geometry is established, and differs from simple two-stage pipelines by potentially using continuous or multi-stage resolution scaling rather than a single abrupt switch.

### [NeuTex Training Schedule](22533-neutex-training-schedule.md)
The NeuTex Training Schedule is a multi-stage optimization procedure for training the NeuTex neural texture mapping model. It sets itself apart from standard training loops by initially optimizing geometry and mapping networks with a Chamfer loss alongside a rendering loss, then switching to a full loss function, and finally fine-tuning only the texture network while freezing the others to refine texture details. It differs from sibling methods like [Hierarchical Spherical Harmonics Optimization](5444-hierarchical-spherical-harmonics-optimization.md) and [Coarse-to-Fine Model Initialization](6793-coarse-to-fine-model-initialization.md) by explicitly decoupling the geometric initialization phase from the final texture synthesis phase.

### Staggered KNN Training Schedule
A training schedule that uses a sequence of increasing KNN query radii $r_i$ approaching a target radius $r$ to improve convergence time [S6]. Early stages use small radii for quick adaptation; later stages use larger radii for detail refinement [S6]. During training, determine the current step's sampling radius from the sequence. Query KNN with this radius. If radius is small, $k < K$ samples are returned; as radius increases, $k$ approaches $K$ [S6]. The loss function is Relative Mean Square Error (rMSE) applied to each set of outputs individually [S6]. Typical training duration is 2000 to 3000 steps [S6]. Optimizer: Adam with $\beta_1 = 0.9$, $\beta_2 = 0.99$, no L2 regularization [S6]. Learning rate: $9 \times 10^{-4}$ with exponential decay of 0.92 starting at 70% of total steps, triggering every subsequent 25 steps [S6]. Table 1 example schedule for 1M photons: 0–36% steps radius 25, 37–63% radius 50, 64–90% radius 50, 91–100% radius 0 (target) [S6]. Staggered training provides approximately 2–3× improvement in training speed compared to naïve training using the target radius directly [S6].

### Temporal Sensitivity Sampling
TSS is a technique to suppress floaters (unstable Gaussians) and improve temporal coherence by perturbing timestamps during sensitivity estimation [S7, unofficial]. During sensitivity estimation, perturb the input timestamp $t$ to the deformation field $\mathcal{D}$ by adding noise scaled by $\beta\Delta t(1 - i/\tau)$ [S7, unofficial]. The formula is $\mathcal{D}(\mu, r, s, t + \mathcal{N}(0,1)\beta\Delta t(1 - i/\tau))$, where $\mathcal{D}$ is the deformation network, $t$ is the current timestep, $\mathcal{N}(0,1)$ is standard normal noise, $\beta$ is a noise scaling factor, $\Delta t$ is the timestep interval, $i$ is the current training iteration, and $\tau$ is the total number of training iterations [S7, unofficial]. Floaters are unstable Gaussians that appear static in observed views but drift at unseen timestamps; TSS addresses this by revealing them early in training via timestamp jittering [S7, unofficial].

### Update Schedule for Proposal Networks
A schedule function that clips the update frequency of proposal networks based on the training step, ensuring updates happen at least once every `proposal_update_every` steps after a warmup period [S9, unofficial]. Interpolate the update frequency linearly from 0 to `proposal_update_every` over the range [0, `proposal_warmup`] [S9, unofficial]. The update frequency is calculated as:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def get_proposal_update_frequency(step: int, proposal_warmup: int, proposal_update_every: int) -> int:
    """
    Interpolates the update frequency linearly from 0 to proposal_update_every 
    over the range [0, proposal_warmup], then caps it at proposal_update_every.
    """
    if step >= proposal_warmup:
        return proposal_update_every
    progress = step / proposal_warmup
    return max(1, int(progress * proposal_update_every))
```
Where `step` is the current training step, `proposal_warmup` is the number of initial steps during which proposal networks are not updated, and `proposal_update_every` is the maximum frequency (in steps) at which proposal networks are updated [S9, unofficial].

### Coarse-to-Fine 3D Schedule
A training schedule that controls the kernel parameter ($\sigma$) of the Gaussian kernel applied to the 3D radiance field, exponentially reducing it to 0 to stabilize optimization [S10, unofficial]. Exponentially reduce the kernel parameter $\sigma$ to 0 over 10k iterations [S10, unofficial].

### Progressive Image Acquisition Schedule
Initialize training with 3 images [S11, unofficial]. Add $K$ images at each acquisition step until reaching 15 total images [S11, unofficial]. Each stage uses 300 training iterations, totaling 15,000 iterations [S11, unofficial]. For MipNeRF 360 (Garden) variant: initialize with 2 images, add 3 images per step until 11 total, 300 iterations per stage, 78,000 total iterations [S11, unofficial].

### TexGS-VolVis Training Configuration
Render 162 multi-view images using icosphere sampling to optimize TexGS-VolVis [S12]. Learning rate for additional shading attributes and `cpal`: 0.01 [S12]. Learning rate for texture attribute: 0.025 [S12]. Learning rate for other attributes: Same as 2DGS [S12]. Optimizer: Adam [S12]. Hardware: NVIDIA RTX4090 GPU [S12]. Multi-view image resolution for text-driven NPSE: 512x512 [S12].

### MetaSDF Training Configuration
At test-time, each model reconstructs each mesh twice because context points are randomly sampled during mesh reconstruction, causing variation between runs [S13, unofficial]. The better reconstruction is selected from the two runs for computing chamfer distance across the test set [S13, unofficial]. This evaluation procedure (two runs per mesh, selecting the best) is conducted once for each model [S13, unofficial]. The composite loss function uses a learning rate decayed by a factor of 0.5 after 350 steps [S13, unofficial]. Zero-level set MetaSDF and all other models use L1 loss for 2000 epochs, with learning rate decayed by a factor of 0.5 every 500 steps [S13, unofficial]. All models use a batch size of 64 scenes [S13, unofficial]. The complexity of the proposed Meta-Learning approach is $O(nm)$, where $n$ is the number of query points and $m$ is the number of inner gradient descent steps [S13, unofficial]. DeepSDF and PointNet Encoders train to 2000 epochs in approximately 4 days on dual NVIDIA RTX 8000 GPUs [S13, unofficial]. MetaSDF trains to 2000 epochs in approximately 6 days on dual NVIDIA RTX 8000 GPUs [S13, unofficial].

### Evaluation Setup & Metrics
A standardized benchmark protocol for testing differentiable rendering optimization across geometric and non-geometric parameters [S8]. Collect 8 scenes (Kitty, Buddha, Cube, Ginger, Box, Teapot, Stone, Joint) with varying parameters (translation, rotation, vertex position, camera pose, material, environment light, textures) [S8]. For Kitty, Buddha, Cube, Box, Teapot: generate 10 random initial parameter groups [S8]. For Ginger, Stone, Joint: manually provide 1 initial group to avoid self-intersection or meaningless configurations [S8]. Rendering resolution: 128×128 for evaluation, 256×256 for furniture/face applications, 128×128 for pose fitting [S8]. Optimization iterations: 1000 per run [S8]. 3D metric: MAE (Mean Absolute Error) between vertices of optimized and target meshes [S8]. 2D metrics: PSNR, SSIM, RMSE, and perceptual score LPIPS [S8].

## Operating characteristics
*   **Time Complexity**: Varies by method. Staggered KNN provides approximately 2–3× improvement in training speed compared to naïve training using the target radius directly [S6]. MetaSDF training takes approximately 6 days on dual NVIDIA RTX 8000 GPUs for 2,000 epochs [S13, unofficial].
*   **Memory Complexity**: NeRFLight peak memory usage is approximately 40 GB on an NVIDIA A100 GPU [S5].
*   **Scaling**: Total epochs for ESVR are scaled with volume size: 2,800 for small-medium, 1,600 for large, 800 for extremely large volumes [S2, unofficial].
*   **Strengths**: Controlling the kernel parameter $\sigma$ of the Gaussian kernel helps joint camera pose optimization and radiance field reconstruction [S10, unofficial]. Staggered KNN reduces training time by avoiding expensive large-radius queries in early stages [S6]. TSS suppresses floaters and improves temporal coherence [S7, unofficial].
*   **Limitations**: VGG-loss is slow to evaluate, increasing training times compared to MSE loss [S3]. Randomly initialized parameters may lead to meaningless configurations (e.g., self-intersection) in some scenes [S8].
*   **When to Use**: Not given in the sources.

## Background
*   **NeuS2**: Fast Learning of Neural Implicit Surfaces for Multi-view Reconstruction [S1].
*   **ESVR**: 3D Ellipsoid-based Sparse Volume Rendering via Structure-aware Primitive Learning and Per-primitive Ray Sampling [S2, unofficial].
*   **TRIPS**: Trilinear Point Splatting for Real‐Time Radiance Field Rendering [S3].
*   **3DSS**: 3D Surface Splatting for Inverse Rendering [S4, unofficial].
*   **NeRFLight**: Fast and Light Neural Radiance Fields using a Shared Feature Grid [S5].
*   **Photon Field Networks**: Photon Field Networks for Dynamic Real-Time Volumetric Global Illumination [S6].
*   **SpeeDe3DGS**: Speedy Deformable 3D Gaussian Splatting with Temporal Pruning and Motion Grouping [S7, unofficial].
*   **Differentiable Rendering Using RGBXY Derivatives and Optimal Transport** [S8].
*   **Improving Robustness for Joint Optimization of Camera Poses and Decomposed Low-Rank Tensorial Radiance Fields** [S10, unofficial].
*   **LiTe-GS**: Oracle-Efficient Next Best View Selection for 3D Gaussian Splatting [S11, unofficial].
*   **TexGS-VolVis**: Expressive Scene Editing for Volume Visualization via Textured Gaussian Splatting [S12].
*   **MetaSDF**: Meta-learning Signed Distance Functions [S13, unofficial].

## Sources
[S1] NeuS2: Fast Learning of Neural Implicit Surfaces for Multi-view Reconstruction, https://doi.org/10.1109/iccv51070.2023.00305, fetched 2026-10-26
[S2] ESVR: 3D Ellipsoid-based Sparse Volume Rendering via Structure-aware Primitive Learning and Per-primitive Ray Sampling, https://arxiv.org/abs/2608.05564v1, fetched 2026-10-26 (unofficial)
[S3] TRIPS: Trilinear Point Splatting for Real‐Time Radiance Field Rendering, https://doi.org/10.1111/cgf.15012, fetched 2026-10-27
[S4] 3DSS: 3D Surface Splatting for Inverse Rendering, https://doi.org/10.48550/arxiv.2605.05876, fetched 2026-10-26 (unofficial)
[S5] NeRFLight: Fast and Light Neural Radiance Fields using a Shared Feature Grid, https://www.iri.upc.edu/files/scidoc/2861-NeRFLight%3A-Fast-and-Light-Neural-Radiance-Fields-using-a-Shared-Feature-Grid.pdf, fetched 2026-10-27
[S6] Photon Field Networks for Dynamic Real-Time Volumetric Global Illumination, https://doi.org/10.1109/tvcg.2023.3327107, fetched 2026-10-26
[S7] SpeeDe3DGS: Speedy Deformable 3D Gaussian Splatting with Temporal Pruning and Motion Grouping, https://speede3dgs.github.io/, fetched 2026-10-29 (unofficial)
[S8] Differentiable Rendering Using RGBXY Derivatives and Optimal Transport, https://doi.org/10.1145/3550454.3555479, fetched 2026-10-27
[S9] barbararoessle/ganerf, https://github.com/barbararoessle/ganerf, fetched 2026-10-27 (unofficial)
[S10] Improving Robustness for Joint Optimization of Camera Poses and Decomposed Low-Rank Tensorial Radiance Fields, https://doi.org/10.48550/arxiv.2402.13252, fetched 2026-10-26 (unofficial)
[S11] LiTe-GS: Oracle-Efficient Next Best View Selection for 3D Gaussian Splatting, https://arxiv.org/abs/2609.30393, fetched 2026-10-29 (unofficial)
[S12] TexGS-VolVis: Expressive Scene Editing for Volume Visualization via Textured Gaussian Splatting., https://doi.org/10.1109/tvcg.2025.3634643, fetched 2026-10-30
[S13] MetaSDF: Meta-learning Signed Distance Functions, https://doi.org/10.48550/arxiv.2006.09662, fetched 2026-10-26 (unofficial)
