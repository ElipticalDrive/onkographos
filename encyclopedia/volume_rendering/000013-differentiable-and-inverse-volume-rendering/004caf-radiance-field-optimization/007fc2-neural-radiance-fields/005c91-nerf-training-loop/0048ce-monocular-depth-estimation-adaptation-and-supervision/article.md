# Monocular Depth Estimation Adaptation and Supervision
## Overview
This family of methods integrates pre-trained monocular depth estimation (MDE) networks into neural rendering optimization loops to resolve geometric ambiguities in sparse-view or few-shot settings [S1, S2, unofficial]. Unlike standard photometric supervision, these methods use MDE outputs as supervisory signals or sampling guides to enforce metric depth consistency and mitigate the ill-posed nature of single-image depth prediction [S1, unofficial].

## Shared principles
All methods in this family share the following mechanism:
1. **MDE Prior Extraction:** A pre-trained monocular depth estimation network $G_\phi$ is applied to RGB images (either input views or rendered novel views) to produce a relative depth map $D^*$ [S1, S3, unofficial].
2. **Scale and Shift Alignment:** Since MDE outputs are relative and lack absolute scale, they must be aligned with the metric depth $\bar{D}$ rendered from the neural field [S1, S2, S3, unofficial]. This is typically done via a linear transformation $w \cdot D^* + q$, where $w$ (scale) and $q$ (shift) are computed using least-squares optimization on a subset of pixels (e.g., per patch or per image) [S1, S3, unofficial].
3. **Depth Consistency Loss:** A loss term $L_{depth}$ is added to the total training loss, measuring the discrepancy between the aligned MDE depth and the neural field-rendered depth [S1, S3, unofficial].
4. **Stop-Gradient:** To prevent gradients from flowing back into the frozen (or separately adapted) MDE network during the alignment calculation, a stop-gradient operator $\text{sg}(\cdot)$ is applied to the MDE depth or the alignment parameters [S1, S3, unofficial].

## Subtopics

### [NerfingMVS](9518-nerfingmvs.md)
NerfingMVS improves indoor NeRF geometry by integrating learning-based monocular depth priors into the optimization loop. It addresses the shape-radiance ambiguity by steering volumetric sampling with scene-specific depth estimates derived from a fine-tuned monocular depth network. Unlike standard NeRF which samples uniformly or stratified along rays, NerfingMVS clamps ray bounds and guides sampling positions using these priors, effectively merging conventional sparse reconstruction with deep learning priors to eliminate the need for accurate pixel matching across views.

### [Depth-Guided NeRF Training via Earth Mover’s Distance](11911-depth-guided-nerf-training-via-earth-mover-s-distance.md)
This method improves geometric accuracy in sparse views by supervising the distribution of ray termination distances using Earth Mover’s Distance (EMD) against a monocular depth prior, rather than enforcing direct pixel-wise depth matching. It distinguishes itself from siblings like [DäRF](12331-d-rf.md) and [SCADE](12330-monocular-depth-regularization-on-seen-views.md) by treating the depth prior as a probabilistic guide rather than a hard constraint, utilizing uncertainty maps derived from diffusion models to selectively weight the supervision. This approach prevents the propagation of prior inaccuracies and avoids the collapse of multimodal ray termination distributions.

### [Depth Completion Network NeRF](12001-depth-completion-network-nerf.md)
Depth Completion Network NeRF recovers a dense depth map from sparse LiDAR measurements by using an image-guided depth completion network to generate supervisory signals for NeRF training. It differs from sibling methods that rely on monocular depth estimation (MDE) priors by utilizing explicit LiDAR data, which avoids the accuracy compromise of camera-based methods, albeit at the cost of requiring cumbersome LiDAR hardware.

### [Monocular Depth Regularization on Seen Views](12330-monocular-depth-regularization-on-seen-views.md)
This method applies a depth consistency loss to input (seen) views by aligning pseudo-depth maps from a pre-trained Monocular Depth Estimation (MDE) network with the metric depth rendered from a Neural Radiance Field (NeRF). It distinguishes itself from global alignment techniques by computing scale and shift parameters locally for image patches, thereby preventing dominant objects from skewing the depth statistics and improving robustness to local depth discontinuities. It builds on the shared principles of [Monocular Depth Estimation Adaptation and Supervision](12353-monocular-depth-estimation-adaptation-and-supervision.md).

### [DäRF](12331-d-rf.md)
DäRF is a framework for robust few-shot NeRF reconstruction that combines NeRF with monocular depth estimation (MDE) through online complementary training. It adapts the MDE network to NeRF's absolute scaling and multiview consistency while using MDE's geometry prior to regularize NeRF. Unlike SCADE [50], which applies pretrained MDE only to seen views and uses probabilistic modeling for uncertainty, DäRF jointly optimizes NeRF and MDE at a specific scene and distills the monocular depth prior to NeRF at both seen and unseen views.

### [NeRF-guided MDE Adaptation](12333-nerf-guided-mde-adaptation.md)
NeRF-guided MDE Adaptation is a method that adapts a pre-trained Monocular Depth Estimation (MDE) network to the specific absolute geometry of a scene using a Neural Radiance Field (NeRF) as a geometric prior. It solves the ambiguity inherent in monocular depth estimation, such as the inability to distinguish surface convexity/concavity or determine the orientation of flat surfaces, by leveraging the multi-view consistency and absolute scale provided by the NeRF. Unlike methods that only use MDE as a static regularizer, this approach actively fine-tunes the MDE network parameters to align with the rendered NeRF geometry, creating a mutual reinforcement loop where the MDE provides geometric priors to the NeRF and the NeRF provides absolute depth cues to the MDE.

### [Model Variants](13153-model-variants.md)
This family defines three specific configurations for the Forward Warping Depth (FWD) framework, distinguished by their depth supervision strategy and the training state of the Monocular Depth Estimation (MDE) module. They address the problem of how to integrate depth priors into the NeRF optimization loop when varying levels of ground-truth depth availability exist. FWD-U represents a fully unsupervised baseline where the MDE network is randomly initialized and trained end-to-end with the renderer. FWD utilizes a pre-trained MVS module that is fine-tuned during training. FWD-D bypasses the MVS module entirely, using sensor depths as direct inputs.

### [Weighted Disparity Alignment](13957-weighted-disparity-alignment.md)
Weighted Disparity Alignment is a method for supervising the geometry of a Neural Radiance Field (NeRF) in masked regions using a monocular depth estimator (MDE). It solves the problem of aligning uncalibrated, relative MDE outputs with the metric depth rendered by the NeRF, specifically addressing the need for tight alignment around mask boundaries where geometry is under-fitted. It sets itself apart from standard affine alignment by introducing spatially varying alignment parameters (tilts) and weighting pixels by their proximity to the mask center-of-mass to prioritize boundary accuracy.

### [ShadowNeuS](14132-shadowneus.md)
ShadowNeuS reconstructs a neural Signed Distance Field (SDF) of a scene from single-view images under multiple lighting conditions by supervising shadow rays rather than standard camera rays. It solves the problem that NeRF does not model rays from the scene to the light source, missing shadow information which contains geometry cues via light visibility. Unlike NeRF which uses multi-view cameras as ray sensors, this method uses a single-view camera and shadow rays to provide supervision, making it applicable to real capture setups with limited views. It differs from concurrent works by proposing fully differentiable shadow ray supervision that optimizes both the shadow ray samples and the surface point, whereas other methods compute shadows at non-differentiable surface points located by root finding.

### [NeRF-Supervision](14729-nerf-supervision.md)
NeRF-Supervision is an RGB-only, self-supervised pipeline that leverages an optimized Neural Radiance Field (NeRF) to automatically generate dense correspondence datasets for training object-centric visual descriptors. Unlike traditional methods that rely on RGB-D sensors or Multi-View Stereo (MVS), it handles reflective and thin objects by using the NeRF's density field to sample correspondences probabilistically, reformulating the problem via a "distribution-of-depths" formulation rather than relying on a single deterministic depth map.

### [Depth Alignment for Monocular Cues](16559-depth-alignment-for-monocular-cues.md)
Depth Alignment for Monocular Cues aligns relative monocular depth estimates with metric depth rendered from a neural radiance field (NeRF) or signed distance function (SDF) by solving for scale and shift parameters per mini-batch via least-squares optimization.

### [GAINS Stage I: Shape Estimation](17163-gains-stage-i-shape-estimation.md)
GAINS Stage I is the geometry optimization phase of the GAINS pipeline, designed to reconstruct robust 3D shape from a sparse set of input RGB images using 2D Gaussian Splatting (2DGS). It solves the problem of overfitting to captured viewpoints and generating novel-view artifacts common in standard 2DGS when input views are limited (e.g., 4–16 views). It distinguishes itself from sibling methods by combining standard re-rendering losses with specific learning-based priors: monocular depth/normal consistency, local depth ranking, and Score Distillation Sampling (SDS) from a latent diffusion model, applied sequentially to stabilize geometry before material estimation.

### [Monocular Depth Cues](19570-monocular-depth-cues.md)
Monocular Depth Cues extract relative geometric priors (depth and surface normals) from input RGB images using pretrained monocular depth estimators (MDE) to regularize neural implicit surface reconstruction. Unlike learned depth completion or multi-view stereo methods, this approach relies entirely on single-image priors without requiring multi-view consistency during cue generation, making it applicable to sparse-view or single-view scenarios. It sets itself apart by providing complementary local (normal) and semi-local (depth) constraints that guide the optimization of implicit fields, particularly in textureless or ambiguous regions.

#### Monocular Depth Regularization on Unseen Views
- **Definition:** A loss function that supervises NeRF geometry at unseen/novel viewpoints by aligning NeRF-rendered depth with monocular depth estimated from the rendered novel view image [S1, unofficial].
- **Step:** For each unseen view $l$ in the set of unseen views $U$: 1. Sample a patch of the novel viewpoint [S1, unofficial]. 2. Render color $\bar{I}_l$ and depth $\bar{D}_l$ from NeRF [S1, unofficial]. 3. Extract monocular depth $\bar{D}^*_l = G_\phi(\bar{I}_l)$ from the rendered color image [S1, unofficial]. 4. Compute scale $w_l$ and shift $q_l$ via least squares between $\bar{D}^*_l$ and $\bar{D}_l$ [S1, unofficial]. 5. Calculate loss $L_{unseen}$ [S1, unofficial].
- **Parameter:** $U$: Set of unseen view images. $P$: Randomly sampled patch of pixels [S1, unofficial].
- **Pitfall:** Monocular depth from noisy NeRF rendering may be affected by fine-grained artifacts. The MDE model's strong geometric prior is robust against these artifacts, filtering them out [S1, unofficial].
- **Comparison:** Unlike previous methods [14, 41, 61, 50] that only impose priors on input viewpoints (limited by self-occlusion/sparsity), this method applies priors to arbitrary viewpoints, reaching every location [S1, unofficial].

#### MDE Adaptation Loss
- **Definition:** A composite loss function for adapting a monocular depth estimator to predict scene-specific absolute geometry by enforcing multi-view consistency and local patch-wise scale-shift fitting [S1, unofficial].
- **Step:** Compute the first addend term (scale-shift loss) to force the MDE to adapt towards multiview consistency, reducing its ill-posed nature and aligning its initial global depth prediction with the absolute geometry captured by NeRF [S1, unofficial]. Compute the second addend term (L1 loss with patch-wise scale-shift fitting) to aid the modeling of fine, detailed, local geometry that the model struggles to capture without local fitting [S1, unofficial]. Optimize the MDE network by minimizing the sum of both terms simultaneously; using only one term performs worse on all metrics than using both in conjunction [S1, unofficial].
- **Parameter:** Scale-shift loss weight: Balances global alignment with NeRF geometry; value not specified in this section but required for optimization [S1, unofficial]. L1 loss weight: Balances local geometric detail preservation via patch-wise fitting; value not specified in this section but required for optimization [S1, unofficial].

#### Depth-free VBGS
- **Definition:** An ablation of VBGS that does not require ground truth depth information, instead using a pretrained neural network to estimate metric depth [S2, unofficial].
- **Step:** Calibrate the depth estimation network using ten ground truth depth frames by estimating scale using linear regression without intercept [S2, unofficial].
- **Parameter:** The depth estimation network used is Depth-Anything-V2-Large [Yang et al., 2024a], trained on the Hypersim dataset [Roberts et al., 2021] [S2, unofficial]. For the Replica dataset 'Room 0', the output of the depth network is scaled by a factor of 0.7 [S2, unofficial].
- **Pitfall:** Inaccuracies in predicted depth result in larger representations of objects (e.g., chairs covered by flowers) [S2, unofficial].

#### Monocular Depth Estimation
- **Step:** Check for torch/transformers availability. If available, lazily load Depth-Anything-V2 model (Base or Small) on MPS/CUDA/CPU [S3, unofficial]. If unavailable or load fails, use luminance + local-contrast heuristic [S3, unofficial].
- **Parameter:** Default model: `depth-anything/Depth-Anything-V2-Base-hf`. Override via `FOURD_DEPTH_MODEL` env var [S3, unofficial]. Fallback: `depth-anything/Depth-Anything-V2-Small-hf`. Output range: [0, 1] where 1 = near, 0 = far [S3, unofficial].

## Background
The integration of monocular depth priors into neural rendering optimization emerged to address the ill-posed nature of monocular depth estimation, self-occlusions, and the sparsity of known views in few-shot settings [S1, unofficial]. Early adaptations demonstrated that fine-tuning monocular depth networks on sparse SfM points could guide NeRF sampling and resolve geometric ambiguities [S1, unofficial]. Subsequent methods introduced joint optimization and patch-wise scale-shift fitting to prevent error propagation from inaccurate priors and enforce multi-view consistency [S1, unofficial]. The technique has since expanded to depth-free variants that calibrate pretrained networks using limited ground truth frames, and to inference pipelines that automatically select between pretrained transformer models and lightweight heuristics based on available dependencies [S2, S3, unofficial]. It is widely used in few-shot NeRF, indoor reconstruction, and applications requiring metric scale from single or sparse views [S1, S2, unofficial].

## Sources
[S1] DaRF: Boosting Radiance Fields from Sparse Inputs with Monocular Depth Adaptation, https://doi.org/10.48550/arxiv.2305.19201, fetched 2026-10-29 (unofficial)
[S2] Variational Bayes Gaussian Splatting, https://arxiv.org/abs/2410.03592v2, fetched 2026-10-26 (unofficial)
[S3] devarshh/volumetric-video-4dgs, https://github.com/devarshh/volumetric-video-4dgs, fetched 2026-10-26 (unofficial)
