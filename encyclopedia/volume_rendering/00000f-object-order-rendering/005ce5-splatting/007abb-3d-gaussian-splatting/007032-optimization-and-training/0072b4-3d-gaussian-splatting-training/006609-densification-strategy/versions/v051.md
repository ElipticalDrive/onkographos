# Densification Strategy

Also called: Adaptive Density Control, ADC, Density Control

## Overview
Densification Strategy is the mechanism in 3D Gaussian Splatting (3DGS) training that dynamically adjusts the number and spatial distribution of Gaussian primitives to match scene complexity [S1, 16882-3d-gaussian-splatting-optimization-heuristics.md]. It solves the problem of fixed primitive counts by automatically increasing density in under-reconstructed regions (via splitting or cloning) and removing redundant or irrelevant primitives (via pruning) [16882-3d-gaussian-splatting-optimization-heuristics.md]. Unlike methods that rely on static initialization or global constraints, it uses per-Gaussian metrics—typically positional gradient magnitudes and opacity—to guide local topology changes within the differentiable rendering loop [16882-3d-gaussian-splatting-optimization-heuristics.md].

## Shared principles
The core mechanism involves periodic evaluation of Gaussian primitives based on accumulated gradients and opacity values to trigger structural modifications [16882-3d-gaussian-splatting-optimization-heuristics.md].

1.  **Gradient Accumulation:** During the differentiable rendering forward and backward passes, the magnitude of the positional gradient $|\nabla_{\mathbf{p}} L_k|$ is accumulated for each Gaussian $g_k$ over a densification interval [16882-3d-gaussian-splatting-optimization-heuristics.md]. This gradient indicates how much the Gaussian's position contributes to the loss; high gradients suggest the Gaussian is struggling to minimize error, often due to insufficient coverage [16882-3d-gaussian-splatting-optimization-heuristics.md].
2.  **Opacity Management:** Opacity $\alpha_k$ (or transparency $1-\alpha_k$) is monitored to identify redundant primitives. Low opacity indicates a Gaussian contributes negligibly to the alpha-compositing process [12354-pruning-and-sparsification.md]. Periodic alpha resets (setting transparency to zero) force the optimizer to re-evaluate which Gaussians matter, allowing pruning to remove irrelevant primitives that were previously kept due to non-zero alpha [16882-3d-gaussian-splatting-optimization-heuristics.md].
3.  **Pruning:** Gaussians are removed if their opacity falls below a threshold $\epsilon_{transparency}$ (e.g., 0.005) or if their size exceeds a threshold $\epsilon_{size}$ (indicating they are too large to represent fine geometry) [16882-3d-gaussian-splatting-optimization-heuristics.md]. Buffer compaction or flag-based marking is required to maintain contiguous memory access for the rasterizer after removal [12354-pruning-and-sparsification.md].
4.  **Densification (Cloning and Splitting):** Gaussians with high positional gradients are densified [16882-3d-gaussian-splatting-optimization-heuristics.md].
    *   **Cloning:** If a Gaussian's scale is small (below a threshold), it is cloned along its positional gradient direction to add another Gaussian in the under-reconstructed area [16882-3d-gaussian-splatting-optimization-heuristics.md].
    *   **Splitting:** If a Gaussian's scale is large (above a threshold), it is split into two smaller Gaussians to capture finer details [16882-3d-gaussian-splatting-optimization-heuristics.md]. The new Gaussians inherit parameters from the parent but with adjusted scales and positions [16882-3d-gaussian-splatting-optimization-heuristics.md].

## Subtopics

### [GroupFlow](6351-groupflow.md)
GroupFlow is a motion compression technique for dynamic 3D Gaussian Splatting that replaces per-Gaussian neural deformation fields with shared SE(3) transformations for groups of Gaussians. It solves the computational bottleneck of evaluating individual deformation networks for every primitive at every timestep, accelerating rendering by up to 13.71× and reducing training time by 2.53× while maintaining high-quality temporal coherence. Unlike methods that retain per-Gaussian neural fields or use global rigid transforms, GroupFlow captures locally coherent motion by clustering Gaussians based on trajectory similarity and fitting a distinct rigid-body trajectory to each cluster.

### [3DGS-MCMC](7852-3dgs-mcmc.md)
3DGS-MCMC replaces the heuristic-based densification of standard 3D Gaussian Splatting with a probabilistic Markov Chain Monte Carlo (MCMC) framework. It treats the Gaussian cloud as samples from an underlying probability distribution, using MCMC sampling to guide the spawning and pruning of primitives based on rendering error and opacity. Unlike standard methods that rely on noisy positional gradient magnitudes for splitting and cloning, this approach offers precise control over the total number of Gaussians and is less sensitive to initialization quality. It yields more efficient, artifact-free clouds by exploring regions with unknown gradients and captures high-frequency details more effectively than the original heuristic approach.

### [VS-Splat Voxel Selection](9132-vs-splat-voxel-selection.md)
VS-Splat is a learnable voxel selection mechanism that predicts confidence scores via Gumbel-Sigmoid to refine opacity values, enabling the model to select object-centric voxels while suppressing background noise. It distinguishes itself from static opacity-based thresholding (OBT) by using differentiable stochastic selection, which yields approximately 15% fewer voxels while outperforming OBT across all rendering metrics.

### [Locality-preserving Densification](9585-locality-preserving-densification.md)
Locality-preserving densification addresses the memory access throttling that occurs during 3D Gaussian Splatting training when new primitives are appended to parameter buffers, causing spatially proximate Gaussians to be stored far apart in memory. By reordering Gaussians based on their 3D spatial proximity using Z-ordering (Morton order), it ensures that neighboring Gaussians in space are also close in memory, thereby improving memory access coalescing and reducing warp divergence. It is distinct from sibling methods that focus on geometric refinement or multi-view consistency, as it specifically targets the hardware-level efficiency of the rendering and optimization pipeline.

### [Progressive and Multi-stage Training](9966-progressive-and-multi-stage-training.md)
Progressive and Multi-stage Training refers to a family of optimization strategies that decompose the training process into distinct phases or stages, rather than relying on a single monolithic optimization pass [G]. It addresses issues such as unstable convergence, poor initialization from sparse priors, and the difficulty of jointly optimizing conflicting objectives by decoupling them temporally [G]. Unlike single-stage approaches, these methods separate initialization, refinement, and constraint enforcement to allow the representation to adapt progressively to scene complexity [G].

### [Hyperparameter Settings](11076-hyperparameter-settings.md)
Hyperparameter Settings configure the numerical values for the optimization algorithm, per-attribute learning rates, and regularization weights used during the differentiable rendering training loop of 3D Gaussian Splatting (3DGS). This configuration stabilizes training by balancing reconstruction fidelity against geometric and photometric stability, preventing gradient overflow and opacity collapse. It operates within the same training loop as [Densification Strategy](6234-densification-strategy.md) but focuses on parameter update magnitudes rather than cloud topology [G].

### [Adaptive Gaussian Refinement](11448-adaptive-gaussian-refinement.md)
Adaptive Gaussian Refinement is a technique that dynamically adjusts Gaussian parameters using neural network-predicted residuals to improve the modeling of complex non-rigid deformations and time-varying appearance in dynamic scenes. It addresses the limitation of static covariance matrices in standard 3D Gaussian Splatting, which cannot adequately represent motion-induced shape changes or non-rigid deformations. By injecting learned residual corrections into the spatial, temporal, and directional parameters before rendering, it enables accurate representation of dynamic behaviors while preserving real-time rendering efficiency.

### [Hybrid and Diffusion Representations](11473-hybrid-and-diffusion-representations.md)
This family encompasses methods that generate 3D Gaussian Splatting (3DGS) representations using learned priors rather than iterative optimization from scratch. It solves the problem of single-view or text-conditioned 3D reconstruction, where traditional densification strategies fail due to lack of multi-view constraints or initial geometry. It sets itself apart from sibling methods like [GroupFlow](6351-groupflow.md) or [3DGS-MCMC](7852-3dgs-mcmc.md) by replacing the stochastic search or flow-based matching with either deterministic feed-forward decoding of hybrid structures (e.g., Triplanes) or probabilistic diffusion processes over structured latent volumes (e.g., GaussianCube).

### [Termination entropy criterion](12065-termination-entropy-criterion.md)
The termination entropy criterion is a metric used in active 3D reconstruction to calculate information gain and determine when a scene representation is sufficiently modeled. It serves as a stopping condition for viewpoint selection, allowing agents to explore diverse viewpoints and build better 3D models with a limited number of observations.

### [Pruning and Sparsification](12354-pruning-and-sparsification.md)
Pruning and Sparsification methods reduce the number of 3D Gaussian primitives in a trained model to improve rendering speed, reduce memory footprint, and eliminate redundant or noisy artifacts (floaters). Unlike [Adaptive Density Control](9188-adaptive-density-control.md), which dynamically adds and removes primitives during training based on gradient magnitude, pruning methods often focus on removing primitives that contribute negligibly to the final image, either through heuristic thresholds (opacity, significance) or principled uncertainty metrics (Fisher Information) [9676-significance-aware-pruning.md][9680-principled-uncertainty-pruning.md].

### [Texel Size Adaptation and Primitive Management](12592-texel-size-adaptation-and-primitive-management.md)
Texel Size Adaptation and Primitive Management is a content-aware optimization routine that dynamically adjusts the resolution of per-primitive texture maps and the number of 3D Gaussian primitives during training. It solves the problem of balancing model capacity against appearance quality by allocating texels and primitives only where necessary, preventing overfitting and managing memory usage. Unlike static texture allocation, this method uses quantile-based error thresholds to trigger splitting, upscaling, or downscaling operations periodically, ensuring that high-frequency details are captured without wasting resources on smooth regions.

### [Momentum Consistency-Guided Densification](14457-momentum-consistency-guided-densification.md)
Momentum Consistency-Guided Densification is a strategy for 3D Gaussian Splatting that uses kinematic phase-space trajectories (momentum) to guide primitive growth, aiming to overcome floating artifacts in non-manifold regions caused by single-step gradient snapshots. It sets itself apart from standard gradient-based densification by evaluating the consistency between current gradients and historical motion trends, rather than relying solely on instantaneous gradient magnitude. This method builds on [Densification Strategy](6234-densification-strategy.md) by introducing a momentum-based stability metric to filter out noisy updates.

### [GSGEN Appearance Refinement](15753-gsgen-appearance-refinement.md)
GSGEN Appearance Refinement is an iterative optimization stage designed to improve fine-grained visual details in 3D Gaussian Splatting models while preserving the fundamental geometric structure established during prior geometry optimization. It distinguishes itself from sibling methods like [Adaptive Gaussian Refinement](11448-adaptive-gaussian-refinement.md) by explicitly combining a compactness-based densification strategy with a geometry-consistency penalty, addressing the "Janus problem" and overfitting to sparse views common in text-to-3D generation.

### [Multi-view Consistency and Scoring](15793-multi-view-consistency-and-scoring.md)
This family of methods replaces single-view gradient-based densification criteria with multi-view consistency metrics to mitigate excessive Gaussian production and overfitting [G]. Unlike standard methods that rely on positional gradients from a single view, these approaches accumulate photometric errors or alpha-weighted discrepancies across multiple sampled viewpoints to guide densification and pruning [G]. This ensures a more compact representation by accurately pruning redundant primitives while focusing densification only on regions with high multi-view reconstruction error [G].

### [Guided Sampling](16326-guided-sampling.md)
Guided Sampling is a densification strategy for 3D Gaussian Splatting that alleviates blurring artifacts in regions insufficiently covered by the initial sparse point cloud, such as distant backgrounds or dynamic elements like flames. It distinguishes itself from sibling methods like [GroupFlow](6351-groupflow.md) and [3DGS-MCMC](7852-3dgs-mcmc.md) by explicitly using depth ranges to spawn new Gaussians, rather than relying solely on gradient magnitude or opacity thresholds, thereby ensuring primitives are placed in geometrically plausible locations.

### [3D Gaussian Splatting Optimization Heuristics](16882-3d-gaussian-splatting-optimization-heuristics.md)
This method defines the adaptive densification and pruning heuristics used during the training of 3D Gaussian Splatting to dynamically adjust the number and distribution of Gaussian primitives. It solves the problem of fixed primitive counts by automatically increasing density in under-reconstructed regions and removing redundant or irrelevant primitives. It is distinguished from sibling methods by its reliance on positional gradients and transparency thresholds within a standard differentiable rendering loop.

### [Multi-view Consistent Densification](17168-multi-view-consistent-densification.md)
Multi-view Consistent Densification (VCD) is a strategy that reduces Gaussian redundancy by evaluating reconstruction quality across multiple sampled camera views, rather than relying solely on image-space gradient magnitude. It identifies Gaussians lying in regions of poor reconstruction that are consistent across views, ensuring that densification decisions are robust to occlusion or view-dependent effects.

### [Hyper-3DG](17300-hyper-3dg.md)
Hyper-3DG is a 3D Gaussian Splatting (3DGS) generation method that employs hypergraph learning to refine the geometry and texture of coarse 3DGS models. It distinguishes itself from standard densification strategies by treating the relationship between Gaussians as a hypergraph structure, where nodes represent patch images of the coarse representation, to improve generation quality through high-order relational modeling.

### [Selective Gaussian Densification](18688-selective-gaussian-densification.md)
Selective Gaussian Densification is a training strategy for 3D Gaussian Splatting that classifies Gaussians into "steady" and "non-steady" states to determine if densification is required, replacing the vanilla 3DGS view-space position gradient threshold with a sum-of-norms metric to avoid redundant Gaussians. It selectively splits or creates new Gaussians only for non-steady-state Gaussians exhibiting a large magnitude of internal conflicts, while preserving converged steady-state Gaussians to reduce redundant processing and Gaussian count. Compared to vanilla 3DGS, it reduces the total Gaussian count, improves rendering quality, lowers peak GPU memory overhead, reduces storage, and accelerates training and rendering.

### [PSCD-GS (Perception-Structure Collaborative Densification)](18905-pscd-gs-perception-structure-collaborative-densification.md)
PSCD-GS is a densification strategy for 3D Gaussian Splatting that replaces single-score eligibility metrics with a continuous "perception–structure" role representation to guide densification, cloning/splitting selection, and split placement. It constructs complementary perceptual (appearance/texture) and structural (geometry/boundaries) evidence maps from training views, transfers these to Gaussian primitives, and uses the resulting role memberships to condition candidate selection and child initialization. Unlike sibling methods that rely on a single complexity, perceptual, or edge score, PSCD-GS retains the overlapping responses of both cue types to better handle regions that are texture-rich but geometrically smooth, or vice versa.

### [Parallel Grid Sorting Algorithm](19021-parallel-grid-sorting-algorithm.md)
The Parallel Grid Sorting Algorithm is a post-densification optimization step used in 3D Gaussian Splatting (3DGS) to reorder 2D attribute grids (position, color, opacity, scaling, rotation) to facilitate efficient compression. It solves the problem of spatial locality in Gaussian attributes, which is required for high-ratio compression without significant visual degradation. Unlike sibling methods that may rely on MCMC sampling or heuristic voxel selection, this method uses a parallelizable sorting heuristic guided by attribute-specific weights to minimize the Variance of Absolute Differences (VAD) between neighboring grid elements.

#### Trick-GS
- [S1] A Gaussian Splatting method that combines progressive training with resolution, noise and Gaussian scales, learning to prune and mask primitives and SH bands by their significance, and an accelerated GS training framework to achieve faster run-time, smaller disk size, and faster convergence compared to vanilla GS.
- [S1] 3DGS reconstructs a scene using 3D Gaussian primitives rendered via differentiable volume splatting rasterizer extending EWA volume splatting. Each primitive has 59 parameters: position, covariance (parameterized by scaling matrix S and quaternion rotation q), opacity, diffused color, and spherical harmonic (SH) coefficients (typically 3 bands).
- [S1] On three datasets, Trick-GS achieves up to 2× faster training, 40× smaller disk size and 2× faster rendering speed compared to vanilla GS, while having comparable accuracy.

#### Outlier Removal
- [S2] A process to address noise and missing surface parts in the density space by using perceptual loss to identify problematic geometric aspects and removing outliers.
- [S2] Compute perceptual loss VGG(S_p, S_g) to measure high-level visual similarity between rendered patch S_p and real image patch S_g.
- [S2] Select patches where VGG(S_p, S_g) is lower than half the average value across the training set to prioritize patches with improved visual similarity.
- [S2] Augment the density space by adding a group of points along the pixel ray for selected patches, considering the depth range of neighboring pixels.
- [S2] Remove outliers by examining the number of points within a specified radius around each neural density point; if the count falls below a predefined threshold, the point is removed.

#### Joint Optimization
- [S3, unofficial] Joint optimization of newly added view-dependent Gaussians with pre-existing kernels, refining $T$, $\beta$, and opacity orientation using multi-view photometric constraints.
- [S3, unofficial] During image-space optimization, original Gaussians' rendered outputs are treated as background. After projection, original kernels' opacity is made optimizable while freezing other attributes to mitigate over-occlusion.
- [S3, unofficial] Apply full parameter optimization to newly added Gaussians. Set number of iterations proportional to training set size to ensure each additional kernel is sampled approximately the same number of times.
- [S3, unofficial] Optimize parameters with specific learning rates: position (0.000016), diffuse color (0.001), higher-order spherical harmonic coefficients (0.001/20), opacity (0.02), scaling (0.002), rotation (0.0005), opacity lobe orientation `d` (0.001), opacity lobe width `T` (0.0002), and sharpness `β` (0.002).
- [S3, unofficial] Employ SparseAdam to optimize the opacity of original Gaussian primitives visible in the current viewpoint.

#### Visibility Loss
- [S4] A regularizer that penalizes NeRF densities at 3D locations not visible from multiple training views to remove floaters outside the convex hull of training views.
- [S4] Approximate visibility $v_{ij}$ of the $i$-th 3D location in the $j$-th training view using a frustum check.
- [S4] Implement by defining a single tight sphere around training images.
- [S4] Render batches of rays shooting from a random location on the sphere surface, through the center of the scene, and far into the distance.
- [S4] Render rays using Nerfacto and apply the visibility loss to the sampled points.
- [S4] $L_{vis} = \sum_i V(q_i) f_\sigma(q_i)$ where $f_\sigma(q_i) = \sigma_i$ is the NeRF density at 3D location $q_i$, and $V(q_i) = 1_{\{\sum_{j=1}^n v_{ij} < 1\}}$ indicates if the location is not visible from any training views.
- [S4] Nerfacto uses a proposal sampler [2] to importance sample around surfaces, making the loss effective in quickly culling floating artifacts with high density outside visible regions.
- [S4] The frustum check approximation does not handle occlusions, instead overestimating the number of views a location is visible from.

#### Momentum-based Primitive Budgeting
- [S5] A method to predict the maximum primitive number P_fin for densification, preventing out-of-memory errors and bounding primitive growth.
- [S5] Predict the maximum primitive number P_fin using momentum-based budgeting.
- [S5] Cap primitive growth: if P_fin is extremely large, the primitive number stabilizes to a constant for the scene, preventing OOM.
- [S5] γ, η: hyper-parameters in the momentum-based primitive budgeting method that influence P_fin.
- [S5] Predicted vs actual primitive counts on MipNeRF-360: 3DGS (3.08M vs 2.69M), Mip-Splatting (3.25M vs 3.14M), Taming-3DGS (2.39M vs 2.04M).

#### StopThePop Framework Integration
- [S6, unofficial] A framework that integrates occlusion-aware densification with StopThePop's per-pixel depth ordering to remove popping artifacts and keep occlusion boundaries intact.
- [S6, unofficial] Use StopThePop's hybrid transparency or per-pixel sorting to determine the order of Gaussians and compute transmittance $T_{i,p}$.
- [S6, unofficial] Accumulate gradients and statistics only for non-zero $w_{i,p}$, then apply the contribution-based normalization for densification decisions.

#### SplaTAM Densification Strategy
- [S7, unofficial] Use view-independent colors for Gaussians to avoid duplicate densification.
- [S7, unofficial] Create a densification mask to determine whether a pixel in a new frame needs densification by considering current Gaussians and the captured depth of the new frame.

#### Two-stage Training with Outlier Removal
- [S7, unofficial] Has a process to remove outliers in the point cloud.
- [S7, unofficial] 3DGS optimization has two stages: coarse 3DGS training, and refinement.

#### Bulò et al. method
- [S7, unofficial] A method that uses pixel-level error as a densification criterion and revises the opacity setting during the cloning process, leading to a more stable training process.

#### Densification Threshold Scaling Rule
- [S8] A rule to maintain consistent Gaussian densification behavior when changing the number of interpolated virtual cameras $n$, by scaling the gradient threshold proportionally.
- [S8] If the number of virtual cameras changes from $n$ to $n'$, the densification gradient threshold must be multiplied by $\frac{n}{n'}$ to match the scaled gradients, because the gradient of every Gaussian during motion-blurred image synthesis is scaled by $\frac{1}{n}$.
- [S8] $n$: Number of interpolated virtual images/cameras used for motion blur synthesis. Default value: 10, chosen to balance rendering performance and training efficiency.

#### Color-cued Efficient Densification
- [S9] A densification method that leverages view-independent spherical harmonics coefficients to assess color cues, refining areas where traditional structure-from-motion techniques may struggle to capture fine details.

#### Noise-Based Densification
- [S10] A densification method that adds controlled spatial noise to Gaussians in under-reconstructed areas to increase spatial coverage and prevent over-clustering/redundancy, instead of cloning or splitting at predetermined points.
- [S10] In under-reconstructed regions, Gaussians are cloned with added noise to their positions to create diversity and avoid duplication.
- [S10] $\mu'_i = \mu_i + \epsilon$, where $\epsilon \sim N(0, \sigma^2 I)$, $\mu_i$ is the original position, and $\sigma$ is a noise factor tuned depending on gradient information and local scene complexity.

#### Adaptive Densification Scheduling
- [S11] Adopts the same densification strategy as AbsGS but modified due to dense initial point cloud.
- [S11] Do not apply densification during the first 1,500 iterations.
- [S11] Apply densification once every 500 iterations in subsequent iterations.

#### Budget-constrained densification
- [S12] A technique introduced by Mallick et al. [23] to construct high-quality radiance fields while controlling Gaussian count, model size, and training time.
- [S12] Uses score-based sampling to select Gaussians for densification.

#### Sparse Reconstruction Input Strategy
- [S13] Skipping COLMAP's dense reconstruction and directly working with the sparse reconstruction (similar to Gaussian splatting's pipeline).
- [S13] Start with a point cloud of only 130K points. Augment the pipeline with an additional spawning step after 75 epochs, as this low amount of points reaches convergence sooner.
- [S13] On the Playground scene, Neural Rendering without VET converges to LPIPS 0.596. With VET, this improves to 0.341.

#### Outside-Scene Initialization
- [S14, unofficial] Initialization technique for outdoor scenes involving an outside bounding region and a sky sphere to improve precision and F1 score.
- [S14, unofficial] Without this initialization, background regions with non-negligible density are difficult to emerge from, leading to sky parts being reconstructed as geometry attached to the target mesh.

## Background
The original 3D Gaussian Splatting method introduced adaptive density control (ADC) as a core component of its training pipeline [16882-3d-gaussian-splatting-optimization-heuristics.md]. ADC was designed to automatically adjust the number of Gaussians to match the complexity of the scene, addressing the limitation of fixed primitive counts in earlier radiance field representations. The method relies on positional gradients and transparency thresholds within a standard differentiable rendering loop [16882-3d-gaussian-splatting-optimization-heuristics.md]. Subsequent research has expanded this family with methods like MCMC-based sampling, multi-view consistency checks, and hardware-aware optimizations like Z-ordering, reflecting the evolution of 3DGS from a novel rendering technique to a robust reconstruction framework.

## Sources
[S1] Trick-GS: A Balanced Bag of Tricks for Efficient Gaussian Splatting, https://doi.org/10.1109/icassp49660.2025.10889395, fetched 2026-10-30
[S2] DGNR: Density-Guided Neural Point Rendering of Large Driving Scenes, https://doi.org/10.1109/tase.2024.3410891, fetched 2026-10-27
[S3] Augmented Radiance Field: A General Framework for Enhanced Gaussian Splatting, https://doi.org/10.48550/arXiv.2602.19916, fetched 2026-10-30 (unofficial)
[S4] Nerfbusters: Removing Ghostly Artifacts from Casually Captured NeRFs, https://doi.org/10.1109/iccv51070.2023.01661, fetched 2026-10-27
[S5] DashGaussian: Optimizing 3D Gaussian Splatting in 200 Seconds, https://doi.org/10.1109/cvpr52734.2025.01041, fetched 2026-10-31
[S6] Counting Contributions, Not Views: Occlusion-Aware Densification for 3D Gaussian Splatting, https://arxiv.org/abs/2610.27108, fetched 2026-10-26 (unofficial)
[S7] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
[S8] BAD-Gaussians: Bundle Adjusted Deblur Gaussian Splatting, https://doi.org/10.1007/978-3-031-72698-9_14, fetched 2026-10-26
[S9] 3DGS.zip: A survey on 3D Gaussian Splatting Compression Methods, https://arxiv.org/abs/2407.09510v5, fetched 2026-10-26
[S10] Optimization of 3D Gaussian Splatting for Accurate Image Reconstruction, https://doi.org/10.59232/dst-v4i2p101, fetched 2026-10-26
[S11] GBR: Generative Bundle Refinement for High-Fidelity Gaussian Splatting With Enhanced Mesh Reconstruction, https://doi.org/10.1109/tcsvt.2025.3596613, fetched 2026-10-29
[S12] Practical Evaluation of Standard 3D Gaussian Splatting for Real-World Scene Reconstruction., https://doi.org/10.3390/s26185754, fetched 2026-10-26
[S13] VET: Visual Error Tomography for Point Cloud Completion and High-Quality Neural Rendering, https://doi.org/10.1145/3610548.3618212, fetched 2026-10-26
[S14] SVRecon: Sparse Voxel Rasterization for Surface Reconstruction, https://doi.org/10.48550/arxiv.2511.17364, fetched 2026-10-26 (unofficial)
