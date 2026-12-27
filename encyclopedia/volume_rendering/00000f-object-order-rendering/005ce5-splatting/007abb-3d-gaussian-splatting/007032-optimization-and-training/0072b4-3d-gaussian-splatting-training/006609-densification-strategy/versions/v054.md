# Densification Strategy

Also called: Adaptive Density Control, Density Management

## Overview
Densification strategies manage the population of 3D Gaussian primitives during training by periodically adding, removing, or modifying them to balance reconstruction fidelity against memory usage [16882-3d-gaussian-splatting-optimization-heuristics.md]. They solve the problem of static Gaussian counts failing to capture complex geometry (under-reconstruction) or accumulating redundant artifacts like "floaters" (over-reconstruction) [16882-3d-gaussian-splatting-optimization-heuristics.md]. Unlike [Base 3DGS Optimization](7549-base-3dgs-optimization.md) which handles the continuous parameter updates, densification handles the discrete topology changes (splitting/cloning/pruning) of the Gaussian primitives [11076-hyperparameter-settings.md].

## Shared principles
The core mechanism involves evaluating a metric per Gaussian to determine if it contributes negligibly to the final rendered image or if its removal/addition would improve reconstruction quality [15793-multi-view-consistency-and-scoring.md]. Common principles include:
1.  **Gradient-Based Criteria:** Using accumulated positional gradients $|\nabla_{\mathbf{p}} L_k|$ to identify regions with high reconstruction error, triggering splitting or cloning [16882-3d-gaussian-splatting-optimization-heuristics.md].
2.  **Scale/Size Thresholds:** Using the Gaussian's scale (or covariance determinant) to decide between cloning (for small, under-reconstructed areas) and splitting (for large, over-reconstructed areas) [16882-3d-gaussian-splatting-optimization-heuristics.md].
3.  **Opacity/Pruning:** Removing Gaussians with low opacity $\alpha_k < \alpha_{\min}$ or high transparency to eliminate "floaters" and reduce memory footprint [12354-pruning-and-sparsification.md].
4.  **Periodic Execution:** Densification and pruning are typically executed at fixed intervals (e.g., every 100–3,000 iterations) rather than every step, to allow gradients to accumulate and stabilize [12354-pruning-and-sparsification.md][16882-3d-gaussian-splatting-optimization-heuristics.md].
5.  **Alpha Reset:** Periodically resetting opacity to zero to force the optimizer to re-evaluate the relevance of Gaussians, aiding in the removal of redundant primitives [16882-3d-gaussian-splatting-optimization-heuristics.md].

## Subtopics

### [GroupFlow](6351-groupflow.md)
GroupFlow is a motion compression technique for dynamic 3D Gaussian Splatting that distills per-Gaussian neural deformation fields into shared SE(3) transformations for groupwise motion. It solves the computational bottleneck of evaluating individual neural networks for every Gaussian at every timestep by clustering Gaussians into groups and assigning each group a single time-varying rigid body transformation. Unlike sibling methods that may rely on dense neural fields or complex voxel-based selection, GroupFlow explicitly reduces the number of transformations from $N$ (per Gaussian) to $J$ (per group), accelerating rendering and training while maintaining temporal coherence.

### [3DGS-MCMC](7852-3dgs-mcmc.md)
3DGS-MCMC replaces the heuristic-based densification of standard 3D Gaussian Splatting with a probabilistic Markov Chain Monte Carlo (MCMC) framework. It treats the Gaussian cloud as samples from an underlying probability distribution, using Metropolis–Hastings sampling to guide the spawning and pruning of primitives. This approach allows for precise control over the number of Gaussians, reduces reliance on high-quality initialization, and yields more efficient, artifact-free reconstructions by exploring regions with unknown gradients.

### [VS-Splat Voxel Selection](9132-vs-splat-voxel-selection.md)
VS-Splat Voxel Selection is a learnable, differentiable mechanism for selecting relevant 3D voxels in feed-forward Gaussian Splatting, designed to isolate object-centric geometry while suppressing background noise. It distinguishes itself from static thresholding methods by predicting confidence scores via Gumbel-Sigmoid and refining opacity values, thereby enabling end-to-end training of the selection process.

### [Locality-preserving Densification](9585-locality-preserving-densification.md)
Locality-preserving densification addresses the memory access throttling caused by spatially disordered Gaussian parameters in buffers during training. By reordering Gaussians based on 3D spatial proximity using Z-ordering (Morton order), it ensures that spatially close primitives are stored contiguously in memory, thereby improving memory access coalescing. It sets itself apart from sibling methods by focusing on hardware-level memory efficiency rather than geometric or photometric quality metrics, specifically targeting the bottleneck of uncoalesced memory accesses and warp divergence.

### [Progressive and Multi-stage Training](9966-progressive-and-multi-stage-training.md)
Progressive and Multi-stage Training refers to a family of optimization strategies that partition the training of 3D Gaussian Splatting (3DGS) into distinct temporal phases or hierarchical stages [G]. It solves the problem of instability and suboptimal convergence that arises when attempting to optimize geometry, appearance, camera poses, and primitive density simultaneously in a single monolithic loop [G]. By decoupling these objectives—such as initializing coarse geometry before refining details, or stabilizing poses before optimizing Gaussians—it ensures robust convergence to high-fidelity novel view synthesis [G]. It sets itself apart from single-stage training methods by explicitly managing the complexity of the optimization landscape through staged constraints, differing from sibling methods like [GroupFlow](6351-groupflow.md) which focus on temporal coherence, or [3DGS-MCMC](7852-3dgs-mcmc.md) which uses sampling-based inference rather than staged gradient descent [G].

### [Hyperparameter Settings](11076-hyperparameter-settings.md)
Hyperparameter Settings define the numerical configuration for the optimization process in 3D Gaussian Splatting, including learning rates, optimizer moments, and regularization weights. This method solves the problem of stable convergence and high-fidelity reconstruction by preventing gradient explosions and balancing competing loss terms. It differs from sibling methods like [Densification Strategy](6234-densification-strategy.md) by focusing on the continuous parameter updates (position, color, scale) rather than the discrete topology changes (splitting/pruning) of the Gaussian primitives [G].

### [Adaptive Gaussian Refinement](11448-adaptive-gaussian-refinement.md)
Adaptive Gaussian Refinement is a technique that dynamically adjusts Gaussian parameters using neural network-predicted residuals to improve the modeling of complex non-rigid deformations and time-varying appearance in 7D Gaussian Splatting. It addresses the limitation of static covariance matrices in standard 3D Gaussian Splatting, which cannot adequately represent dynamic shape changes or motion-induced deformations. By injecting learned residual corrections into the spatial, temporal, directional, and covariance parameters, it enables accurate representation of dynamic scenes while maintaining real-time rendering efficiency.

### [Hybrid and Diffusion Representations](11473-hybrid-and-diffusion-representations.md)
Hybrid and Diffusion Representations map non-3D inputs (single images, text prompts, or multi-view images) to 3D Gaussian fields $\{g_k\}$ using structured implicit representations or diffusion probabilistic models. Unlike standard densification strategies that optimize an existing point cloud, these methods synthesize the initial Gaussian set or refine the generation process to address multi-view inconsistency, floating artifacts, and the inability of plain diffusion to handle sparse, zero-filled volumes.

### [Termination entropy criterion](12065-termination-entropy-criterion.md)
The termination entropy criterion is a metric used in active 3D reconstruction to calculate information gain and guide viewpoint selection. It uses entropy to determine when a scene representation has sufficient coverage, allowing an agent to explore diverse viewpoints and build better 3D models with a limited number of observations.

### [Pruning and Sparsification](12354-pruning-and-sparsification.md)
Pruning and Sparsification methods reduce the number of 3D Gaussian primitives in a trained model to decrease memory footprint, improve rendering speed, and remove visual artifacts such as "floaters" (translucent, geometrically inconsistent primitives) [G]. Unlike [Adaptive Density Control](9188-adaptive-density-control.md), which dynamically manages density during training via gradient-based densification, pruning focuses on eliminating redundant or insignificant primitives, either periodically during training or as a post-processing step [G]. It sets itself apart from sibling methods like [Significance-Aware Pruning](9676-significance-aware-pruning.md) by often relying on simpler opacity thresholds, whereas more advanced variants use sensitivity scores or uncertainty metrics [G].

### [Texel Size Adaptation and Primitive Management](12592-texel-size-adaptation-and-primitive-management.md)
Texel Size Adaptation and Primitive Management is a periodic training routine that dynamically adjusts the resolution of per-primitive texture maps and the number of 3D Gaussian primitives based on quantile error thresholds. It balances model capacity and appearance quality by splitting primitives or upscaling textures in high-error regions and downscaling textures in low-error regions. The method automatically adjusts the allocation of model capacity between primitives and texels to converge to good results across different budget ratios.

### [Momentum Consistency-Guided Densification](14457-momentum-consistency-guided-densification.md)
Momentum Consistency-Guided Densification is a strategy for 3D Gaussian Splatting that uses kinematic phase-space trajectories (momentum) to guide primitive growth, aiming to overcome floating artifacts in non-manifold regions caused by single-step gradient snapshots. It sets itself apart from standard gradient-based methods by evaluating the consistency of historical motion trends rather than relying solely on instantaneous gradient magnitudes, thereby suppressing unstructured noise and improving reconstruction stability in complex geometric areas.

### [GSGEN Appearance Refinement](15753-gsgen-appearance-refinement.md)
GSGEN Appearance Refinement is an iterative optimization stage designed to improve fine-grained visual details in 3D Gaussian Splatting models while preserving the fundamental geometry established during the preceding geometry optimization phase. It distinguishes itself from standard densification strategies by introducing a compactness-based densification mechanism that "fills holes" in the geometry and explicitly penalizing positional deviation from the optimized geometry, thereby mitigating the Janus problem and preventing overfitting to sparse views.

### [Multi-view Consistency and Scoring](15793-multi-view-consistency-and-scoring.md)
This family of methods replaces single-view gradient-based densification criteria with metrics derived from photometric consistency across multiple viewpoints to prevent overfitting and redundant Gaussian production. It addresses the limitation of standard densification, which lacks holistic scene understanding and often results in excessive primitive counts. By aggregating reconstruction errors or alpha-weighted contributions across a subset of training cameras, these methods ensure that densification and pruning decisions are based on global scene quality rather than local view-specific artifacts.

### [Guided Sampling](16326-guided-sampling.md)
Guided Sampling is a densification strategy for 3D Gaussian Splatting that addresses reconstruction artifacts in regions insufficiently covered by the initial sparse point cloud, such as distant backgrounds or dynamic elements like flames. It differs from standard gradient-based splitting by explicitly sampling new Gaussian positions along the camera ray depth range rather than relying solely on positional gradients, thereby mitigating blurring caused by missing depth priors.

### [3D Gaussian Splatting Optimization Heuristics](16882-3d-gaussian-splatting-optimization-heuristics.md)
This method manages the population of 3D Gaussians during training by periodically adding, removing, or modifying primitives to balance reconstruction fidelity against memory usage. It solves the problem of static Gaussian counts failing to capture complex geometry (under-reconstruction) or accumulating redundant artifacts (over-reconstruction/floaters). It distinguishes itself from sibling methods by relying on simple, per-Gaussian positional gradient thresholds and opacity resets rather than complex MCMC sampling or multi-view consistency scores.

### [Multi-view Consistent Densification](17168-multi-view-consistent-densification.md)
Multi-view Consistent Densification (VCD) is a densification strategy that reduces Gaussian redundancy by evaluating reconstruction error consistency across multiple sampled camera views, rather than relying solely on image-space gradient magnitude. It identifies Gaussians lying in regions of poor reconstruction quality across multiple views to ensure robust densification decisions. The mechanism aggregates frequency violation measurements across training views to avoid noise from occlusion or view-dependent effects.

### [Hyper-3DG](17300-hyper-3dg.md)
Hyper-3DG is a geometry and texture refinement method for 3D Gaussian Splatting (3DGS) that improves generation quality using hypergraph learning. It distinguishes itself by representing coarse 3DGS data as patch images within a hypergraph structure rather than processing individual Gaussians directly.

### [Selective Gaussian Densification](18688-selective-gaussian-densification.md)
Selective Gaussian Densification is a training strategy for 3D Gaussian Splatting that classifies Gaussians into 'steady' and 'non-steady' states to determine if densification is needed, replacing the vanilla 3DGS view-space position gradient threshold with a sum-of-norms metric to avoid redundant Gaussians. It selectively splits or creates new Gaussians only for non-steady-state Gaussians exhibiting a large magnitude of internal conflicts, while preserving converged steady-state Gaussians to reduce redundant processing and Gaussian count. Unlike vanilla 3DGS, which uses the magnitude of the sum of view-space position gradients, this method calculates the sum of the norms of individual pixel gradients, preventing the under-densification of Gaussians that cover multiple pixels with conflicting color errors despite having a near-zero net gradient vector.

### [PSCD-GS (Perception-Structure Collaborative Densification)](18905-pscd-gs-perception-structure-collaborative-densification.md)
PSCD-GS is a densification strategy for 3D Gaussian Splatting that replaces single-score heuristics with a continuous perception–structure role representation to guide densification, cloning/splitting selection, and split placement. It augments the baseline 3DGS gradient and scale criteria with complementary perceptual (texture/appearance) and structural (boundary/geometry) cues, allowing the method to distinguish between regions that require appearance refinement versus geometric reconstruction.

### [Parallel Grid Sorting Algorithm](19021-parallel-grid-sorting-algorithm.md)
The Parallel Grid Sorting Algorithm is a post-densification step in 3D Gaussian Splatting that reorders 2D attribute grids (position, color, opacity, scaling, rotation) to enable efficient compression. It distinguishes itself from sibling methods by using a parallel, iterative reordering heuristic guided by attribute-specific weights and a relative L2 convergence threshold.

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
The concept of adaptive density control was introduced in the original 3D Gaussian Splatting paper [Kerbl et al., 2023], which established the baseline heuristic of splitting and cloning Gaussians based on position gradients and scale thresholds. Subsequent research has expanded this family to address specific limitations such as memory efficiency [Trick-GS], dynamic scene modeling [GroupFlow], probabilistic sampling [3DGS-MCMC], and occlusion handling [StopThePop]. The strategy is fundamental to the training loop of 3DGS, ensuring that the discrete set of primitives adapts to the continuous nature of the scene geometry and appearance.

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
