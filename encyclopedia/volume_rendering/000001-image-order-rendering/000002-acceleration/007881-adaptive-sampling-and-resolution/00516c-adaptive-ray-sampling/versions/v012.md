# Adaptive Ray Sampling

Also called: Adaptive Ray Marching, Variable Step Size Rendering, Adaptive Volume Sampling

## Overview
Adaptive Ray Sampling encompasses methods that dynamically adjust the sampling density or step size along a ray during volume rendering or neural radiance field (NeRF) training to optimize the trade-off between visual fidelity and computational cost [G]. Unlike uniform sampling, which allocates resources equally regardless of scene complexity, this family uses local metrics (such as opacity, gradient magnitude, or training loss) to coarsen steps in empty or smooth regions and refine them in high-detail areas [G]. It sets itself apart from [Resolution Adaptation](3063-resolution-adaptation.md) by operating in ray-space (parameter $t$) rather than image-space (pixel resolution), and from [Spatiotemporal Importance Sampling](4696-spatiotemporal-importance-sampling.md) by focusing on geometric or density-based adaptation rather than temporal or multi-view consistency [G].

## Shared principles
Builds on the shared mechanisms of [Adaptive Sampling and Resolution](1412-adaptive-sampling-and-resolution.md) [G].

## Subtopics

### [Mip-NeRF 360 Sampling and Training](3393-mip-nerf-360-sampling-and-training.md)
Uses a proposal network and contraction mapping to resample rays in disparity space, addressing floaters and background collapse in unbounded scenes.

### [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md)
Dynamically adjusts $\Delta t$ based on local opacity or gradient, serving as the foundational loop mechanism for step-size variation.

### [Adaptive Sparse Ray Sampling](8313-adaptive-sparse-ray-sampling.md)
Casts rays from a sparse grid and recursively subdivides image regions with high complexity, allowing sampling densities $< 1$ ray/pixel.

### [Hard Sample Mining](8673-hard-sample-mining.md)
Ranks point samples by propagated pixel loss during NeRF training and updates only the "hard" subset, reducing memory and iteration time.

### [Adaptive Volume Sampling](11162-adaptive-volume-sampling.md)
GPU-based raycasting that uses precomputed gradient magnitudes to modulate sample density, achieving significant speedups.

### [Superpixel-guide Efficient Sampling (SES)](11252-superpixel-guide-efficient-sampling-ses.md)
Uses SLIC superpixels to guide ray sampling in NeRF training, focusing computation on complex regions to improve convergence.

### [Coarse-to-Fine Hierarchical Sampling](14488-coarse-to-fine-hierarchical-sampling.md)
Decouples coarse scene exploration from fine detail modeling, often using two networks or occupancy grids to skip empty space.

### [Deformed Space Sampling](18731-deformed-space-sampling.md)
Samples rays in deformed (current) space but evaluates density in canonical (reference) space, decoupling traversal from geometric evaluation for deformable volumes.

### [Dynamic Sampling Distance Adjustment](20978-dynamic-sampling-distance-adjustment.md)
Modifies $\Delta t$ per frame or per ray based on runtime metrics like frame time budgets or hardware performance, rather than static heuristics.

### [Orientation-Selective Sampling Strategies](22709-orientation-selective-sampling-strategies.md)
Samples orientation bins in steerable pyramid rendering based on the alignment between ray direction and kernel orientation, culling irrelevant bins.

### Error Map Importance Sampling
* **step**: If `opt.error_map_size` is set, compute sampling weights: `sample_weight = error_map + 2 * error_map.mean(dim=-1, keepdim=True)` [S1, unofficial]. Sample ray indices using multinomial distribution: `var.ray_idx_coarse = torch.multinomial(sample_weight, opt.nerf.n_rays//batch_size, replacement=False)` [S1, unofficial]. Decode 1D sampled indices to 2D grid coordinates: `inds_x = ray_idx // error_map_size`, `inds_y = ray_idx % error_map_size` [S1, unofficial].
* **parameter**: `error_map_size`: int, defines the resolution of the 2D error map grid [S1, unofficial].
* **pitfall**: The integer division operator `//` triggers a PyTorch 1.10+ deprecation warning; use `torch.div` or `torch.floor_divide` instead [S1, unofficial].
* **comparison**: Combines 1/3 importance sampling based on error map with 2/3 uniform random sampling to prevent overfitting to local error spikes [S1, unofficial].

### Progressive Gaussian Pose Sampling
* **definition**: A strategy to progressively enlarge the viewing angle during training by starting at a local neighbor of the reference view and progressively rotating the camera pose [S2].
* **step**: Represent the distance between an unseen view and the reference view as Euler angles $(\alpha, \beta, \phi)$ denoting signed angles between axes in reference view’s camera coordinate and unseen views’ camera coordinates [S2]. In each iteration, sample $\alpha, \beta, \phi$ each based on a Gaussian distribution $N(0, \omega^2)$, where $\omega$ increases with more iterations [S2].

### Sampling Budget Influence
* **definition**: Small sampling budgets increase the probability of sampling around false occluders, which mitigates the lack of required gradients they induce on occluded voxels [S3, unofficial].
* **parameter**: Sampling budget parameters: Samples per node edge length, maximum number of samples per ray after uninformed sampling, and maximum number of samples per ray after opacity-based filtering [S3, unofficial].
* **pitfall**: Smaller sampling budgets partially blur the fields, resulting in voxels within objects being occupied despite the zero opacity prior [S3, unofficial].
* **number**: Reconstructions using smaller and cheaper sampling budgets were found to be better (less false clutter in free space) compared to larger budgets, despite Adam being robust against noise [S3, unofficial].
* **comparison**: Using uniform sampling instead of stratified sampling within a ray-intersected node reduces reconstruction quality only little [S3, unofficial].

## Background
Adaptive sampling in volume rendering originated from the need to handle the high computational cost of ray marching through dense volumetric data [G]. The family includes specialized approaches for deformable volumes and steerable pyramids, reflecting the broad applicability of adaptive strategies across different volumetric representations [G].

## Sources
[S1] Nemo1999/Joint-TensoRF, https://github.com/Nemo1999/Joint-TensoRF, fetched 2026-10-27 (unofficial)
[S2] SinNeRF: Training Neural Radiance Fields on Complex Scenes from a Single Image, https://doi.org/10.1007/978-3-031-20047-2_42, fetched 2026-10-26
[S3] ERF: Explicit Radiance Field Reconstruction From Scratch, https://arxiv.org/abs/2203.00051v1, fetched 2026-10-26 (unofficial)
