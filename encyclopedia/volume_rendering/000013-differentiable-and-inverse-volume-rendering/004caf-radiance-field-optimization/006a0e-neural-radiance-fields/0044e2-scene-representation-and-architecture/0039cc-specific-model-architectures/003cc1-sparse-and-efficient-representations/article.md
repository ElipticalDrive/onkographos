# Sparse and Efficient Representations
## Overview
Sparse and Efficient Representations is a family of neural radiance field architectures designed to reduce the computational and memory overhead of dense MLP-based rendering [G]. Unlike standard NeRF which evaluates a single large network for every sample point along a ray, methods in this family employ spatial partitioning, adaptive sampling, explicit feature planes, or multi-GPU parameter distribution to scale to larger scenes or enable real-time inference [G]. Key approaches include [AdaNeRF](6195-adanerf.md) for adaptive sampling, [KiloNeRF](8942-kilonerf.md) and [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) for spatial decomposition, [MultiPlaneNeRF](8875-multiplanenerf.md) and [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md) for explicit 2D priors, [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md) for discrete voxel storage, [ProNeRF](9673-pronerf.md) for projection-aware sampling, and [NeRF-XL](11926-non-baked-models.md) for multi-GPU scaling.

## Shared principles
All methods in this family build on the mechanism of mapping 6D input coordinates (3D position $\mathbf{x}$ and 2D viewing direction $\mathbf{d}$) to 4D output values (density $\sigma$ and color $\mathbf{c}$) using a differentiable neural network [G]. This allows the radiance field to be optimized through the volumetric rendering integral [G].

**Input Representation:**
Raw coordinates $\mathbf{x}$ and $\mathbf{d}$ are rarely used directly due to the spectral bias of MLPs, which struggle to fit high-frequency details [G]. They are mapped to a higher-dimensional space using positional encoding $\gamma(\cdot)$ [G]. For a coordinate $\mathbf{x}$, the encoding includes the original value and sinusoidal functions at increasing frequencies:
$$
\gamma(\mathbf{x}) = (\sin(2^0 \pi \mathbf{x}), \cos(2^0 \pi \mathbf{x}), \dots, \sin(2^{L-1} \pi \mathbf{x}), \cos(2^{L-1} \pi \mathbf{x}))
$$
where $L$ is the number of frequency bands [G].

**Network Topology:**
The canonical implementation uses two coupled Multi-Layer Perceptrons (MLPs): a density network $F_\sigma$ and a color network $F_c$ [G].
1.  **Density Network:** Takes the encoded position $\gamma(\mathbf{x})$ as input [G]. It consists of $L$ hidden layers with ReLU activations and skip connections from the input to every 4th layer to preserve low-frequency information [G]. The output is the density $\sigma$.
2.  **Color Network:** Takes the encoded position $\gamma(\mathbf{x})$, the raw viewing direction $\mathbf{d}$, and the intermediate feature vector from the density network (usually the output of the last hidden layer before the density head) as input [G]. It predicts the color $\mathbf{c}$ using a final ReLU or sigmoid activation [G].

**Rendering Integration:**
During training, rays are sampled at points $\mathbf{x}_i$ along the ray [G]. The MLPs predict $\sigma_i$ and $\mathbf{c}_i$ [G]. The pixel color $C(\mathbf{r})$ is computed via volumetric rendering:
$$
C(\mathbf{r}) = \sum_{i=1}^N T_i \alpha_i \mathbf{c}_i, \quad \text{where } \alpha_i = 1 - \exp(-\sigma_i \delta_i), \quad T_i = \prod_{j=1}^{i-1} (1 - \alpha_j)
$$
and $\delta_i$ is the distance between samples [G].

## Subtopics

### [AdaNeRF](6195-adanerf.md)
AdaNeRF is a compact dual-network neural representation designed for the real-time rendering of neural radiance fields by significantly reducing the number of required sample points per ray. It solves the computational bottleneck of standard NeRF rendering, where every sample point requires a full network evaluation, by introducing a lightweight sampling network that predicts sample importance and a shading network that only evaluates the most significant samples. Unlike sibling methods such as [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) or [KiloNeRF](8942-kilonerf.md) which rely on spatial data structures or caching, AdaNeRF achieves sparsity through an adaptive sampling strategy without requiring pretraining, ground truth depth, or special input parametrizations.

### [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md)
Mega-NeRF decomposes a scene into spatial cells with centroids to train separate MLP submodules in parallel, reducing memory and training time for large-scale scenes. It sets itself apart from siblings by using a fixed spatial grid of centroids with per-image appearance embeddings rather than global or hash-based sparse structures. Builds on [Sparse and Efficient Representations](9326-sparse-and-efficient-representations.md). The method incorporates appearance embeddings per image similar to NeRF in the Wild, and subdivides the scene into foreground and background volumes similar to NeRF++.

### [MultiPlaneNeRF](8875-multiplanenerf.md)
MultiPlaneNeRF is a radiance field representation that replaces trainable 3D parameters (such as voxel grids or learned feature planes) with a fixed set of pre-existing 2D images. It solves the problems of long training times and poor generalization to unseen data found in vanilla NeRF by decoupling the scene representation from the neural network weights. Unlike siblings like [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md) which use learned feature planes, MultiPlaneNeRF uses non-trainable, explicit 2D images as the spatial prior, allowing a small implicit decoder to generalize across many objects by simply swapping the input images.

### [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md)
A Sparse Radiance Field (SRF) is a voxel-grid representation of a 3D scene or object that encodes density and view-dependent radiance colors into a sparse data structure. Unlike continuous neural radiance fields (NeRFs) that map 6D coordinates to output values via an MLP, SRF stores features at discrete integer voxel coordinates $(i, j, k)$. It explicitly leverages the Coordinate Format (COO) to store only non-empty voxels, enabling efficient optimization and volume rendering while supporting direct 3D mesh extraction via Marching Cubes.

### [KiloNeRF](8942-kilonerf.md)
KiloNeRF accelerates Neural Radiance Fields (NeRF) by replacing the single large MLP with thousands of independent, small MLPs arranged on a regular 3D grid. This spatial decomposition allows each tiny network to represent only a local portion of the scene, reducing the capacity required per network and enabling rendering speeds up to three orders of magnitude faster than the original NeRF without sacrificing visual quality. Unlike [AdaNeRF](6195-adanerf.md) which adapts network complexity dynamically, or [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) which uses irregular Voronoi cells, KiloNeRF uses a uniform grid and a teacher-student distillation training paradigm to ensure the small networks accurately mimic the teacher's output.

### [ProNeRF](9673-pronerf.md)
ProNeRF is a few-point volumetric rendering method that uses a Projection-Aware Sampling (PAS) network to predict sparse 3D sampling points and opacity adjustments, allowing high-quality rendering with significantly fewer samples than standard NeRF. It achieves an optimal trade-off between memory footprint, speed, and quality, being 15-23× faster than vanilla NeRF while achieving higher PSNR than both NeRF and HyperReel. Unlike generalizable radiance fields that store all training input images for epipolar feature projection, ProNeRF uses a fixed subset of reference views, eliminating the need for nearest-neighbor projection among all available training views.

### [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md)
Quadri-Plane Radiance Fields represent a 3D scene using four multi-channel 2D feature planes coupled with a decoder MLP, designed to enable computationally efficient volumetric super-resolution by leveraging 2D image super-resolution techniques. Unlike standard NeRF which uses a dense 3D grid or hash table, this method projects 3D coordinates onto 2D planes, significantly reducing memory usage while maintaining high visual fidelity. It diverges from sibling methods like [AdaNeRF](6195-adanerf.md) and [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) by relying on fixed orthogonal planes rather than adaptive spatial partitioning or learned embeddings, making it particularly suitable for upscaling low-resolution neural radiance fields.

### [Non-Baked Models](11926-non-baked-models.md)
Non-baked models optimize scene representations by decoupling static geometric features from neural network parameters, typically using a hybrid representation where features are learned separately from MLP weights. This approach enables smaller MLPs, improving both training and inference speed at the cost of increased memory usage compared to dense baked models. It sets itself apart from siblings like [KiloNeRF](8942-kilonerf.md) and [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md) by learning explicit scene features rather than relying purely on spatial partitioning or distributed network inference [G].

### NeRF-XL Multi-GPU Representation Strategy
- **Definition:** A parameter distribution strategy for multi-GPU NeRF training where each GPU handles a distinct 3D tiled region with independent hash encoding and density MLP, but shares the color MLP and appearance/camera embeddings across all GPUs [S1].
- **Parameters:**
    - **Hash Encoding:** Independent per GPU, confined within a non-overlapping bounding box [S1].
    - **Density MLP:** Independent per GPU [S1].
    - **Color MLP:** Shared across all GPUs using Distributed Data Parallel (DDP) to ensure consistent color prediction for novel views [S1].
    - **Appearance Embedding:** Shared across GPUs; set to zero during novel-view rendering if enabled during training [S1].
    - **Camera Pose Embedding:** Shared across GPUs if camera optimization is enabled [S1].
- **Comparison:** Unlike independent training where each GPU has its own full NeRF, this method unifies instantiations as a 'single NeRF' with spatially partitioned parameters, increasing model capacity without redundancy [S1].

## Background
The concept emerged to address the high computational cost of evaluating large MLPs for every sample point along a ray [G]. Early approaches like [KiloNeRF](8942-kilonerf.md) decomposed the scene into a grid of small MLPs [G]. Subsequent works explored adaptive sampling [AdaNeRF](6195-adanerf.md), spatial partitioning [Mega-NeRF Spatial Partitioning](8776-mega-nerf-spatial-partitioning.md), explicit 2D image priors [MultiPlaneNeRF](8875-multiplanenerf.md), discrete voxel storage [Sparse Radiance Field (SRF) Representation](8876-sparse-radiance-field-srf-representation.md), plane-based and projection-aware methods [Quadri-Plane Radiance Fields](11128-quadri-plane-radiance-fields.md) and [ProNeRF](9673-pronerf.md), and multi-GPU parameter distribution [NeRF-XL](11926-non-baked-models.md) [S1].

## Sources
[S1] NeRF-XL: Scaling NeRFs with Multiple GPUs, https://doi.org/10.1007/978-3-031-73195-2_6, fetched 2026-10-26
