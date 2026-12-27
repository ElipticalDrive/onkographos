# Explicit Voxel/Grid Representations


## Overview
Explicit Voxel/Grid Representations solve the problem of 3D scene reconstruction and novel view synthesis by discretizing the scene into a 3D grid of voxels, storing parameters such as density, color, or features directly in these cells [G]. Unlike implicit neural representations that use a continuous coordinate-based MLP, this family optimizes grid values directly from input images, bypassing large neural networks [G]. The core distinction from sibling methods is the use of discrete, learnable spatial structures (flat, hierarchical, or persistent grids) rather than continuous function approximators [G].

## Shared principles
All methods in this family represent the scene using discrete 3D voxel grids or hierarchical grid structures to store parameters like volume density, color, and features [G]. These parameters are optimized directly from input images, bypassing the need for training large implicit neural networks [G]. The forward rendering model evaluates the volume rendering equation along camera rays, integrating density and color samples to produce pixel colors [G]. Gradients are propagated back through the differentiable rendering operator to update the voxel grid values [G].

## Subtopics

### [Explicit Radiance Fields](806-explicit-radiance-fields.md)
Solves image-based 3D reconstruction by formulating volumetric reconstruction as a non-linear least-squares optimization problem solved directly on a discrete voxel grid, bypassing neural networks. It distinguishes itself by combining an explicit voxel grid for the foreground with a hierarchical envelope of environment maps to handle 360° scenes and transparent boundaries. It uses a Gauss-Newton solver with Preconditioned Conjugate Gradient (PCG) for fast convergence.

### [Hierarchical Grid Optimization](1414-hierarchical-grid-optimization.md)
A family of methods that use hierarchical tree structures for adaptive resolution and memory efficiency [G]. It sets itself apart from flat grid methods like [Plenoxels](7440-plenoxels.md) by using these hierarchical structures to optimize grid parameters directly from input images [G].

### [Direct Voxel Grid Optimization](4694-direct-voxel-grid-optimization.md)
Reconstructs per-scene radiance fields by directly optimizing a dense 3D voxel grid for volume density and a feature voxel grid for color, achieving convergence in less than 15 minutes on a single GPU. It sets itself apart from implicit NeRF-based methods by eliminating lengthy MLP training and from previous voxel methods by training the grid directly from scratch without a conversion step. It uses post-activation interpolation to model sharp surfaces efficiently.

### [Canonical Radiance Field with Voxel Grid](8920-canonical-radiance-field-with-voxel-grid.md)
Replaces the continuous MLP of NeRF with a discrete, learnable voxel grid to represent a static scene in a canonical time frame. It solves the problem of querying infinite 3D points in canonical space for forward warping, which is impractical with heavy MLPs. It differs from [Explicit Radiance Fields](806-explicit-radiance-fields.md) by explicitly separating density and color features into distinct grids optimized for canonical static representation.

### [Forward Flow for Novel View Synthesis of Dynamic Scenes](13903-forward-flow-for-novel-view-synthesis-of-dynamic-scenes.md)
A dynamic novel view synthesis method that replaces backward flow deformation with forward flow to warp a canonical radiance field to target time steps, ensuring smooth and continuous motion modeling. It sets itself apart by using explicit voxel grids for the canonical field and a differentiable warping process involving average splatting and inpainting to handle mapping artifacts.

### [DeepVoxels](16577-deepvoxels.md)
A learned representation that encodes the view-dependent appearance of a 3D scene using a persistent, viewpoint-invariant Cartesian 3D grid of feature embeddings. It solves the problem of novel view synthesis by condensing posed input images into a latent 3D structure without explicitly modeling geometry or requiring 3D ground truth. It enforces perspective and multi-view geometry constraints by performing reasoning directly in 3D space, enabling explicit occlusion reasoning.

### [Voxel Representation](19656-voxel-representation.md)
Models a 3D scene as a discrete grid of unit cubes (voxels), where each voxel stores parameters such as occupancy, color, or distance. It solves the problem of variable density distribution and high memory requirements associated with mesh vertices by providing a uniform, approximate spatial representation controlled by grid resolution. It differs from its siblings by using flat or structured discrete grids to store scene parameters directly, bypassing large implicit neural networks [G].

### Streaming Radiance Fields
- **Definition**: An explicit representation method targeting NeRF training from video, using model difference-based compression and narrow-band tuning [S1].
- **Steps**: Employs model difference-based compression to reduce memory requirement [S1]. Uses a narrow-band tuning method [S1]. Uses various training acceleration strategies [S1].
- **Metrics**: Achieved training time approximately 90 times faster than Plenoxels [S1]. Memory requirement is 100 to 300 times smaller [S1].

### Occupancy Inference with Volume Rendering Prior
- **Definition**: Adapts the volume rendering prior to transform occupancy fields into rendering weights for alpha blending, addressing the generalization failure caused by training directly on binary occupancy values [S2].

### Explicit Voxel Grid Initialization and Fine-tuning
- **Definition**: A two-stage optimization procedure for explicit radiance fields that uses spherical harmonics of decreasing degree to improve geometry sharpness and stabilize sampling [S3].
- **Steps**: Fit explicit voxel grids at resolution $32^3$ using volumetric rendering with spherical harmonics of degree 2 [S3]. Fine-tune the representations using spherical harmonics of degree 0 [S3]. Bound the feature space to the interval $[-1, 1]$ to stabilize the sampling process [S3].
- **Parameters**: Voxel grid resolution: $32^3$ [S3]. Spherical harmonics degree: 2 for initial fit, 0 for fine-tuning [S3]. Feature space bounds: $[-1, 1]$ [S3].

## Background
Not given in the sources.

## Sources
[S1] Neural Radiance Fields in 3D Vision: A Comprehensive Review, https://doi.org/10.26599/cvm.2026.9450535, fetched 2026-10-28
[S2] VRP-UDF: Toward Unbiased Learning of Unsigned Distance Functions From Multi-View Images With Volume Rendering Priors., https://doi.org/10.1109/tpami.2026.3653901, fetched 2026-10-27
[S3] DiffRF: Rendering-Guided 3D Radiance Field Diffusion, https://doi.org/10.1109/cvpr52729.2023.00421, fetched 2026-10-26
