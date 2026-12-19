# Hierarchical Grid Optimization
## Overview
Hierarchical Grid Optimization is a family of differentiable volume rendering methods that represent scenes using discrete 3D voxel grids or hierarchical grid structures to store parameters like density, color, and features [G]. These methods optimize grid parameters directly from input images, bypassing large implicit neural networks, and set themselves apart from flat grid methods like [Plenoxels](7440-plenoxels.md) by using hierarchical tree structures for adaptive resolution and memory efficiency [G].
## Shared principles
Builds on [Radiance-field optimization](44-radiance-field-optimization.md) [G]. All methods in this family represent the scene using discrete 3D voxel grids or hierarchical grid structures to store parameters such as volume density, color, and features [G]. These parameters are optimized directly from input images, bypassing the need for training large implicit neural networks [G]. The forward rendering model evaluates the volume rendering equation along camera rays, integrating density and color samples to produce pixel colors [G]. Gradients are propagated back through the differentiable rendering operator to update the voxel grid values [G].
## Subtopics

### [PlenOctree Optimization](1291-plenoctree-optimization.md)
PlenOctree Optimization is a post-processing stage that refines a pre-constructed sparse voxel octree by back-propagating gradients through the differentiable volume rendering equation to minimize rendering error. Unlike [PlenOctree Conversion](1359-plenoctree-conversion.md), which constructs the initial sparse representation from a trained neural field, this method fine-tunes the existing tree structure and its stored coefficients. It incorporates structural refinement of the tree topology, consisting of merging, splitting, and culling leaf nodes to optimize resource allocation. Choose this when you need to refine an existing octree representation for better geometric fidelity or dynamic scenes.

### [Sparse Voxel Grid Optimization](2568-sparse-voxel-grid-optimization.md)
Sparse Voxel Grid Optimization is a differentiable volume rendering method that represents a scene as an adaptive octree of sparse voxels, optimizing density and color attributes directly in grid memory rather than through a neural network. It solves the high memory overhead and slow convergence of MLP-based NeRFs by combining sparse voxel rasterization with adaptive subdivision. Unlike PlenOctree Optimization, which uses octrees primarily for compression and hierarchical storage of pre-trained features, this method actively grows and prunes the voxel structure during training to match scene complexity, enabling real-time rendering speeds comparable to 3D Gaussian Splatting while maintaining higher geometric fidelity. Choose this for real-time novel view synthesis and mesh reconstruction from scratch.

### [Multi-scale Neural Field Reconstruction](7437-multi-scale-neural-field-reconstruction.md)
Multi-scale Neural Field Reconstruction is a framework that constructs pyramid-structured encoding volumes to provide geometric information at all scales for Neural Radiance Fields (NeRF). It addresses the limitation of single-scale volumes in scenes with diverse object sizes, where low-resolution volumes capture large structures and high-resolution volumes focus on small-scale details. Unlike standard single-scale approaches, it reconstructs density and radiance fields separately using multi-scale geometric information acquired during training, combining fields from all scales for final view synthesis. Choose this for scenes with significant scale variation where single-resolution grids fail to capture both global structure and local detail.

### [Plenoxels](7440-plenoxels.md)
Plenoxels is an explicit volumetric radiance field representation that replaces the multilayer perceptron (MLP) used in NeRF with a sparse 3D voxel grid storing density and spherical harmonic (SH) coefficients. It solves the problem of slow training and inference in neural radiance fields by eliminating neural network evaluation, allowing for direct data access and gradient-based optimization of grid parameters. It sets itself apart from its parent [Hierarchical Grid Optimization](1414-hierarchical-grid-optimization.md) by using a flat (or sparsely indexed) explicit grid rather than a hierarchical tree structure, and from [PlenOctree Optimization](1291-plenoctree-optimization.md) by employing trilinear interpolation for continuous values instead of piecewise constant voxel values. Choose this for fast, high-quality static scene rendering where memory is managed via sparsity but hierarchical traversal is not required.

### [PlenOctree Compression with Modified Training and Sparsity](11443-plenoctree-compression-with-modified-training-and-sparsity.md)
This method reduces the storage size of PlenOctree models by modifying the NeRF-SH training loss to optimize sparsity and compressing the resulting voxelized point cloud attributes. It differs from the original PlenOctree method by using a Cauchy loss instead of the standard sparsity loss, adding total variation regularization, using half-pixel ray offsets, and performing post-thresholding fine-tuning. Choose this when model size and bandwidth are critical constraints, and you can afford the additional training complexity for compression.

### [Bilateral Grid Optimization](12186-bilateral-grid-optimization.md)
Bilateral Grid Optimization is a post-processing technique that refines rendered images or depth maps by optimizing a learnable bilateral grid. It is distinguished from sibling methods like [PlenOctree Optimization](1291-plenoctree-optimization.md) and [Sparse Voxel Grid Optimization](2568-sparse-voxel-grid-optimization.md) by its reliance on a differentiable, grid-based parameterization of the refinement operator rather than direct optimization of scene geometry or radiance fields. Choose this for image-space refinement of artifacts or noise in rendered outputs.

### Baking Neural Fields (SNeRG)
- [S1, unofficial] Uses a hierarchical data structure: coarsest level is a $(N / B)^3$ resolution dense voxel grid pointing to blocks of a size-$B^3$ dense voxel grid, making use of sparsity while keeping data contiguous.
- [S1, unofficial] Decomposes an image into diffuse color (view-independent) and specularity (view-dependent) so the inference network handles a simple task.
- [S1, unofficial] Computes weighted sum of intermediate features and then evaluates color per pixel, significantly reducing the number of feed forward passes compared to evaluating color per 3D sample.
- [S1, unofficial] Octrees' intermediate non-leaf nodes and tree traversals incur significant memory and time overhead, which this method avoids by using a coarse dense grid pointing to contiguous blocks instead.

### 3D Voxel Warmup Stage
- [S2, unofficial] Optimize 3D density grids $F_{t=1} \in \mathbb{R}^{N_x \times N_y \times N_z}$ using images from $t=1$ and subsequent timestamps.
- [S2, unofficial] Train module $f_{\xi'}$ to capture forward deformation field $\Delta x'_{1 \to t}$ using Cycle Loss.
- [S2, unofficial] Train bi-directional dynamics ($f_{\xi'}, f_{\psi}$) and non-compositional renderer $N_{\phi'}$ based on $F_{t=1}$.
- [S2, unofficial] Warmup Objective: $L_{Warm} = \sum_{t=1}^T (L_{Render} + \alpha_p L_{Point} + \alpha_e L_{Ent} + \alpha_c L_{Cyc})$.
- [S2, unofficial] Hyperparameters: Values adopted from Liu et al., 2022.

## Background
Not given in the sources.

## Sources
[S1] Faster Neural Radiance Fields Inference — Chris Choy, https://chrischoy.org/posts/nerfs/, fetched 2026-10-29 (unofficial)
[S2] DynaVol: Unsupervised Learning for Dynamic Scenes through Object-Centric Voxelization, https://doi.org/10.48550/arxiv.2305.00393, fetched 2026-10-26 (unofficial)
