# Voxel-based Representation


## Overview
Voxel-based Representation replaces the continuous coordinate-to-radiance mapping of standard Neural Radiance Fields (NeRF) with a discrete 3D grid (voxel volume) that stores features, density, or color values directly [S1]. Unlike continuous implicit representations, this family relies on spatial locality and grid structures, enabling acceleration via sparse data structures, convolutional operations, or direct rasterization [G].

## Shared principles
The family shares the fundamental mechanism of discretizing the 3D scene space into a regular or hierarchical grid [G]. The core difference from the parent [Neural Radiance Fields](4972-neural-radiance-fields.md) is the storage medium: instead of a function $f_{\theta}(\mathbf{x}, \mathbf{d})$, the scene is represented by a tensor $V$ where values are accessed via spatial coordinates [G].

The rendering process typically involves:
1.  **Grid Storage:** Storing attributes (density $\sigma$, color $\mathbf{c}$, or latent features $\mathbf{f}$) in a 3D array $V \in \mathbb{R}^{H \times W \times D \times C}$ [G].
2.  **Ray Sampling:** Sampling points $\mathbf{x}_i$ along the ray $\mathbf{r}$ within the grid bounds [G].
3.  **Interpolation:** Retrieving values from the grid using trilinear interpolation (for dense grids) or nearest-neighbor lookup (for sparse/voxel-based methods) [G].
4.  **Integration:** Computing the final color using the standard volume rendering equation:
    $$
    \hat{C}(\mathbf{r}) = \sum_{i=1}^N T_i (1 - \exp(-\sigma_i \delta_i)) \mathbf{c}_i
    $$
    where $\sigma_i$ and $\mathbf{c}_i$ are obtained from the grid [G].

Key variations include:
*   **Dense vs. Sparse:** Using full 3D arrays vs. sparse structures (e.g., hash tables, octrees) to handle large scenes or high frequencies [G].
*   **Feature vs. Direct:** Storing raw density/color vs. latent features that are decoded by a small MLP [G].
*   **Differentiability:** Maintaining differentiability through interpolation and grid updates to allow gradient-based optimization [G].

## Subtopics

### [FastNeRF](7183-fastnerf.md)
Accelerates NeRF by factorizing the radiance field into position and direction components, caching outputs in sparse grids to replace MLP evaluations with lookups.

### [C-NeRF](7275-c-nerf.md)
Uses a 3D CNN to generate dense feature volumes, replacing the MLP with convolutional layers to capture local spatial correlations.

### [V4D (Voxel for 4D Novel View Synthesis)](8762-v4d-voxel-for-4d-novel-view-synthesis.md)
Models 4D dynamic scenes using separate density and texture voxel grids with look-up table refinement, avoiding canonical space requirements.

### [RenderNet](10878-rendernet.md)
A differentiable CNN that renders 2D images from 3D voxel grids by jointly learning visibility and shading, bypassing explicit ray casting.

### [ExBluRF](11440-exblurf.md)
Reconstructs sharp scenes from motion-blurred images by optimizing voxel-based radiance fields along Bézier camera trajectories.

### [Part-based MHE-augmented NeRF](11665-part-based-mhe-augmented-nerf.md)
Decomposes dynamic human bodies into parts, each with its own MHE-augmented voxel network for efficient deformation and rendering.

### [Object-NeRF](11987-object-nerf.md)
Separates scene and object components using a hybrid voxel-MLP approach, enabling object editing and composition.

### [VoxGRAF](12633-voxgraf.md)
A 3D-aware GAN using a sparse voxel grid generator for fast, consistent image synthesis without per-pixel MLP queries.

### [Voxel-based Gaussian Splatting](13071-voxel-based-gaussian-splatting.md)
Places fixed 3D Gaussians on a voxel grid for CT volume extraction, removing view-dependent color to stabilize optimization.

### [Gaussian Voxel Kernel Functions (GVKF)](13979-gaussian-voxel-kernel-functions-gvkf.md)
Uses a sparse voxel grid to implicitly manage Gaussian primitives via kernel regression, enabling dynamic subdivision and mesh extraction.

### [3D Gaussian Particle Approximation of VDB Datasets](14723-3d-gaussian-particle-approximation-of-vdb-datasets.md)
Converts OpenVDB volumes to non-overlapping 3D Gaussians for memory-efficient rendering with LOD support.

### [Global Scene Generator (GSN)](16709-global-scene-generator-gsn.md)
Synthesizes large scenes by decomposing them into local regions using a 2D grid of latent codes that modulate local radiance fields.

### [Neural Voxel Renderer (NVR)](17197-neural-voxel-renderer-nvr.md)
Extends voxel rendering with splatting and neural re-rendering networks to preserve high-frequency textures and complex lighting.

### Voxel-based Novel View Synthesis
- **Definition:** A method involving taking a set of images as input to a network, which predicts a discrete volumetric representation [S1].
- **Pitfall:** These models have poor scaling properties with regards to memory usage, because they grow cubically with spatial resolution [S1].

## Background
Voxel-based representations predate NeRF, originating from early 3D reconstruction and neural rendering techniques that discretized space into grids [S1].

## Sources
[S1] Vision-based Neural Scene Representations for Spacecraft, https://doi.org/10.1109/cvprw53098.2021.00228, fetched 2026-10-26
