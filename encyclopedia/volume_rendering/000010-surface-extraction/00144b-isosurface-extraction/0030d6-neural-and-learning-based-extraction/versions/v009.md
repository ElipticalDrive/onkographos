# Neural and Learning-based Extraction
## Overview
This family extracts explicit triangle meshes from implicit representations (e.g., SDFs, occupancy fields, NeRFs) using neural networks or differentiable optimization, distinguishing itself from static siblings like [Marching Cubes](23845-marching-cubes.md) and [Dual Contouring 2D](3668-dual-contouring-2d.md) by optimizing vertex positions, grid deformations, or extraction thresholds to minimize geometric or rendering losses [G].
## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid (Cartesian, octree, or tetrahedral) where each cell contains scalar values or occupancy states at its vertices or centers [G].
## Subtopics

### [MISE (Meshing Isosurfaces by Extracting)](977-mise-meshing-isosurfaces-by-extracting.md)
MISE generates a 3D mesh from a trained Differentiable Volumetric Rendering (DVR) model by querying an implicit occupancy field using an adaptive resolution strategy. It avoids the computational cost of evaluating the field on a uniform high-resolution grid. Choose this method when memory is constrained and the implicit field is expensive to evaluate, as it focuses queries only on active regions near the isosurface.

### [FlexiCubes](3669-flexicubes.md)
FlexiCubes is a differentiable mesh optimization representation that extracts a triangle mesh from a scalar function on a grid via Dual Marching Cubes, using three additional sets of learnable parameters to position vertices, split quads, and deform the grid. It solves the problem of extracting high-quality, manifold triangle meshes from implicit fields that can be optimized using gradient-based methods for geometric, visual, or physical objectives. Unlike standard Dual Marching Cubes, which uses fixed centroids, FlexiCubes introduces learnable interpolation and splitting weights, allowing the mesh to adapt to complex features while maintaining topological robustness. Choose this method when joint optimization of geometry and appearance is required, or when strict manifold guarantees are needed during training.

### [Ground Truth Generation for Neural Marching Cubes](3820-ground-truth-generation-for-neural-marching-cubes.md)
This method prepares training data for Neural Marching Cubes (NMC) by converting raw 3D meshes into structured ground truth arrays that encode local topological cases and optimized vertex positions. It solves the problem of generating accurate, differentiable targets for a 3D convolutional neural network to predict mesh topology and geometry, replacing isolated cube processing with learned contextual dependencies. Unlike [MISE](977-mise-meshing-isosurfaces-by-extracting.md) which optimizes vertex positions directly during training, or [FlexiCubes](3669-flexicubes.md) which uses a differentiable parameterization, this method pre-computes optimal vertex positions via Chamfer distance minimization to create a static ground truth dataset for supervised learning. Choose this method when training a supervised CNN for fast inference mesh extraction.

### [Differentiable Marching Cubes](9774-differentiable-marching-cubes.md)
Differentiable Marching Cubes (DiffMC) is a differentiable isosurface extraction method that extracts meshes from scalar fields, typically Signed Distance Fields (SDFs), by dynamically adjusting surface representation through gradient-based optimization of per-cube weight parameters and a deformable grid. It builds on [Isosurface extraction](30-isosurface-extraction.md) and distinguishes itself from siblings like [MISE](977-mise-meshing-isosurfaces-by-extracting.md) and [FlexiCubes](3669-flexicubes.md) by supporting multiple fitting modes (`learn` and `gradient`) and explicitly optimizing grid geometry and weights to fit target scalar values. Unlike [DMTet](3669-flexicubes.md) (often grouped with Tet-based methods), DiffMC generates significantly smoother surfaces and mitigates zigzag artifacts when extracting from density fields. Choose this method when extracting from noisy density fields or when a differentiable gradient approximation is preferred over full parameter optimization.

### [Mesh Extraction from NeRF](12441-mesh-extraction-from-nerf.md)
Mesh Extraction from NeRF converts a trained Neural Radiance Field (NeRF) into an explicit triangle mesh by treating the network's volume density output as a scalar field, extracting the isosurface via the Marching Cubes algorithm, and coloring the resulting vertices using the NeRF's color prediction. It differs from sibling methods like [MISE](977-mise-meshing-isosurfaces-by-extracting.md) and [FlexiCubes](3669-flexicubes.md) by operating directly on the raw density field $\sigma$ rather than a learned Signed Distance Field (SDF) or a differentiable parametric representation, making it a post-processing step rather than a joint optimization objective. Choose this method for standard NeRF-to-mesh conversion where joint optimization is not required.

### [Batched Marching Cubes SDF Extraction](13278-batched-marching-cubes-sdf-extraction.md)
Extracts a 0-level isosurface from a voxelized Signed Distance Function (SDF) grid using the Marching Cubes algorithm, specifically designed to handle dense grid evaluation without causing GPU Out-Of-Memory (OOM) errors. It differs from standard Marching Cubes by decoupling the neural network inference step from the mesh generation step, processing the grid points in fixed-size batches. Choose this method when evaluating large SDF grids on GPUs with limited memory.

### [Position Initialization via NeRF Tri-Plane](16381-position-initialization-via-nerf-tri-plane.md)
This method initializes the positions of 3D Gaussians for a generative decoder by extracting geometric priors from a pre-trained 3D GAN's NeRF renderer, specifically its tri-plane features. It solves the problem of establishing valid Gaussian locations without iterative pruning or cloning during training, which is incompatible with single-forward-pass decoders. Choose this method when initializing 3D Gaussian Splatting or similar point-based representations from a NeRF.

### [Uncertainty Propagation for Iso-Surface Extraction](18667-uncertainty-propagation-for-iso-surface-extraction.md)
Uncertainty Propagation (UP) is a hierarchical iso-surface extraction method for Implicit Neural Representations (INRs) that estimates the output distribution of the network to predict active cells in a kd-tree, thereby skipping inactive nodes to reduce computation time. It sets itself apart from dense reconstruction and Range Analysis (RA) baselines by modeling the INR output as a Gaussian distribution derived from propagated uncertainty, allowing for a "soft" bound that balances extraction speed against the risk of missing iso-surface components. Choose this method when extracting from large-scale INRs where dense evaluation is prohibitive.

### Fuzzy Metaballs to Mesh Export

### definition
- A pipeline to convert a Fuzzy Metaballs algebraic surface model into a polygonal mesh by optimizing the extraction threshold against silhouette fidelity [S1].

### step
- 1. Define a sample set of camera views. 2. Initialize an isosurface threshold level for the Fuzzy Metaballs field. 3. Run Marching Cubes on the field to generate a mesh. 4. Compute silhouette masks for both the original Fuzzy Metaballs model and the extracted mesh across the sample views. 5. Optimize the isosurface threshold level to minimize the difference between the two silhouette sets [S1].

### parameter
- `isosurface threshold level`: scalar value controlling the extracted surface density; optimized via gradient-based or black-box optimization to match silhouettes. `sample set of views`: collection of camera poses and intrinsics used to render silhouettes for the optimization objective; typically a small subset of frames [S1].

### comparison
- Differs from fixed-threshold extraction by dynamically adjusting the threshold via optimization, preserving silhouette fidelity at the cost of an extra optimization step [S1].

### usage
- Used in experiments to compare Fuzzy Metaballs against equivalent mesh (170 faces, 85 vertices) and point cloud (430 points) representations [S1].

### Proxy Surface Generation

### step
- Generate the proxy surface using the Marching Cubes algorithm, typically corresponding to the exterior material exposed through the transfer function [S2, unofficial]. To minimize texture popping artifacts when using proxy geometry with clipping planes or pronounced concavities, double the number of key views [S2, unofficial].

### parameter
- `Isovalue selection`: Isovalues that closely match the outermost surface specified by the transfer function produce the best results [S2, unofficial]. `Key view displacement`: A displacement of four degrees eliminates most popping artifacts for good surface proxies [S2, unofficial].

### pitfall
- Poor geometric approximation of the interior surface (e.g., when using clipping planes) leads to jumping of features, known as texture popping [S2, unofficial].

## Background
The integration of neural networks into isosurface extraction emerged from the need to bridge the gap between implicit neural representations (like NeRFs and INRs) and explicit mesh formats [G]. Traditional methods like [Marching Cubes](23845-marching-cubes.md) struggle with the noise and non-SDF nature of raw neural outputs [G]. Early approaches applied Marching Cubes directly to density fields [G]. Subsequent developments introduced differentiability, allowing mesh extraction to be part of the training loop [G]. These methods are widely used in 3D reconstruction, neural rendering, and geometric deep learning pipelines [G].

## Sources
[S1] Approximate Differentiable Rendering with Algebraic Surfaces, https://doi.org/10.1007/978-3-031-19824-3_35, fetched 2026-10-26
[S2] Image-Based Volume Rendering with Opacity Light Fields, https://publications.sci.utah.edu/publications/SCITechReports/UUSCI-2005-002.pdf, fetched 2026-10-29 (unofficial)
