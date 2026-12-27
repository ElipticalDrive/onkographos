# Hybrid Explicit-Implicit Representations

Also called: Hybrid Radiance Fields, Explicit-Implicit Hybrid Representations

## Overview
Hybrid explicit-implicit representations combine explicit data structures (such as voxel grids, hash tables, or feature planes) with implicit neural decoders or alternative representations to efficiently reconstruct and render scenes [S1, S2, S3]. This family addresses the computational expense of pure implicit NeRFs and the memory inefficiency or lack of high-frequency detail in pure explicit methods [S2, S3]. By offloading feature retrieval to cheap explicit operations (e.g., interpolation or hashing) and using a neural decoder to map these features to physical properties, these methods achieve a balance between rendering speed and reconstruction quality [S1, S2, S3].

## Shared principles
Not given in the sources.

## Subtopics

### [Hybrid Representation](7846-hybrid-representation.md)
Hybrid Representation is a framework for radiance field optimization that combines explicit feature storage with an implicit decoder to efficiently reconstruct and render scenes, addressing the computational expense of pure implicit NeRFs. It sets itself apart from pure implicit methods by offloading feature retrieval to cheap explicit operations (e.g., interpolation) and from pure explicit methods by using a neural decoder to capture high-frequency details.

### [Hybrid Volume-Mesh Representation](8467-hybrid-volume-mesh-representation.md)
VMesh is a hybrid representation that depicts an object using a textured triangular mesh for primary geometry and an auxiliary sparse volume to capture subtle, thin structures that are difficult to represent with polygons alone. It solves the trade-off between the editing efficiency and compact storage of mesh-based assets and the high-fidelity detail representation of volumetric methods. Unlike methods that use a mesh only for guidance while relying on volume rendering for appearance, VMesh uses the mesh and volume to represent separate geometries, allowing the mesh to be directly rendered for efficient real-time synthesis.

### [Hybrid Multi-Space Module](11712-hybrid-multi-space-module.md)
The Hybrid Multi-Space Module extends grid-based Neural Radiance Field (NeRF) methods to handle scenes with complex light paths, such as reflections and refractions, by decomposing the rendering process into multiple sub-spaces. Unlike pure feature-field approaches that are incompatible with high-performance grid structures, this module integrates a small "Gate" MLP to compute composition weights while using multiple radiance fields (density and color) within the explicit grid backbone. It sets itself apart from siblings like [Hybrid Representation](7846-hybrid-representation.md) by explicitly modeling $K$ distinct radiance fields for sub-spaces rather than just feature fields, enabling accurate rendering of virtual images and refractive surfaces in grid-based frameworks like iNGP and TensoRF.

### [DVGO (Deep Voxel Grids)](12077-dvgo-deep-voxel-grids.md)
DVGO is a hybrid explicit-implicit radiance field representation that accelerates novel view synthesis by replacing the density Multi-Layer Perceptron (MLP) of NeRF with dense 3D voxel grids, while retaining a small MLP for view-dependent color inference. It solves the high querying cost of fully implicit NeRFs, which are too slow for real-time applications, by replacing the density MLP with explicit voxel grids. Unlike its sibling [Hybrid Representation](7846-hybrid-representation.md) which may use sparse structures, DVGO uses dense grids, trading memory for query speed and simpler optimization dynamics, though it remains more susceptible to local minima than pure MLP approaches.

### [MixRT](12401-mixrt.md)
MixRT is a hybrid neural representation designed to enable real-time Neural Radiance Field (NeRF) rendering on edge devices by decomposing the scene into three complementary components: a low-quality triangle mesh for coarse geometry, a view-dependent displacement map for surface calibration, and a compressed NeRF model stored in an Instant-NGP hash table for density and color. It distinguishes itself from other hybrid approaches by explicitly leveraging distinct graphics hardware units—rasterizers, texture mapping units, and SIMD units—via WebGL APIs to bypass the computational bottlenecks of dense ray-marching, achieving real-time frame rates on edge devices.

### [LidaRF Hybrid Representation](12893-lidarf-hybrid-representation.md)
LidaRF is a neural radiance field method for street scenes that fuses explicit LiDAR point cloud features with an implicit hash-based grid representation to improve geometry and rendering quality under sparse and collinear camera trajectories. It differs from prior LiDAR-only NeRF approaches by avoiding low-resolution and incomplete rendering caused by sparse LiDAR coverage and limited field of view; instead, it combines explicit LiDAR geometry with a high-resolution implicit grid.

### [Explicit Stage for Inverse Rendering](13887-explicit-stage-for-inverse-rendering.md)
The Explicit Stage refines a coarse shape and appearance reconstruction obtained from an implicit stage by converting a continuous implicit field into a discrete mesh and jointly optimizing vertex positions and spatially varying BRDF (SVBRDF) maps. Unlike purely implicit methods, this stage uses a mesh-based framework, allowing for better handling of complex light transport and avoiding the stair-case artifacts associated with low-resolution marching cubes in implicit-only approaches.

### [NeRF-Editing](14894-nerf-editing.md)
NeRF-Editing is a method that allows users to perform user-controlled shape deformation on the implicit representation of a scene (NeRF) and synthesizes novel view images of the edited scene without re-training the network. It is the first mesh-based shape deformation method, leveraging explicit representations for scene geometry edits and implicit representations for realistic rendering effects. Unlike EditingNeRF which is limited to color modification or removal of parts, and ObjectNeRF which only supports duplication, movement, or rotation, this method supports substantial shape deformation.

### [Vosh (VOxel-meSH)](15540-vosh-voxel-mesh.md)
Vosh is a hybrid neural rendering representation that combines a voxel grid and a triangle mesh to achieve real-time view synthesis on mobile devices. It addresses the trade-off between voxel rendering quality and mesh rasterization speed by converting portions of the volumetric density field into a surface mesh based on rendering quality differences. Unlike VMesh, which relies on Signed Distance Functions (SDF) and manual hyperparameter tuning, Vosh uses only the implicit volumetric density field, making it suitable for unbounded scenes and complex backgrounds.

#### HybridNeRF SDF Density Formulation
- **Formula:** The density $\sigma_{\text{SDF}}(\mathbf{x})$ is computed as $\beta(\mathbf{x})\Psi(f(\mathbf{x})\beta(\mathbf{x}))$, where $f(\mathbf{x})$ is the signed distance field output, $\beta(\mathbf{x})$ is the surfaceness parameter, and $\Psi$ is the CDF of a standard Laplace distribution [S1]. The Laplace CDF $\Psi(s)$ is defined piecewise: $\frac{1}{2} \exp(-s)$ if $s > 0$, and $1 - \frac{1}{2} \exp(s)$ if $s \leq 0$. Here $s = f(\mathbf{x})\beta(\mathbf{x})$ [S1].
- **Parameter:** $\beta(\mathbf{x}) > 0$ determines the surfaceness of point $\mathbf{x}$, controlling how concentrated the density is around the zero-level set of $f$. It is implemented as a spatially adaptive 512^3 voxel grid queried via nearest-neighbor interpolation [S1].
- **Layout:** Surfaceness field $\beta(\mathbf{x})$ is stored in a 512^3 voxel grid. Values are queried using nearest-neighbor interpolation [S1].

#### MERF
- **Definition:** A volumetric scene representation that achieves real-time rendering of large-scale scenes in a browser by combining a sparse feature grid and high-resolution 2D feature planes, with a lossless baking procedure to convert the optimized parameterization into a fast rendering format [S2]. MERF uses a unified radiance field representation with two different underlying parameterizations: one for optimization (NGP hash grid) and one for rendering (baked binary occupancy grid and triplanes) [S2].
- **Step:** During optimization, use the NGP hash grid structure to compress the parameterization, allowing for differentiable sparsification and providing an inductive bias that aids convergence [S2]. After optimization, query the recovered NGP to explicitly bake out the MERF and create a binary occupancy grid to accelerate rendering [S2].
- **Number:** MERF achieves better image quality for the same amount of compression as SNeRG++, matching the output of a SNeRG++ model that is over 17x larger [S2].
- **Comparison:** Compared to TensoRF, MERF speeds up query time by removing the need for matrix multiplication and halves memory bandwidth consumption [S2].

#### Hybrid Scene Representation (HSR)
- **Definition:** A scene representation that decomposes the scene into foreground and background, using efficient voxel-grid representations to query density and color embeddings directly, avoiding computationally intensive MLP inference for density [S3].
- **Step:** Decompose the scene into foreground and background based on points' relative positions to a foreground bounding box [S3]. For background locations, query two 4D grids, $G_{bg}^{(den)}$ and $G_{bg}^{(rgb)}$, using the normalized position $x'$ to obtain density $\sigma$ and feature $f^{(rgb)}$ [S3]. Normalize the input position $x$ to $x'$ using the infinity norm $r = ||x||_\infty$, where $x'_k = x_k / r$ for $k \in \{1, 2, 3\}$ [S3].
- **Parameter:** The background grids $G_{bg}$ share the same number of levels $L$ and output dimensions $C$ with the foreground grids $G_{fg}$ [S3].
- **Comparison:** Unlike NGP which uses multi-scale hash grids for both density and color (leading to hash collisions and MLP overhead in large scenes), HSR uses explicit voxel grids for density to save computation and memory [S3].

## Background
Hybrid explicit-implicit representations emerged as a response to the limitations of pure Neural Radiance Fields (NeRFs) [G]. Pure implicit NeRFs require repeated evaluation of Multi-Layer Perceptrons (MLPs) for every sample point, which can be computationally expensive [G]. Conversely, pure explicit methods like dense voxel grids can require excessive memory for high-resolution grids [G].

The foundational idea of combining explicit storage with implicit decoding was popularized by methods such as DVGO (Deep Voxel Grids) [S2, S3] and Instant-NGP [S1, S2], which demonstrated that replacing the density MLP with a voxel grid could significantly accelerate training and rendering. Subsequent works expanded this paradigm to include hybrid mesh-volume representations (VMesh, Vosh) for real-time editing and mobile rendering [S1, S2], multi-space modules for complex light transport [S1], and specialized variants for LiDAR integration [S1] and inverse rendering [S1]. The family continues to evolve with techniques like MERF and HSR focusing on memory efficiency and large-scale scene reconstruction [S2, S3].

## Sources
[S1] HybridNeRF: Efficient Neural Rendering via Adaptive Volumetric Surfaces, https://doi.org/10.1109/cvpr52733.2024.01858, fetched 2026-10-26
[S2] MERF: Memory-Efficient Radiance Fields for Real-time View Synthesis in Unbounded Scenes, https://doi.org/10.1145/3592426, fetched 2026-10-26
[S3] Lightning NeRF: Efficient Hybrid Scene Representation for Autonomous Driving, https://doi.org/10.1109/icra57147.2024.10611130, fetched 2026-10-27
