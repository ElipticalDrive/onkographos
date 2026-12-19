# Explicit Mesh and Surface Reconstruction


## Overview
This family of methods extracts or optimizes an explicit polygonal mesh representation from implicit neural radiance fields or signed distance functions (SDFs), enabling real-time rendering and standard geometric processing [G]. Unlike sibling methods that rely on dense volumetric integration or deformable voxel anchors, explicit reconstruction directly maps neural outputs to triangle meshes, often using density thresholding or distillation strategies [18147-neural-duplex-radiance-fields-ndrf.md].

## Shared principles
Shared principles are defined in [Surface and SDF-Based Representations](18411-surface-and-sdf-based-representations.md).

## Subtopics

### [Neural Deformable Anchor (NeuDA)](18140-neural-deformable-anchor-neuda.md)
NeuDA is a neural implicit representation for high-fidelity surface reconstruction that replaces learnable feature vectors at voxel vertices with optimized 3D positions (anchors) to adaptively encode local geometry [18140-neural-deformable-anchor-neuda.md]. It solves the limitation of standard voxel grids where uniformly distributed features fail to capture small structures with complicated topologies by allowing anchors to move from grid corners to the vicinity of abrupt geometry-changing areas [18140-neural-deformable-anchor-neuda.md]. Unlike Instant-NGP which uses multi-resolution hash encoding and may suffer from hash collision, NeuDA uses hierarchical voxel grids with deformable anchors [18140-neural-deformable-anchor-neuda.md]. Choose this method when high-fidelity reconstruction of complex topologies is required and computational resources allow for anchor optimization [G].

### [Neural Duplex Radiance Fields (NDRF)](18147-neural-duplex-radiance-fields-ndrf.md)
Neural Duplex Radiance Fields (NDRF) is a method for distilling a pretrained Neural Radiance Field (NeRF) into a mesh-based representation that enables real-time view synthesis [18147-neural-duplex-radiance-fields-ndrf.md]. It solves the high computational cost of NeRF rendering by replacing dense volumetric sampling with a "duplex" interval defined by two ray-surface intersections on a proxy mesh, aggregating radiance features via a shallow convolutional network (CNN) rather than a deep MLP [18147-neural-duplex-radiance-fields-ndrf.md]. Unlike its sibling [Neural Deformable Anchor (NeuDA)](18140-neural-deformable-anchor-neuda.md) which uses deformable anchors, NDRF relies on a static two-layer mesh extracted from the source NeRF, serving as a post-processing step that requires no retraining of the original scene [18147-neural-duplex-radiance-fields-ndrf.md]. Choose this method when real-time rendering of an already trained NeRF is needed without retraining from scratch [G].

### Explicit Mesh Reconstruction from Neural Fields
#### definition
- [S1] An algorithm to extract an explicit 3D mesh representation from the implicit neural radiance field learned by CodeNeRF, allowing for 3D reconstruction from a single input image.
#### step
- [S1] Feed the center coordinates of a 256^3 voxel grid to the CodeNeRF MLP to obtain volume density values σ.
- [S1] Apply the Marching Cubes algorithm to the volume density values σ to find mesh vertices.
- [S1] Cast rays along the vertex normals of the generated mesh to associate colors to the vertices.

## Background
CodeNeRF introduced the direct extraction of meshes from disentangled neural fields for single-image reconstruction [S1]. Subsequent methods like NDRF focused on distilling pretrained NeRFs into mesh-based proxies for real-time rendering, while NeuDA improved geometric fidelity through deformable anchor grids [18140-neural-deformable-anchor-neuda.md, 18147-neural-duplex-radiance-fields-ndrf.md].

## Sources
[S1] CodeNeRF: Disentangled Neural Radiance Fields for Object Categories, https://doi.org/10.1109/iccv48922.2021.01271, fetched 2026-10-26
