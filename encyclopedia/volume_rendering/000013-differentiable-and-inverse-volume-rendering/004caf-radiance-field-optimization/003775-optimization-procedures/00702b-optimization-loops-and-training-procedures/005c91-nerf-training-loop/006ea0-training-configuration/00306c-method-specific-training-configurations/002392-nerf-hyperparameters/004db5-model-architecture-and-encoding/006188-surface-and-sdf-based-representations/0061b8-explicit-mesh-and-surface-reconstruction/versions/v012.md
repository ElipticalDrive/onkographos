# Explicit Mesh and Surface Reconstruction


## Overview
Explicit Mesh and Surface Reconstruction covers methods that convert implicit neural radiance fields or signed distance functions into explicit polygonal mesh representations [G]. This solves the problem of high computational cost and lack of geometric interpretability inherent in volumetric ray-marching, enabling real-time rendering and standard 3D processing [G]. Unlike sibling methods that refine the implicit representation itself (e.g., [I2-SDF](18170-i2-sdf.md) or [NeuralUDF](20281-neuraludf.md)), this family focuses on extracting or learning an explicit geometry proxy [G].

## Shared principles
Builds on [Surface and SDF-Based Representations](18411-surface-and-sdf-based-representations.md) for the underlying implicit field representation [G].

## Subtopics

### [Neural Deformable Anchor (NeuDA)](18140-neural-deformable-anchor-neuda.md)
NeuDA is a neural implicit representation for high-fidelity surface reconstruction that replaces learnable feature vectors at voxel vertices with optimized 3D positions (anchors) to adaptively encode local geometry. It solves the limitation of standard voxel grids where uniformly distributed features fail to capture small structures with complicated topologies. Unlike [Instant-NGP](18147-instant-ngp.md) which uses multi-resolution hash encoding and may suffer from hash collision, NeuDA uses hierarchical voxel grids with deformable anchors. Choose it when adaptive spatial encoding is required for complex topologies.

### [Neural Duplex Radiance Fields (NDRF)](18147-neural-duplex-radiance-fields-ndrf.md)
Neural Duplex Radiance Fields (NDRF) is a method for distilling a pretrained Neural Radiance Field (NeRF) into a mesh-based representation that enables real-time view synthesis. It solves the high computational cost of volumetric sampling by replacing hundreds of ray-marching steps with two ray-surface intersections on a "duplex" mesh. Unlike standard surface extraction which suffers from density field inaccuracies, NDRF learns aggregated radiance information from the interval between two mesh layers, and uses a shallow convolutional network (CNN) instead of a deep MLP to predict view-dependent colors. Choose it for real-time rendering from pretrained volumetric models.

### Explicit Mesh Reconstruction from Neural Fields
**Definition**
An algorithm to extract an explicit 3D mesh representation from the implicit neural radiance field learned by CodeNeRF, allowing for 3D reconstruction from a single input image [S1].

**Steps**
1. Feed the center coordinates of a $256^3$ voxel grid to the CodeNeRF MLP to obtain volume density values $\sigma$ [S1].
2. Apply the Marching Cubes algorithm to the volume density values $\sigma$ to find mesh vertices [S1].
3. Cast rays along the vertex normals of the generated mesh to associate colors to the vertices [S1].

## Background
Explicit mesh extraction from neural fields originated to provide geometric interpretability and enable standard graphics pipelines for neural radiance fields [G]. CodeNeRF introduced the concept of disentangling shape and appearance to facilitate single-image 3D reconstruction via explicit mesh extraction [S1]. Subsequent methods extended this paradigm by learning explicit mesh features directly from pretrained volumetric fields to enable real-time synthesis [G], as detailed in [Neural Duplex Radiance Fields (NDRF)](18147-neural-duplex-radiance-fields-ndrf.md) and [Neural Deformable Anchor (NeuDA)](18140-neural-deformable-anchor-neuda.md).

## Sources
[S1] CodeNeRF: Disentangled Neural Radiance Fields for Object Categories, https://doi.org/10.1109/iccv48922.2021.01271, fetched 2026-10-26
