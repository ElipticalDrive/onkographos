# Hash-based encoding
## Overview
Hash-based encoding maps 3D spatial coordinates to a compact hash table to store volumetric or neural features, eliminating the need to store empty cells [G]. It sets itself apart from [SparseGrid](904-sparsegrid.md) and [Octree](18524-octree.md) by avoiding tree traversal overhead and pointer indirection, offering higher memory density and faster access for static or semi-static scenes [G].
## Shared principles

## Subtopics

### [Hash Grids](936-hash-grids.md)
Hash Grids are a sparse data structure method that maps 3D spatial coordinates to a compact hash table to store volumetric or neural features, eliminating the need to store empty cells. Unlike dense voxel grids, which waste memory on empty space, Hash Grids use a perfect hash function (typically via row displacement compression) to achieve constant-time $O(1)$ lookup for non-empty regions. This method sets itself apart from [SparseGrid](904-sparsegrid.md) and [Octree](18524-octree.md) by avoiding tree traversal overhead and pointer indirection, offering higher memory density and faster access for static or semi-static scenes.

### [Hash Grid Loss](2093-hash-grid-loss.md)
Hash Grid Loss is a differentiable regularization term used during the training of neural volume representations that utilize sparse hash grid structures. It estimates the bit consumption of the binary hash grid by modeling the frequency of its values, allowing the network to optimize the rate-distortion trade-off directly during gradient descent. It sets itself apart from sibling methods like [Entropy Loss](2114-entropy-loss.md) by specifically targeting the binary mask or hash table component of the sparse structure, whereas entropy loss typically models the continuous or quantized anchor attributes.

### [Instant Neural Graphics Primitives (Instant NGP)](8637-instant-neural-graphics-primitives-instant-ngp.md)
Instant Neural Graphics Primitives (Instant NGP) is a high-performance neural radiance field method that drastically accelerates training and rendering by replacing the large, deep Multi-Layer Perceptron (MLP) of Vanilla NeRF with a compact architecture using multi-resolution learnable hash grids. It solves the bottleneck of slow convergence and high memory usage in implicit neural representations by explicitly encoding spatial information into a hierarchy of hash tables, allowing for real-time rendering and training in seconds to minutes. Unlike its siblings [SparseGrid](904-sparsegrid.md) and [Hash Grids](936-hash-grids.md) which may use static or simpler hashing, Instant NGP specifically employs a learned parametric multi-resolution hash encoding trained simultaneously with the rendering MLP, combined with advanced ray marching techniques like empty space skipping.

## Background
Hash-based encoding in volume rendering originated from the need to efficiently represent sparse 3D data without the overhead of tree structures [G]. The concept of using hash tables for sparse voxel occupancy was introduced in [G]. The application of multi-resolution hash grids to neural radiance fields was popularized by [Instant Neural Graphics Primitives (Instant NGP)](8637-instant-neural-graphics-primitives-instant-ngp.md), which demonstrated significant improvements in training speed and rendering resolution compared to previous implicit neural representations [G].
## Sources
