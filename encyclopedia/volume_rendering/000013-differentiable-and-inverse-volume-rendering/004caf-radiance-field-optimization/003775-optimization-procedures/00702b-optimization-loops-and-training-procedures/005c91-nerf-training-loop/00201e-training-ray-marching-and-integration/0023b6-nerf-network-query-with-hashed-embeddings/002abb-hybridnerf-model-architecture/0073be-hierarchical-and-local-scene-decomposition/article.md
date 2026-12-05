# Hierarchical and Local Scene Decomposition


## Overview
This family decomposes a 3D scene into multiple local representations instead of a single global function, addressing memory and convergence limits for large-scale or long-sequence scenes [20286-nerf-with-local-neural-fields-nerflets.md, 21737-incremental-implicit-scene-representation.md]. It differs from global NeRFs by evaluating only small local networks or grids within spatial partitions, enabling efficient reconstruction and editing [20286-nerf-with-local-neural-fields-nerflets.md, 21737-incremental-implicit-scene-representation.md].

## Shared principles
The family shares the mechanism of decomposing a 3D scene into a set of local representations rather than a single global function [G]. Each local representation maintains its own spatial parameters (position, orientation, extent) and a local neural network or feature grid [G]. Query points are transformed into the local coordinate frame of each contributing field using its center, rotation, and scale [G]. Outputs from active local fields are aggregated to compute density and color, followed by standard volume rendering integration [G].

## Subtopics

### [NeRF with Local Neural Fields (Nerflets)](20286-nerf-with-local-neural-fields-nerflets.md)
Represents a scene as an irregular set of local neural radiance fields, where each "nerflet" maintains its own pose, extent, and miniature MLP [20286-nerf-with-local-neural-fields-nerflets.md]. It differs from siblings by optimizing a fixed set of local fields jointly using only 2D image and panoptic segmentation supervision, enabling efficient, scalable, and editable scene representation [20286-nerf-with-local-neural-fields-nerflets.md]. Choose it for structured, editable scene reconstruction with semantic and instance outputs.

### [Incremental Implicit Scene Representation](21737-incremental-implicit-scene-representation.md)
Reconstructs large-scale scenes by dynamically allocating local radiance fields as the camera moves, using a sliding window of frames [21737-incremental-implicit-scene-representation.md]. It differs from Nerflets by using a strictly sequential, incremental registration process where previous fields are frozen once the camera exits their spatial bounds, and employs Vector-Matrix decomposition for feature grids to reduce space complexity [21737-incremental-implicit-scene-representation.md]. Choose it for long-sequence or large-scale monocular reconstruction.

### Adaptive Voronoi NeRFs
A technique presented by Elsner et al. that enhances efficiency by employing Voronoi diagrams to partition the scene into cells [S1]. These cells are subsequently subdivided to effectively capture and represent intricate details, leading to improved performance and accuracy [S1].

## Background
The concept of decomposing scenes into local fields emerged to address the scalability limits of global NeRFs [G]. Elsner et al. introduced Adaptive Voronoi NeRFs to improve efficiency through spatial partitioning [S1]. Concurrently, methods like Nerflets and Incremental Implicit Scene Representation were developed to handle large-scale environments and long sequences by avoiding the optimization of a single monolithic network, thereby reducing memory usage and improving convergence [20286-nerf-with-local-neural-fields-nerflets.md, 21737-incremental-implicit-scene-representation.md].

## Sources
[S1] A Critical Analysis of NeRF-Based 3D Reconstruction, https://doi.org/10.3390/rs15143585, fetched 2026-10-26
