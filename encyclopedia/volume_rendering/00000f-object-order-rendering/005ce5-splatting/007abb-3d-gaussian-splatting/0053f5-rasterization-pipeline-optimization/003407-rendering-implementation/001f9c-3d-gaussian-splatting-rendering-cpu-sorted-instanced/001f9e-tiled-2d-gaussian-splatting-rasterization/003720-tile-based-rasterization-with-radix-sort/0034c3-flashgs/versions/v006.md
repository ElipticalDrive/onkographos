# FlashGS
## Overview
FlashGS is a method for accelerating the forward rendering process of 3D Gaussian Splatting by partitioning the screen into finer tiles and scheduling them across a multi-GPU pipeline [S1, unofficial]. It distinguishes itself from single-GPU rasterizers by distributing the rendering workload across multiple devices [S1, unofficial].
## How it works
FlashGS builds on [Tile-based Rasterization with Radix Sort](7921-tile-based-rasterization-with-radix-sort.md) by distributing the tiled rasterization workload across multiple GPUs [S1, unofficial].
**Inputs and Outputs:** Not given in the sources.
**Data Structures:** Not given in the sources.
**Steps:** Not given in the sources.
**Formulas:** Not given in the sources.
**Parameters:** Not given in the sources.
**Edge Cases and Pitfalls:** Not given in the sources.
## Subtopics

### [System Level Primitive Sharding](15077-system-level-primitive-sharding.md)
System Level Primitive Sharding is a distributed rendering and training strategy for 3D Gaussian Splatting that partitions a global Gaussian model across $M$ GPUs to handle city-scale scenes with hundreds of millions of primitives. It ensures that both storage and per-step compute scale linearly with the GPU count by assigning Gaussians via index parity and distributing rendered tiles across the GPU cluster. Unlike spatial block partitioning, which incurs boundary waste, duplicate camera assignments, and merge steps, primitive sharding assigns every camera exactly once and eliminates the need for a final merge.

## Operating characteristics
Not given in the sources.
## Background
FlashGS was introduced to accelerate the forward process of 3D Gaussian Splatting by leveraging multi-GPU pipelines [S1, unofficial]. It is part of a broader effort to support constrained environments and large-scale scenes, alongside methods like gsplat and Mobile-GS [S1, unofficial].
## Sources
[S1] 3D Gaussian Splatting Rasterization: A Survey, https://doi.org/10.20944/preprints202607.0776.v2, fetched 2026-10-26 (unofficial)
