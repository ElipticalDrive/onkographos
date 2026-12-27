# Rendering Order and Strategy
## Overview
Rendering Order and Strategy determines the sequence in which volumetric primitives are processed to produce a final image, balancing visual correctness (such as proper occlusion and transparency) with computational efficiency [G]. It distinguishes itself from its siblings by focusing on the *logical* and *spatial* ordering of work distribution—whether by viewing direction ([Front-to-Back Layer Traversal](1212-front-to-back-layer-traversal.md)), image space ([Backward Projection](1491-backward-projection.md)), or parallel decomposition ([Sort-first Parallel Rendering](20612-sort-first-parallel-rendering.md))—rather than the low-level traversal mechanics of ray-grid stepping or general cost modeling [G].

## Shared principles
All methods in this family build on [Ray-grid traversal](17-ray-grid-traversal.md), which advances analytically from one cell boundary to the next [G]. The core mechanism determines the next cell by comparing distances to upcoming boundaries on the x, y, and z axes, selecting the minimum distance to advance [G]. Optimization and cost models do not alter this fundamental geometric logic but instead optimize the *cost* of executing it or the *parameters* (like grid resolution) under which it runs [Optimization and Cost Models](15795-optimization-and-cost-models.md) [G].

## Subtopics

### [Front-to-Back Layer Traversal](1212-front-to-back-layer-traversal.md)
A rendering order strategy for Matryoshka-like hierarchical data structures that processes cells in front-to-back order along the viewing direction to handle occlusion correctly. It operates on pre-defined layers composed of six planes, classifying them into closest and furthest groups relative to the camera to ensure outer cells occlude inner cells without per-ray depth sorting. Choose this method when rendering hierarchical "Matryoshka" structures where explicit depth sorting is prohibitively expensive, and the data structure allows for plane-based classification.

### [Backward Projection](1491-backward-projection.md)
A rendering paradigm where techniques evaluate each on-screen pixel one at a time to determine its final color and opacity. It solves the problem of mapping 3D volumetric data to a 2D image by iterating over the output image space (pixels) and determining the contributions of the volume integral to the current pixel. This method is distinguished from its siblings by its image-order nature: it casts rays from the camera through the volume for each pixel, yielding simple and visually accurate mechanisms for volume rendering. While it produces the best image quality among the paradigms, it offers slower render speed compared to object-order (forward mapping) techniques. Choose this method when visual fidelity is paramount and computational resources allow for per-pixel ray marching.

### [Sort-first Parallel Rendering](20612-sort-first-parallel-rendering.md)
A distributed volume rendering strategy where the viewport is decomposed into spatial tiles, and each process or node is responsible for rendering a specific part of the image rather than a part of the volume. Unlike sort-last approaches that require a final compositing pass to merge results from volume partitions, sort-first rendering eliminates the need for compositing because each node renders its assigned image region directly to a local framebuffer. Sort-first partitioning is preferable to parallelize algorithms that depend on ray coherence, such as visibility culling or volumetric shadows. Choose this method for large-scale cluster rendering where load balancing across image tiles is more efficient than distributing volume data.

### Object-Order Ray-Casting with Randomized Sampling
A ray-casting algorithm on rectilinear grids using object-order processing, randomized high sampling rate, and trilinear interpolation [S1].
- **Sampling rate variable ($\Delta s$):** Initialized to 0.5, allowing between two and four samplings along a ray within a cell [S1].
- **Pixel subdivisions:** Fixed to $16^2$ (256 subdivisions) [S1].
- **Precomputed rays:** Fixed to $16^2$ [S1].
- **Image resolution:** 512x512 pixels [S1].
- **Pitfall:** The algorithm lacks perspective projection, which is a drawback for stereo viewing or VR, though parallel projection is often preferred in scientific visualization [S1].

## Background
Rendering order strategies evolved from early object-order ray casting to distributed parallel approaches [G]. Object-order methods, such as the randomized sampling algorithm in [S1], achieved interactive frame rates on rectilinear grids by leveraging hardware acceleration (e.g., 3DNow! instructions) and efficient memory access patterns [S1]. Image-order paradigms like [Backward Projection](1491-backward-projection.md) prioritize visual fidelity and transparency handling [G]. Distributed strategies like [Sort-first Parallel Rendering](20612-sort-first-parallel-rendering.md) shift decomposition from the volume to the image domain to improve scalability and exploit frame-to-frame coherence [G].

## Sources
[S1] A new object-order ray-casting algorithm, https://doi.org/10.5555/602099.602130, fetched 2026-10-26
