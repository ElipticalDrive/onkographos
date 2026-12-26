# Optimization and Culling
## Overview
Optimization and Culling encompasses techniques designed to reduce the computational and memory overhead of volume splatting by eliminating redundant or negligible contributions before or during rasterization [G]. It distinguishes itself from sibling methods by focusing on data reduction and early termination rather than geometric decomposition or compositing order, directly addressing the fill-rate and memory bandwidth bottlenecks inherent in object-order rendering [G].
## Shared principles

## Subtopics

### [Early Splat Termination](811-early-splat-termination.md)
An optimization that skips voxel processing when the accumulated opacity at target screen pixels reaches a threshold, analogous to early ray termination in ray casting [G]. It sets itself apart from sibling methods by operating on accumulated screen-space opacity rather than geometric footprint size, effectively culling distant or occluded voxels that would otherwise contribute negligible color changes [G]. Choose it when rendering scenes with high opacity accumulation where early termination yields significant speedups [G].

### [Splat Size Culling](2849-splat-size-culling.md)
A staging optimization for object-order volume rendering that discards primitives smaller than a defined threshold before rasterization [G]. It trades visual fidelity for real-time frame rates by reducing the workload of splats and fragments generated during the rendering pipeline [G]. It differs from sibling methods by operating at the data staging phase rather than during the per-pixel compositing phase, allowing it to prevent expensive rasterization and memory allocation for negligible contributions entirely [G]. Choose it for real-time applications where small splats contribute minimally to the final image [G].

### [Error-aware Streaming Fusion](9936-error-aware-streaming-fusion.md)
A temporal stabilization technique for dynamic 3D Gaussian Splatting that mitigates artifacts caused by warping inaccuracies and appearance variations [G]. It operates by adaptively weighting the fusion of historical splats against current frame predictions based on per-pixel rendering error [G]. Unlike standard streaming methods that may accumulate warping errors or flicker, this method explicitly suppresses unreliable historical contributions and erroneous current-frame predictions to ensure temporal consistency [G]. Choose it for dynamic scenes requiring stable multi-view rendering over time [G].

### [Splat Subsampling](15891-splat-subsampling.md)
Reduces the number of splats to fit within a training budget by strided subsampling [G]. It deterministically thins the dataset via a fixed stride, unlike [Early Splat Termination](811-early-splat-termination.md) or [Splat Size Culling](2849-splat-size-culling.md) which rely on runtime metrics or geometric bounds [G]. Choose it when a fixed upper bound on primitive count is required for memory or compute constraints [G].

### Splat State Encoding
Stores a 32-bit integer for each splat where each potential state (highlighted, selected, deleted) is encoded inside a single bit, serving as an acceleration for transformation of selected splats [S1]. This bitfield allows fast flag evaluation before loading heavier splat data, optimizing editing and filtering operations [S1]. Choose it when frequent state-based filtering or transformation checks are performed on large splat models [S1].

## Background
The need for optimization in splatting arises from the $O(N)$ complexity of processing primitives, where $N$ is the number of splats [G]. Early work in volume rendering highlighted that spatial acceleration structures could improve performance but often incurred high implementation overhead [S1]. As 3D Gaussian Splatting and large-scale splat models became prevalent, efficient editing and rendering required mechanisms to handle dynamic datasets, such as virtual memory management for dynamically resizable buffers [S1]. Temporal consistency in dynamic scenes introduced new challenges, leading to error-aware fusion techniques that leverage multi-view transformers to stabilize rendering over time [G].

## Sources
[S1] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
