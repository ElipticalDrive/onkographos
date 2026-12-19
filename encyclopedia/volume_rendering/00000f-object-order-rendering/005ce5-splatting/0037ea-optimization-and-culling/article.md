# Optimization and Culling


## Overview
Optimization and Culling methods accelerate volume splatting by reducing computational load through geometric filtering, opacity-based skipping, or temporal stabilization [G]. Unlike sibling methods that focus on rendering pipelines or specific primitive types, this family prioritizes efficiency and stability, distinguishing itself by operating on the selection and weighting of primitives rather than their rasterization mechanics [G].

## Shared principles

## Subtopics

### [Early Splat Termination](811-early-splat-termination.md)
Skips voxel processing when accumulated screen-space opacity exceeds a threshold, distinguishing itself from size-based culling by operating on per-pixel compositing results rather than geometric footprints. Choose it when occlusion or high opacity allows early skipping, though it may incur high overhead for low-opacity datasets.

### [Splat Size Culling](2849-splat-size-culling.md)
Discards primitives with a projected size metric below a user-defined threshold before rasterization, trading visual fidelity for reduced workload during the data staging phase. Choose it for real-time frame rate requirements where negligible contributions can be safely removed, but avoid it for scenes composed entirely of small splats.

### [Error-aware Streaming Fusion](9936-error-aware-streaming-fusion.md)
Stabilizes dynamic 3D Gaussian Splatting by adaptively weighting historical splats against current predictions based on per-pixel rendering error, suppressing unreliable contributions to ensure temporal consistency. Choose it for dynamic scenes requiring temporal stability without accumulating warping errors or flicker.

### [Splat Subsampling](15891-splat-subsampling.md)
Reduces the total number of splats to fit training budgets by applying deterministic strided selection on a flat primitive list without auxiliary structures [G]. Choose it when memory or compute budgets are strict and uniform distribution is acceptable, though it does not evaluate splat importance [G].

### Splat State Encoding
Stores a 32-bit integer per splat where each potential state (highlighted, selected, deleted) is encoded in a single bit [S1]. This serves as an acceleration for transformation of selected splats by allowing a quick flag check before loading additional splat data [S1]. Choose it for large-scale editing workflows requiring fast state flag checks [S1].

## Background
Optimization techniques in splatting have evolved alongside the need for real-time rendering of large datasets [G]. Early work focused on spatial acceleration structures, though the marginal performance gain was often outweighed by the substantial increase in implementation effort [S1].

## Sources
[S1] Splatshop: Efficiently Editing Large Gaussian Splat Models, https://doi.org/10.1111/cgf.70214, fetched 2026-10-31
