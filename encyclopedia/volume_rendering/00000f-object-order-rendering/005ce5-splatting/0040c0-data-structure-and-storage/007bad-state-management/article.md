# State Management

Also called: Binning State, GeometryState, ImageState

## Overview
State Management defines the GPU memory structures required to coordinate the rasterization of volumetric splats, specifically handling geometry preprocessing, binning for tile-based sorting, and image accumulation buffers [S2, unofficial]. It differs from sibling articles by focusing on the transient runtime buffers (e.g., `GeometryState`, `BinningState`, `ImageState`) rather than the persistent storage layout ([Splat Texture Layout & Mapping](7089-splat-texture-layout-mapping.md)) or the primitive generation logic ([Seed Generation for Initial Splats](4634-seed-generation-for-initial-splats.md)) [G].

## Shared principles
The family relies on three primary state structures that are allocated and managed via a memory helper [S2, unofficial]. The core mechanism involves:
1. **GeometryState**: Holds per-splat attributes projected to 2D, including `scan_size` (size_t), `depths` (float*), `scanning_space` (char*), `clamped` (bool*), `internal_radii` (int*), `means2D` (float2*), `transMat` (float*), `normal_opacity` (float4*), `rgb` (float*), `point_offsets` (uint32_t*), and `tiles_touched` (uint32_t*) [S2, unofficial].
2. **BinningState**: Manages the sorting keys and point lists required for tile-based binning, containing `sorting_size` (size_t), `point_list_keys_unsorted` (uint64_t*), `point_list_keys` (uint64_t*), `point_list_unsorted` (uint32_t*), `point_list` (uint32_t*), and `list_sorting_space` (char*) [S1, S2, unofficial].
3. **ImageState**: Stores the accumulation buffers for the final image, including `ranges` (uint2*), `n_contrib` (uint32_t*), `n_converge` (uint32_t*), and `accum_alpha` (float*) [S2, unofficial].

Memory allocation is handled by an `obtain()` helper which aligns pointers to a specified alignment and advances a chunk pointer [S2, unofficial].

## Subtopics

## Background
The concept of managing rasterization state in separate structures (Geometry, Binning, Image) originates from the development of efficient GPU-based Gaussian splatting rasterizers [S2, unofficial]. The specific field names and structures are derived from the `diff-gaussian-rasterization` and `diff_surfel_rasterization` projects, which popularized the tile-based binning approach for 3D Gaussian Splatting [S1, S2, unofficial].

## Sources
[S1] SYJINTW/diff-gaussian-rasterization-lapisgs, https://github.com/SYJINTW/diff-gaussian-rasterization-lapisgs, fetched 2026-11-05 (unofficial)
[S2] XiaoXinyyx/diff_surfel_rasterization, https://github.com/XiaoXinyyx/diff_surfel_rasterization, fetched 2026-11-08 (unofficial)
