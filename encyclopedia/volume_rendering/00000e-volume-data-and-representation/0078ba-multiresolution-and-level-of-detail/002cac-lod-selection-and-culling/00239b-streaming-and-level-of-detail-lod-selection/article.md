# Streaming and Level-of-Detail (LOD) selection

Also called: additive ladders, frustum-culled streaming

## Overview
Streaming and Level-of-Detail (LOD) selection manages scenes exceeding rendering budgets by using additive ladders, substitutive levels, and spatial tiles to adjust detail based on data arrival, distance, and screen position [S1, unofficial]. It enables scalable interactive web visualization of multidimensional scientific data by allowing scenes to outgrow a single rendering budget [S1, unofficial]. Unlike [Hierarchical Culling & Multi-resolution Approximation](2010-hierarchical-culling-multi-resolution-approximation.md) which focuses on static hierarchy traversal, or [Focus Point Based Brick LOD Selection](5282-focus-point-based-brick-lod-selection.md) which prioritizes specific viewpoints, this method dynamically streams data in prefix order, selecting the coarsest substitutive level based on projected splat footprint or screen-area fraction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scene composed of spatially partitioned data (e.g., splats or voxels) organized into additive ladders in prefix order [S1, unofficial].
*   **Output:** A set of active data chunks (tiles/levels) to fetch and render, optimized for memory and bandwidth [S1, unofficial].

**Data Structures:**
*   **Additive Ladder:** A sequence of levels where each subsequent level adds detail without replacing previously loaded data [S1, unofficial]. The order is determined by either greedy ordering (up to 5,000 elements) or $O(N \log N)$ self-energy ordering (above 5,000 elements) [S1, unofficial].
*   **Metadata:** Each node stores projected median splat footprint (in CSS pixels) or bounding box screen-area fraction [S1, unofficial].

**Parameters:**
*   **Footprint Threshold:** 1.5 CSS pixels [S1, unofficial].
*   **Hysteresis:** 10% against coarsening [S1, unofficial].
*   **LOD Ordering Switch:** 5,000 splats [S1, unofficial].
*   **StreamingFactor:** Controls LOD granularity and memory usage; higher values yield finer distant LODs and higher SSIM with fewer active chunks [S2].

**Algorithm:**
1.  **Ordering:** If the number of splats $N \le 5,000$, order additive ladders using greedy ordering [S1, unofficial]. If $N > 5,000$, use $O(N \log N)$ self-energy ordering [S1, unofficial].
2.  **Selection:** For each spatial tile or node:
    *   Check if a projected median splat footprint is stamped [S1, unofficial].
    *   If stamped, select the coarsest substitutive level where the projected median splat footprint $\le 1.5$ CSS pixels [S1, unofficial].
    *   If no stamped footprint exists or dimensions are not displayed, fall back to selecting the level based on the screen-area fraction the node’s bounding box projects to [S1, unofficial].
    *   Apply 10% hysteresis against coarsening to prevent flickering [S1, unofficial].
    *   The finest level is selected only when no coarser level satisfies the threshold [S1, unofficial].
3.  **Culling:** Frustum-cull partition tiles [S1, unofficial]. Coarse or off-screen regions are never fetched at full detail [S1, unofficial].
4.  **Fetching:** Fetched data passes through a multi-level cache: decoded per-slice geometry, decoded chunks in memory, compressed chunks in memory and in the browser’s origin-private file system, and HTTP range requests behind them [S1, unofficial].
5.  **Prefetching:** After an on-disk hit or remote fetch, request the chunk on either side in the ordering [S1, unofficial]. An idle-time prefetcher warms the adjacent slice to hide remote-fetch latency [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def is_level_finer_than(level_a, level_b):
    """Returns True if level_a is finer (higher index) than level_b."""
    return level_a.index > level_b.index

def fetch_chunk(tile, level):
    """Simulates fetching the compressed chunk for a given level."""
    # Implementation details for chunk fetching not provided in sources [G]

def prefetch_adjacent_chunks(tile, level):
    """Requests the chunk on either side in the ordering."""
    idx = level.index
    if idx > 0:
        fetch_chunk(tile, tile.ladder[idx - 1])
    if idx < len(tile.ladder) - 1:
        fetch_chunk(tile, tile.ladder[idx + 1])

def select_lod_level(node, current_viewpoint, hysteresis_factor=0.10, footprint_threshold=1.5):
    """Selects the appropriate LOD level for a node based on projected footprint."""
    footprint = node.projected_median_footprint
    
    # Fallback if footprint not stamped or dimensions invalid
    if footprint is None or not node.displayed_dimensions_valid:
        footprint = node.screen_area_fraction
        
    candidate_levels = node.additive_ladder_levels  # Ordered coarsest (0) to finest (-1)
    
    selected_level = None
    for level in candidate_levels:
        if level.projected_footprint <= footprint_threshold:
            selected_level = level
            break
            
    # If no level satisfies threshold, select finest
    if selected_level is None:
        selected_level = candidate_levels[-1]
        
    # Apply hysteresis against coarsening
    current_level = node.current_level
    if current_level is not None and is_level_finer_than(current_level, selected_level):
        # Exact hysteresis implementation not specified in sources [G]
        pass
            
    return selected_level

def stream_scene(scene, viewpoint):
    """Main streaming loop."""
    active_chunks = []
    
    for tile in scene.tiles:
        # Frustum cull
        if not tile.is_in_frustum(viewpoint):
            continue
            
        # Select LOD
        level = select_lod_level(tile, viewpoint)
        
        # Fetch chunk for this level
        active_chunks.append(level.chunk)
        
        # Prefetch adjacent chunks in ordering
        prefetch_adjacent_chunks(tile, level)
        
    return active_chunks
```

## Subtopics

### [Level-of-Detail Grammar](3113-level-of-detail-grammar.md)
Level-of-Detail (LOD) Grammar is a system for managing scenes that exceed rendering budgets by using additive ladders, substitutive levels, and spatial tiles to adjust detail based on data arrival, distance, and screen position. It enables scalable interactive web visualization of multidimensional scientific data by allowing scenes to outgrow a single rendering budget. Unlike [Additive levels of detail for Gaussian splats](3114-additive-levels-of-detail-for-gaussian-splats.md) which focuses on specific splat optimization, or [CP-LOD](9646-cp-lod-coverage-preserving-prefix-lod.md) which preserves coverage via prefix ordering, LOD Grammar is an optional feature that adds a second axis of economy through additive ladders and substitutive spatial tiles.

### [Additive levels of detail for Gaussian splats](3114-additive-levels-of-detail-for-gaussian-splats.md)
This method provides an order-optimisation framework for the streaming and progressive loading of 3D Gaussian splats, constructing additive ladders where each rung adds detail without replacing previously loaded data.

### [Dynamic Loading and Progressive Update](4577-dynamic-loading-and-progressive-update.md)
Dynamic Loading and Progressive Update is a strategy for visualizing massive volumetric scenes by adaptively loading data based on the viewpoint position, bounding memory usage to only the visible data and the required resolution ("useful resolution"). It sets itself apart from static LOD selection by dynamically computing visibility and resolution requirements per frame based on the current viewpoint, avoiding the storage overhead of precomputed full-resolution hierarchies for extremely large 3D volumes.

### [CP-LOD (Coverage-Preserving Prefix LOD)](9646-cp-lod-coverage-preserving-prefix-lod.md)
CP-LOD is a runtime selection method that traverses a factree on the GPU to produce a leaf-only cut bounded by a capacity budget $K$, using Morton-strided subsampling to preserve visual coverage. It differs from naive threshold schedules by being resolution-invariant by construction, producing identical materialized sets at different resolutions (e.g., $800^2$ and $1920 \times 1080$).

### StreamingFactor LOD Control
StreamingFactor controls LOD granularity and memory usage; higher values (e.g., 2.0) yield finer distant LODs and higher SSIM (~0.88-0.92) with fewer active chunks, while lower values reduce VRAM usage [S2]. At StreamingFactor 2.0 on San Miguel (8K), average SSIM is 0.888 with 341 max active chunks; at 2.4, SSIM is 0.924 with 470 chunks [S2]. At StreamingFactor 2.0 on Sponza (8K), average SSIM is 0.8 with 473 max active chunks; at 2.4, SSIM is 0.86 with 731 chunks [S2]. At StreamingFactor 2.0 on Greenfield (8K), average SSIM is 0.866 with 130 max active chunks; at 2.4, SSIM is 0.891 with 168 chunks [S2].

## Operating characteristics
*   **Memory Usage:** Bounded by the number of active chunks [S1, unofficial][S2]. Higher `StreamingFactor` increases active chunks but improves SSIM [S2]. For example, on San Miguel (8K), active chunks increase from 341 to 470 when `StreamingFactor` goes from 2.0 to 2.4 [S2].
*   **Quality:** Measured by SSIM. At `StreamingFactor` 2.0, SSIM is near 0.9 [S2].
*   **Performance:** Prefetching adjacent chunks and using a multi-level cache (including browser origin-private file system) helps hide remote-fetch latency [S1, unofficial].
*   **Scalability:** Supports scenes with millions of splats (e.g., 2.4M-splat frames) by streaming data in chunks (e.g., 64 KB) rather than loading everything [S1, unofficial].
*   **Limitations:** The self-energy ordering for $N > 5,000$ has no approximation guarantee claimed [S1, unofficial].

## Background
This method is described in the context of Luxar, a Gaussian splatting framework for microscopy and scalable interactive web visualization of multidimensional scientific data [S1, unofficial]. It addresses the challenge of visualizing large-scale scientific data in web browsers where memory and bandwidth are constrained [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
[S2] Aokana: A GPU-Driven Voxel Rendering Framework for Open World Games, https://doi.org/10.1145/3728299, fetched 2026-10-26
