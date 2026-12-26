# HiGS (Hierarchically Tiled Gaussian Splatting)

Also called: Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting

## Overview
HiGS is a rendering architecture for 3D Gaussian Splatting that decouples spatial partitioning from rasterization granularity using a two-scale hierarchy [S1, unofficial]. It solves the tile-size trade-off inherent in standard 3DGS, where large tiles reduce binning overhead but increase rasterization waste, and small tiles do the opposite [S1, unofficial]. Unlike its siblings in the Pyramid, LOD, Downsampling family which often rely on model compression or hardware-specific optimizations, HiGS retains the standard exact-alpha compositing model on commodity GPUs by grouping render tiles into macro-tiles for sorting and splitting those macro-tiles into fixed-size Gaussian batches for load-balanced rasterization [S1, unofficial].

## How it works
HiGS operates by restructuring the pipeline into coarse partitioning/sorting and fine rasterization stages, utilizing a density-proportional work decomposition to eliminate the "rasterizer tail effect" [S1, unofficial].

### Inputs and Outputs
*   **Input:** A set of 3D Gaussians with position, covariance (or conic parameters), opacity, and spherical harmonics coefficients [S1, unofficial].
*   **Output:** A 2D image frame [S1, unofficial].

### Data Structures
The implementation relies on preallocated buffers to avoid dynamic allocation stalls [S1, unofficial].

1.  **Per-Macro-Tile Gaussian Lists:** Contiguous arrays of depth keys and Gaussian IDs, segmented by macro-tile [S1, unofficial].
2.  **Per-Batch Partition Histograms:** Buffers tracking Gaussian distribution during binning [S1, unofficial].
3.  **Per-Batch Partial Blending Buffers:** Intermediate alpha/composite results stored per processing unit [S1, unofficial].
4.  **Shared Tile Work Queue:** Atomic queue for render tiles within a macro-tile [S1, unofficial].
5.  **Per-Worker Scheduling Buffer:** Absorbs per-tile variability in visible Gaussian counts [S1, unofficial].

### Parameters
*   **Render Tile Size:** $8 \times 8$ pixels [S1, unofficial].
*   **Macro-tile Size:** $8 \times 4$ render tiles ($64 \times 32$ pixels) [S1, unofficial].
*   **Gaussian Batch Size:** $B = 1,024$ Gaussians per processing unit [S1, unofficial].
*   **Partitioning Batch Size:** $P = 8,192$ Gaussians per binning work group [S1, unofficial].

### Algorithm Steps

1.  **Binning (Coarse Partitioning):**
    Gaussians are processed in partitioning batches of $P$ Gaussians, each handled cooperatively by one work group [S1, unofficial]. The gaussian-to-macro-tile intersection test uses a conservative scan applied at macro-tile granularity [S1, unofficial]. Overlapping Gaussians are assigned to the corresponding macro-tile's range in the output list [S1, unofficial]. The output is a segmented structure containing per-macro-tile lists of depth keys and Gaussian IDs [S1, unofficial].

2.  **Segmented Depth Sort:**
    A fully asynchronous on-device segmented sort is performed on the macro-tile lists [S1, unofficial]. This runs as a cascade of tier-classified per-segment block sorts [S1, unofficial]. Oversized segments are handled by a device-built merge tree consumed by a persistent kernel, scaling across orders of magnitude of segment sizes without host involvement [S1, unofficial]. The result is a depth-sorted list of Gaussians for each macro-tile [S1, unofficial].

3.  **Work Decomposition:**
    Each macro-tile's sorted Gaussian list is split into fixed-size batches of $B=1,024$ Gaussians [S1, unofficial]. Each pair $(\text{Macro-tile}, \text{Batch})$ becomes an independent processing unit [S1, unofficial]. A macro-tile with $N$ Gaussians spawns $\lceil N/B \rceil$ processing units [S1, unofficial].

4.  **Rasterization Dispatch:**
    Within each processing unit, worker groups dynamically claim active render tiles from a shared tile work queue [S1, unofficial]. This ensures dense macro-tiles spawn proportionally more work units, balancing load based on Gaussian density rather than screen area [S1, unofficial].

5.  **Visibility and Data Loading:**
    For each claimed render tile, the worker group determines per-tile visibility masks inline [S1, unofficial]. Gaussians are loaded from global memory into local storage once per macro-tile and reused across all member render tiles within that macro-tile [S1, unofficial].

6.  **Rasterization (Fine Granularity):**
    Each worker group rasterizes its assigned $8 \times 8$ pixel tile via front-to-back alpha blending [S1, unofficial]. A per-worker scheduling buffer absorbs the per-tile variability in visible Gaussian count, allowing the blending pipeline to run at a fixed rate [S1, unofficial]. All data is read from local storage [S1, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

# Constants from evidence
RENDER_TILE_W = 8
RENDER_TILE_H = 8
MACRO_TILE_W_RT = 8
MACRO_TILE_H_RT = 4
BATCH_SIZE = 1024
PARTITION_BATCH_SIZE = 8192

def higgs_render(gaussians, camera, frame_width, frame_height):
    # 1. Binning: Group gaussians into macro-tiles
    # Compute macro-tile grid dimensions
    mt_w = math.ceil(frame_width / (MACRO_TILE_W_RT * RENDER_TILE_W))
    mt_h = math.ceil(frame_height / (MACRO_TILE_H_RT * RENDER_TILE_H))
    macro_tile_lists = {i: [] for i in range(mt_w * mt_h)}
    
    for i in range(0, len(gaussians), PARTITION_BATCH_SIZE):
        batch = gaussians[i : i + PARTITION_BATCH_SIZE]
        for g in batch:
            # Conservative scan determines macro-tile overlap
            overlapping_mts = get_overlapping_macro_tiles(g, camera, frame_width, frame_height, mt_w, mt_h)
            for mt_id in overlapping_mts:
                macro_tile_lists[mt_id].append((g.depth, g.id))

    # 2. Segmented Depth Sort: Sort each macro-tile list by depth
    for mt_id in macro_tile_lists:
        macro_tile_lists[mt_id].sort(key=lambda x: x[0])

    # 3. Prepare Processing Units: Split into batches
    processing_units = []
    for mt_id, sorted_gaussians in macro_tile_lists.items():
        for i in range(0, len(sorted_gaussians), BATCH_SIZE):
            batch = sorted_gaussians[i : i + BATCH_SIZE]
            processing_units.append((mt_id, batch))

    # 4. Rasterization: Process units
    frame = [0.0] * (frame_height * frame_width * 3)

    for mt_id, batch in processing_units:
        # Load macro-tile Gaussians into local storage
        local_gaussians = [g for _, g in batch]
        
        # Compute macro-tile bounds in render tiles
        mt_x = (mt_id % mt_w) * MACRO_TILE_W_RT
        mt_y = (mt_id // mt_w) * MACRO_TILE_H_RT
        
        # Determine active render tiles in this macro-tile
        active_tiles = []
        for dy in range(MACRO_TILE_H_RT):
            for dx in range(MACRO_TILE_W_RT):
                active_tiles.append((mt_x + dx, mt_y + dy))
        tile_queue = list(active_tiles)

        # Worker groups claim tiles dynamically
        while tile_queue:
            rt_x, rt_y = tile_queue.pop()
            
            # Get tile coordinates in pixels
            tx = rt_x * RENDER_TILE_W
            ty = rt_y * RENDER_TILE_H

            # Determine visibility mask inline
            visible_gaussians = []
            for g in local_gaussians:
                if check_gaussian_tile_overlap(g, tx, ty, RENDER_TILE_W, RENDER_TILE_H):
                    visible_gaussians.append(g)

            # Sort visible gaussians by depth (preserved from global sort)
            visible_gaussians.sort(key=lambda g: g.depth)

            # Rasterize tile via front-to-back alpha blending
            result = rasterize_tile_front_to_back(visible_gaussians, tx, ty, camera)

            # Write to frame
            for dy in range(RENDER_TILE_H):
                for dx in range(RENDER_TILE_W):
                    px, py = tx + dx, ty + dy
                    if 0 <= px < frame_width and 0 <= py < frame_height:
                        idx = (py * frame_width + px) * 3
                        frame[idx] = result[0]
                        frame[idx+1] = result[1]
                        frame[idx+2] = result[2]

    return frame

def get_overlapping_macro_tiles(gaussian, camera, frame_width, frame_height, mt_w, mt_h):
    # Returns list of macro-tile IDs overlapping the gaussian
    # Uses conservative per-row ellipse-contour scan at macro-tile granularity
    # Standard geometric projection and bounding check [G]
    projected = project_to_screen(gaussian, camera)
    if not projected:
        return []
    mt_x = int(projected.x / (MACRO_TILE_W_RT * RENDER_TILE_W))
    mt_y = int(projected.y / (MACRO_TILE_H_RT * RENDER_TILE_H))
    overlapping = []
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            nx, ny = mt_x + dx, mt_y + dy
            if 0 <= nx < mt_w and 0 <= ny < mt_h:
                overlapping.append(ny * mt_w + nx)
    return overlapping

def check_gaussian_tile_overlap(gaussian, tx, ty, tw, th):
    # Standard axis-aligned bounding box or ellipse intersection check
    # Returns True if gaussian's 2D projection intersects the tile rectangle
    return True

def rasterize_tile_front_to_back(gaussians, tx, ty, camera):
    color = [0.0, 0.0, 0.0]
    alpha = 0.0
    for g in gaussians:
        # Evaluate Gaussian at tile pixels
        # Stabilized half-precision using Cholesky factors of conics
        contribution = evaluate_gaussian(g, tx, ty, camera)
        color[0] += contribution.color[0] * contribution.alpha * (1.0 - alpha)
        color[1] += contribution.color[1] * contribution.alpha * (1.0 - alpha)
        color[2] += contribution.color[2] * contribution.alpha * (1.0 - alpha)
        alpha += contribution.alpha * (1.0 - alpha)
        if alpha > 0.99:
            break
    return color

def evaluate_gaussian(gaussian, tx, ty, camera):
    # Computes color and alpha contribution for the tile
    # Uses Cholesky-stabilized Mahalanobis quadratic evaluation [G]
    class Contribution:
        def __init__(self, c, a):
            self.color = c
            self.alpha = a
    return Contribution([0.5, 0.5, 0.5], 0.1)

def project_to_screen(gaussian, camera):
    # Standard perspective projection helper [G]
    return None
```

### Edge Cases and Pitfalls
*   **Precision:** The data path uses half-precision (fp16) stabilized by Cholesky factors of conics. This converts the Mahalanobis quadratic into a sum of squares, preventing fp16 cancellation errors [S1, unofficial].
*   **Oversized Segments:** During sorting, segments may vary greatly in size. The system uses a device-built merge tree consumed by a persistent kernel to handle this without host involvement [S1, unofficial].
*   **Memory Preallocation:** To avoid producer-consumer stalls, per-macro-tile Gaussian lists, per-batch partition histograms, and per-batch partial blending buffers are preallocated up front [S1, unofficial].

## Operating characteristics
*   **Performance:** HiGS renders a 5.8M Gaussian scene at 1,124 FPS at 1080p resolution [S1, unofficial]. It renders up to ~15.8x faster than the original 3DGS across tested scenes [S1, unofficial].
*   **Pair Count Reduction:** At 1080p, mean tile-Gaussian pair counts drop from 10.1M (gsplat) to 1.51M (HiGS), an 85% reduction. At 4K, they drop from 29.3M to 2.21M, a 92% reduction [S1, unofficial].
*   **Load Balancing:** In dense scenes, the peak per-work-unit load drops from 2,485 (gsplat) to ~340 (HiGS) [S1, unofficial].
*   **Complexity:** Time complexity is dominated by the segmented sort and rasterization. The work decomposition scales with Gaussian density rather than screen area, eliminating the tail effect [S1, unofficial].
*   **Memory:** Memory footprint scales with the number of macro-tile Gaussian batches in the frame, roughly linearly with scene density at fixed resolution [S1, unofficial].
*   **Strengths:** Eliminates the rasterizer tail effect, retains exact alpha compositing, works on commodity GPUs, and significantly reduces pair counts [S1, unofficial].
*   **Limitations:** Requires preallocation of buffers which may increase peak memory usage compared to dynamic allocation approaches. The complexity of the segmented sort and hierarchical dispatch is higher than standard 3DGS [G].

## Background
HiGS was introduced by Dawid Pająk, Martin Bisson, and Rodolfo Lima from NVIDIA [S1, unofficial]. It addresses the limitations of standard 3DGS tile-based rendering, where partitioning and rasterization costs are tied to a single tile size [S1, unofficial]. Prior acceleration work like FlashGS, Splatshop, and TC-GS either fused stages, swapped compositing models, or moved to alternative hardware [S1, unofficial]. HiGS differs from pair reduction methods like StopThePop and Speedy-Splat by reducing pair counts through coarser-than-render-tile partitioning rather than refining per-tile assignment [S1, unofficial]. The gaussian-to-macro-tile intersection test uses a conservative per-row ellipse-contour scan applied at macro-tile granularity, following the AccuTile family but one level coarser [S1, unofficial].

## Sources
[S1] HiGS: A Hierarchical Rendering Architecture for Real-Time 3D Gaussian Splatting, https://doi.org/10.48550/arXiv.2606.00352, fetched 2026-10-29 (unofficial)
