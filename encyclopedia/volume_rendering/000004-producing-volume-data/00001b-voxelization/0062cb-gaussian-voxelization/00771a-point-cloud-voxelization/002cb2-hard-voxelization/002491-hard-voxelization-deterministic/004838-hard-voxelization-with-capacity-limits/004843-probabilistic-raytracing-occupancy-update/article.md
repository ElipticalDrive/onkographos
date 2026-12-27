# Probabilistic Raytracing Occupancy Update
Also called: Occupancy Log-Odds Update, Raytraced Probability Update

## Overview
This method updates voxel occupancy probabilities in a hard voxel grid by tracing rays from a camera origin to inserted point locations, incrementing log-odds on ray hits and decrementing on ray misses, bounded by configurable thresholds [S1, unofficial]. It extends deterministic hard-voxel insertion by explicitly tracking probabilistic occupancy, serving as the foundation for higher-level probabilistic voxel representations [G].

## How it works
**Inputs and Outputs:**
- **Inputs:** A list of 3D points (`points`), a camera origin (`origin`), the current neighbor window chunk index (`current_source_chunk_idx_`), the voxel grid (`chunk_map_`), and configuration parameters (`cfg_`) [S1, unofficial].
- **Outputs:** Updated voxel occupancy log-odds (`prob_log`), raytrace pass identifiers (`raytrace_id`), and chunk state flags (`MODIFIED`) in the voxel grid [S1, unofficial].

**Data Structures:**
The voxel grid uses a chunk-based spatial structure (e.g., Bonxai) [S1, unofficial]. Each cell value (`val`) stores:
- `raytrace_id`: Integer tracking the current raytracing pass to prevent redundant updates [S1, unofficial].
- `prob_log`: Current log-odds value of occupancy [S1, unofficial].
- `state`: Chunk state flag (e.g., `MODIFIED`) [S1, unofficial].
- `points` and `num_points`: Point data carried over from the parent hard-voxel insertion step [S1, unofficial].

**Parameters:**
- `cfg_.do_raytracing`: Boolean flag to enable or disable the probabilistic update step [S1, unofficial].
- `cfg_.prob_hit`: Log-odds increment applied per ray hit. Value not specified in the sources [S1, unofficial].
- `cfg_.prob_miss`: Log-odds increment applied per ray miss (negative value to decrease probability). Value not specified in the sources [S1, unofficial].
- `cfg_.occupancy_max_threshold`: Upper bound clamping `prob_log` after hits [S1, unofficial].
- `cfg_.occupancy_min_threshold`: Lower bound clamping `prob_log` after misses [S1, unofficial].
- `raytrace_iter_id_`: Global counter incremented after each raytracing pass to invalidate previous `raytrace_id` marks [S1, unofficial].

**Steps:**
1. **Collect Hits:** Iterate through all input points [S1, unofficial]. For each point with finite coordinates, convert to voxel coordinates (`voxel_coord`) [S1, unofficial]. If `cfg_.do_raytracing` is enabled, store `voxel_coord` in `raytrace_hits_` [S1, unofficial].
2. **Process Hits:** Iterate through `raytrace_hits_` [S1, unofficial]. For each target coordinate `to`, determine its chunk index [S1, unofficial]. If the chunk is within the neighbor window, retrieve the cell value `val` [S1, unofficial]. If `val` exists and `val->raytrace_id != raytrace_iter_id_`, set `val->raytrace_id = raytrace_iter_id_`, update `val->prob_log = min(val->prob_log + cfg_.prob_hit, cfg_.occupancy_max_threshold)`, and mark the chunk state as `MODIFIED` [S1, unofficial].
3. **Raytrace Misses:** For each target coordinate `to` in `raytrace_hits_`, trace a ray from the voxelized origin to `to` [S1, unofficial]. For every intersected coordinate `coord` along the ray, if its chunk is within the neighbor window, retrieve the cell value `val` [S1, unofficial]. If `val` exists and `val->raytrace_id != raytrace_iter_id_`, set `val->raytrace_id = raytrace_iter_id_`, update `val->prob_log = max(val->prob_log + cfg_.prob_miss, cfg_.occupancy_min_threshold)`, and mark the chunk state as `MODIFIED` [S1, unofficial]. If `val` does not exist, skip it without creating a cell to avoid memory bloat [S1, unofficial].
4. **Cleanup:** Clear `raytrace_hits_` and increment `raytrace_iter_id_` after processing all hits [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def update_occupancy(points, origin, current_source_chunk_idx_, raytrace_iter_id_, cfg_, chunk_map_, getCorrespondingChunkIdx, isNeighborChunk, V3DToVoxelCoord):
    raytrace_hits_ = []
    
    # Step 1: Collect hits
    for p in points:
        if not (isinstance(p, tuple) and len(p) == 3 and all(math.isfinite(c) for c in p)):
            continue
        voxel_coord = V3DToVoxelCoord(p)
        if cfg_.do_raytracing:
            raytrace_hits_.append(voxel_coord)
            
    # Step 2: Process hits
    for to in raytrace_hits_:
        chunk_idx = getCorrespondingChunkIdx(to)
        if isNeighborChunk(current_source_chunk_idx_, chunk_idx):
            chunk = chunk_map_[chunk_idx]
            val = chunk.accessor.value(to)
            if val is not None and val.raytrace_id != raytrace_iter_id_:
                val.raytrace_id = raytrace_iter_id_
                val.prob_log = min(val.prob_log + cfg_.prob_hit, cfg_.occupancy_max_threshold)
                chunk.state = Chunk.State.MODIFIED
                
    # Step 3: Raytrace misses
    from_coord = V3DToVoxelCoord(origin)
    for to in raytrace_hits_:
        for coord in ray_dda(from_coord, to):
            miss_chunk_idx = getCorrespondingChunkIdx(coord)
            if isNeighborChunk(current_source_chunk_idx_, miss_chunk_idx):
                miss_chunk = chunk_map_[miss_chunk_idx]
                val = miss_chunk.accessor.value(coord)
                if val is not None and val.raytrace_id != raytrace_iter_id_:
                    val.raytrace_id = raytrace_iter_id_
                    val.prob_log = max(val.prob_log + cfg_.prob_miss, cfg_.occupancy_min_threshold)
                    miss_chunk.state = Chunk.State.MODIFIED
            # If val is None, do not create cell [S1, unofficial]
                
    # Step 4: Cleanup
    raytrace_hits_.clear()
    raytrace_iter_id_ += 1

def ray_dda(start, end):
    x0, y0, z0 = start
    x1, y1, z1 = end
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    if dx == 0: dx = 1e-9
    if dy == 0: dy = 1e-9
    if dz == 0: dz = 1e-9
    sx = 1 if dx > 0 else -1
    sy = 1 if dy > 0 else -1
    sz = 1 if dz > 0 else -1
    tmax_x = (x0 + (1 if sx > 0 else 0) - x0) / dx
    tmax_y = (y0 + (1 if sy > 0 else 0) - y0) / dy
    tmax_z = (z0 + (1 if sz > 0 else 0) - z0) / dz
    tdelta_x = 1.0 / dx
    tdelta_y = 1.0 / dy
    tdelta_z = 1.0 / dz
    cx, cy, cz = x0, y0, z0
    yield (cx, cy, cz)
    while (cx, cy, cz) != (x1, y1, z1):
        if tmax_x < tmax_y:
            if tmax_x < tmax_z:
                cx += sx
                tmax_x += tdelta_x
            else:
                cz += sz
                tmax_z += tdelta_z
        else:
            if tmax_y < tmax_z:
                cy += sy
                tmax_y += tdelta_y
            else:
                cz += sz
                tmax_z += tdelta_z
        yield (cx, cy, cz)
```

**Formulas:**
- Hit Update: $$prob\_log_{new} = \min(prob\_log_{old} + prob\_hit, occupancy\_max\_threshold)$$ [S1, unofficial]
- Miss Update: $$prob\_log_{new} = \max(prob\_log_{old} + prob\_miss, occupancy\_min\_threshold)$$ [S1, unofficial]

**Edge Cases and Pitfalls:**
- **Redundant Updates:** The `raytrace_id` check prevents redundant updates within the same pass. Cells must be checked against `raytrace_iter_id_` before updating [S1, unofficial].
- **Missing Cells:** The raytrace callback must handle missing cells gracefully. The implementation skips them without creating cells to avoid memory bloat [S1, unofficial].
- **Out-of-Window Points:** Points outside the neighbor window are skipped during insertion and raytracing [S1, unofficial].

## Subtopics

### [Probabilistic Voxel Representation](19775-probabilistic-voxel-representation.md)
Extends this method by modeling multi-instance semantic vectors and codebook features using MLE and MAP estimation, handling under-segmentation and poor viewing angles [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Requires storage for `raytrace_hits_` and `raytrace_id` per voxel. No new cells are created during raytracing misses [S1, unofficial].
- **Performance:** Not intended for real-time performance in the source implementation [S1, unofficial].
- **Limitations:** Slower than deterministic updates due to raytracing. Memory bloat is avoided by not creating cells on misses, but this may lead to incomplete occupancy maps if not handled by subsequent steps [S1, unofficial].

## Background
This method originates from the VoXLVOXL project, an open-source voxel-based localization and mapping library [S1, unofficial]. It is designed to improve the robustness of incremental 3D reconstruction by incorporating probabilistic updates into hard voxel grids [G].

## Sources
[S1] goguma426/voxlvoxl, https://github.com/goguma426/voxlvoxl, fetched 2026-10-28 (unofficial)
