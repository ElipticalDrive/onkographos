# Voxel LOD Pyramid Streaming

Also called: Mip-style voxel streaming, Resolution pyramid

## Overview
Voxel LOD Pyramid Streaming applies a resolution pyramid (mip-mapping) to sparse voxel data to handle very large scales (10+ km²) or high movement speeds where NVMe bandwidth becomes a bottleneck [S1, unofficial]. It ensures that detail a user cannot see is never fetched, keeping the VRAM working set constant regardless of world size [S1, unofficial]. Unlike sibling methods that focus on geometric simplification or error-constrained pruning, this method relies on pre-computed hierarchical resolutions where coarser levels are naturally smaller and always resident [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A large-scale voxel world (e.g., 10 TB total data), camera position, camera orientation, and current frame time [S1, unofficial].
*   **Output:** A set of voxel chunks to stream from NVMe, and the final rendered image using data from VRAM [G].

**Data Structures:**
The world is organized into a resolution pyramid with discrete LOD levels [S1, unofficial]. Each level $L$ defines a specific voxel size and storage footprint for a reference world area (e.g., 1 km²) [S1, unofficial].
*   **LOD Level Layout:**
    *   **LOD 0 (Full):** Voxel size 1 cm. Storage: 200 GB. Used at 0-30 m.
    *   **LOD 1:** Voxel size 2 cm. Storage: 25 GB. Used at 30-60 m.
    *   **LOD 2:** Voxel size 4 cm. Storage: 3 GB. Used at 60-150 m.
    *   **LOD 3:** Voxel size 8 cm. Storage: 400 MB. Used at 150-300 m.
    *   **LOD 4:** Voxel size 16 cm. Storage: 50 MB. Used at 300-600 m.
    *   **LOD 5 (Vista):** Voxel size 32 cm. Storage: 6 MB. Used at 600+ m [S1, unofficial].
*   **Chunk Structure:**
    *   Chunks are typically $16^3$ voxels [S1, unofficial].
    *   Data format: RGBA8 (4 bytes per voxel) [S1, unofficial].
    *   Chunk size: $16^3 \times 4 \text{ bytes} = 16 \text{ KB}$ [S1, unofficial].

**Algorithm Steps:**
1.  **Determine Required LOD:** For each screen pixel (or ray), calculate the distance $d$ from the camera to the intersection point [S1, unofficial]. Select the LOD level $L$ such that the voxel size $v_L$ matches the screen pixel size at that depth [S1, unofficial]. This ensures that fetching finer detail than $v_L$ would not change the pixel color [S1, unofficial].
2.  **Identify Missing Chunks:** For the selected LOD level $L$, determine which $16^3$ chunks are required to cover the visible volume [G]. Check the resident cache (VRAM) for these chunks [G].
3.  **Stream High-Detail Data:** For chunks at the highest required LOD (typically LOD 0 or 1) that are not resident: queue an asynchronous NVMe read [G]. Typical bandwidth usage: At 5 m/s movement, ~0.5 new chunks/frame are needed [S1, unofficial]. At 60 fps, this is ~30 chunk reads/sec (~480 KB/sec) [S1, unofficial].
4.  **Render with Available Data:** If a high-detail chunk is not yet loaded, fall back to the coarser LOD level that *is* resident (e.g., LOD 5 is always resident) [S1, unofficial]. This ensures the first frame displays coarse-but-correct data, preventing pop-in [S1, unofficial]. The renderer does not block on SSD I/O; it proceeds using whatever data is currently in VRAM [S1, unofficial].
5.  **Eviction:** Schedule eviction for chunks not touched for $K=60$ frames [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def render_frame(camera_origin, camera_dir, lod_levels, resident_cache, touch_timestamps, frame_id):
    required_chunks = {}
    
    # Cast rays through pixels and select LOD per ray
    for y in range(height):
        for x in range(width):
            # Standard perspective ray generation
            u = (2.0 * (x + 0.5) / width - 1.0)
            v = (2.0 * (y + 0.5) / height - 1.0)
            ray_dir = normalize(camera_dir + u * camera_right + v * camera_up)
            
            # Standard ray-box intersection to find distance d
            hit_dist = ray_box_intersect(ray_dir, camera_origin, world_bounds)
            
            # Select LOD level where min_dist <= hit_dist < max_dist
            lod_idx = 0
            for i, level in enumerate(lod_levels):
                if level['min_dist'] <= hit_dist < level['max_dist']:
                    lod_idx = i
                    break
                    
            # Compute chunk ID from intersection point at selected LOD
            chunk_size = 16 * lod_levels[lod_idx]['voxel_size']
            hit_point = camera_origin + ray_dir * hit_dist
            chunk_id = (math.floor(hit_point.x / chunk_size), 
                        math.floor(hit_point.y / chunk_size), 
                        math.floor(hit_point.z / chunk_size))
            required_chunks[chunk_id] = lod_idx

    # Queue async NVMe reads for missing high-detail chunks
    missing_chunks = []
    for chunk_id, lod_idx in required_chunks.items():
        if lod_idx < len(lod_levels) - 1:
            if chunk_id not in resident_cache:
                missing_chunks.append(chunk_id)
                
    for chunk_id in missing_chunks:
        queue_async_nvme_read(chunk_id)

    # Render using currently resident data
    image = raymarch_voxels(camera_origin, camera_dir, resident_cache)

    # Update touch timestamps and evict stale chunks
    for chunk_id in required_chunks:
        touch_timestamps[chunk_id] = frame_id
    for chunk_id in list(touch_timestamps.keys()):
        if frame_id - touch_timestamps[chunk_id] > 60:
            evict_chunk(chunk_id)
            del touch_timestamps[chunk_id]
            
    return image
```

**Edge Cases and Pitfalls:**
*   **Teleportation:** A worst-case teleport may require ~200 new chunks (3.2 MB) [S1, unofficial]. An NVMe Gen4 SSD reads this in ~0.6 ms, which fits within the 16.67 ms frame budget [S1, unofficial].
*   **Fast Head Rotation:** In VR, head rotation faster than 720°/sec may change touched chunks faster than NVMe can refresh [S1, unofficial]. However, realistic human head rotation peaks at ~500°/sec, which is within budget [S1, unofficial].
*   **Dynamic Objects:** This architecture does not address moving characters or particles [S1, unofficial]. These require a separate layer (e.g., small per-object voxel atlases with transforms) composited against the static raymarch [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Streaming time is dominated by NVMe latency and bandwidth [S1, unofficial]. For typical movement (5 m/s), bandwidth usage is ~480 KB/sec, providing ~10,000× headroom over NVMe Gen4 (~5 GB/sec) [S1, unofficial].
*   **Memory Complexity:** The VRAM working set stays constant at ~6 GB regardless of world size [S1, unofficial]. At any moment, the player is within 30 m of only ~6 GB of high-detail chunks [S1, unofficial].
*   **Strengths:** Eliminates pop-in by ensuring coarse data is always resident [S1, unofficial]. Scales to 10+ km² worlds [S1, unofficial]. Fits within standard frame budgets even for teleports [S1, unofficial].
*   **Limitations:** Requires pre-computed LOD levels [S1, unofficial]. Does not handle dynamic objects natively [S1, unofficial]. Relies on high-bandwidth storage (NVMe) for smooth streaming [S1, unofficial].

## Background
This method is described in the context of the LYRA2 proposal, which combines UVW bijection with a 2-bit OccupancyBitmap [S1, unofficial]. It builds on prior art including id Tech 5 MegaTexture (2011), id Tech 6 Virtual Texturing (2016), NVIDIA GVDB (2018), Unreal Engine 5 Nanite (2022), and Microsoft Flight Simulator 2024 (2024) [S1, unofficial]. The novelty is the combination with UVW bijection and the 2-bit OccupancyBitmap [S1, unofficial].

## Sources
[S1] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
