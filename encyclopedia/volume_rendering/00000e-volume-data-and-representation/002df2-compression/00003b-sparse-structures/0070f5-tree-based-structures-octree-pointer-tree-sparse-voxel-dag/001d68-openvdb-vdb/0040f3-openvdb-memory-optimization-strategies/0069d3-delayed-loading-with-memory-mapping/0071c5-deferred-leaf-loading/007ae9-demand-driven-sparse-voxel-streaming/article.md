# Demand-Driven Sparse Voxel Streaming

Also called: Render-driven streaming, Touched-bit streaming

## Overview
Demand-Driven Sparse Voxel Streaming is a memory management strategy where only voxels contributing to visible pixels are loaded into VRAM, leveraging the insight that rendering cost scales with screen resolution rather than world size [S1, unofficial]. Unlike holding the entire world in VRAM, this method maintains only a small working set (e.g., ~6 GB for a 1 km² world) in fast memory while the rest resides on NVMe SSD, enabling the rendering of terabyte-scale voxel worlds on consumer hardware [S1, unofficial]. It builds on [Deferred Leaf Loading](22354-deferred-leaf-loading.md) by adding frame-by-frame asynchronous streaming based on pixel-level visibility [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A large voxel world stored on NVMe SSD, organized into chunks (e.g., $16^3$ voxels per chunk) [S1, unofficial]. A GPU raymarcher [S1, unofficial]. A 2-bit OccupancyBitmap for coarse visibility culling [S1, unofficial].
*   **Output:** A rendered frame where only necessary voxel data is resident in VRAM [S1, unofficial].

**Data Structures:**
1.  **Voxel State Bitmap:** A global bitmap where each bit corresponds to a voxel or chunk, containing two fields per unit: `Occupancy` (1 bit) and `Touched` (1 bit) [S1, unofficial]. The sources describe a "2-bit OccupancyBitmap" where the second bit is the touched flag [S1, unofficial].
2.  **Chunk Metadata:** Tracks residency status (resident in VRAM, evicted, or streaming) [S1, unofficial].

**Parameters:**
*   **Chunk Size:** $16^3$ voxels (16 KB for RGBA8 data) [S1, unofficial].
*   **Eviction Threshold ($K$):** 60 frames [S1, unofficial].
*   **Fallback:** Coarse-LOD pyramid, always resident in VRAM [S1, unofficial].

**Steps:**
1.  **Clear Touched Bits:** At the start of each frame ($T=0$ ms), clear the `Touched` bits in the global bitmap using an AND-mask that preserves occupancy and zeros touched bits. This operation takes ~10 µs [S1, unofficial].
2.  **Raymarching with Touched Tracking:** The GPU raymarcher launches rays for each pixel ($T=0.01$ ms) [S1, unofficial]. For each ray:
    *   Perform DDA through voxel space.
    *   Sample the `Occupancy` bit. If empty, skip via DDA stepping.
    *   If occupied:
        *   If the corresponding chunk is in VRAM, read RGBA data and shade.
        *   If the chunk is NOT in VRAM, read from the coarse-LOD fallback.
        *   Set the `Touched` bit for the accessed voxel/chunk using an atomic operation (`imageAtomicOr`) [S1, unofficial].
3.  **Render Completion:** The frame is completed and presented to the display ($T \approx 10$ ms) [S1, unofficial].
4.  **Streaming Decision:** A background CPU thread runs ($T \approx 12$ ms) [S1, unofficial]:
    *   Identify `touched_chunks()` from the bitmap (~0.5 ms) [S1, unofficial].
    *   Diff against `current_resident_chunks` (~0.1 ms) [S1, unofficial].
    *   Queue NVMe reads for any new chunks that are touched but not resident.
    *   Schedule eviction for chunks not touched for $K=60$ frames [S1, unofficial].
5.  **Data Transfer:** NVMe DMA transfers 1-3 new chunks into VRAM ($T \approx 15$ ms). A typical chunk is 16 KB, so 3 chunks fit in one NVMe block [S1, unofficial].
6.  **Next Frame:** The next frame starts ($T=16.67$ ms) [S1, unofficial].

**Formulas:**
*   Bytes/frame = Pixels per frame $\times$ (Voxels touched / Pixels) $\times$ 32 B [S1, unofficial].
*   At 1080p: $2.1 \times 10^6 \times (5 \times 10^6 / 2.1 \times 10^6) \times 32 \approx 160 \text{ MB}$ [S1, unofficial].
*   At 4K: $8.3 \times 10^6 \times (20 \times 10^6 / 8.3 \times 10^6) \times 32 \approx 640 \text{ MB}$ [S1, unofficial].
*   At 8K: $33 \times 10^6 \times (80 \times 10^6 / 33 \times 10^6) \times 32 \approx 2.5 \text{ GB}$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def demand_driven_streaming_frame(pixels, current_resident_chunks, voxel_bitmap, touched_mask, occupancy_mask, CHUNK_SIZE):
    # T=0 ms: Clear touched bits (~10 µs)
    # AND-mask preserves occupancy, zeros touched bits
    voxel_bitmap &= ~touched_mask

    # T=0.01 ms: GPU raymarcher launches rays for each pixel
    for pixel in pixels:
        ray = generate_ray(pixel)
        while ray_dda_step(ray):
            voxel = ray.position
            if not (voxel_bitmap & occupancy_mask & (1 << voxel)):
                continue
            chunk_id = voxel // CHUNK_SIZE
            if chunk_id in current_resident_chunks:
                color = read_rgba_from_vram(chunk_id, voxel)
                shade_pixel(pixel, color)
            else:
                color = read_coarse_lod(chunk_id, voxel)
                shade_pixel(pixel, color)
            # imageAtomicOr the 'touched' bit
            voxel_bitmap |= (1 << chunk_id)

    # T=~10 ms: Render complete

    # T=~12 ms: CPU thread processes streaming (~0.5 ms + ~0.1 ms)
    touched_chunks = {chunk_id for chunk_id, bit in enumerate(voxel_bitmap) if bit & touched_mask}
    new_chunks = touched_chunks - current_resident_chunks
    for chunk in new_chunks:
        queue_nvme_read(chunk)
    for chunk in current_resident_chunks:
        if chunk_touch_counts[chunk] > 60:
            schedule_eviction(chunk)

    # T=~15 ms: NVMe DMA lands 1-3 new chunks in VRAM
    # T=16.67 ms: Next frame starts
```

**Edge Cases and Pitfalls:**
*   **Blocking:** The renderer never blocks on the SSD. The renderer's responsibility is to report what it needed via the touched bit; the streamer's responsibility is to have it ready for the next frame [S1, unofficial].
*   **Cold Cache:** Initial loads or large camera jumps result in many cache misses. Cold-cache misses fall back to the LOD pyramid, which is always resident [S1, unofficial].
*   **Precision:** The touched bit must be updated atomically (`imageAtomicOr`) to handle concurrent ray updates without race conditions [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Rendering time scales with screen resolution (pixels), not world size. Streaming overhead is amortized across frames and runs asynchronously [S1, unofficial].
*   **Memory Complexity:** VRAM usage is proportional to the visible working set, not the total world size. For a 1 km² world, VRAM usage is ~6 GB instead of 200 GB [S1, unofficial].
*   **Performance:** On an RTX 5060 Ti, a 1080p frame touches ~5M voxels (160 MB at 32 bytes/voxel), 4K touches ~20M voxels (640 MB), and 8K touches ~80M voxels (2.5 GB) [S1, unofficial].
*   **Strengths:** Enables rendering of terabyte-scale worlds on consumer hardware. Low latency due to asynchronous streaming [S1, unofficial].
*   **Limitations:** Requires NVMe SSD for sufficient bandwidth. Visual quality may degrade during rapid camera movement due to fallback LOD [S1, unofficial].

## Background
This method is derived from techniques used in large-scale voxel simulations and games like *Teardown* and *Microsoft Flight Simulator*, which use similar "pixels, not voxels" principles to manage massive datasets [S1, unofficial]. It is an evolution of deferred loading strategies, specifically optimized for real-time raymarching on consumer GPUs [S1, unofficial].

## Sources
[S1] RFC: World-coord-keyed canonical encoding via bidirectional UVW↔RGB atlas (alternative to frame-keyed Sparse3DCache), https://github.com/nv-tlabs/lyra/issues/60, fetched 2026-10-25 (unofficial)
