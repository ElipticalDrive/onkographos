# Dynamic Parallelism GigaVoxels

Also called: GigaVoxels DP, GigaVoxels DP Starvation-Less Render, Starvation-Less Render and Production for Large and Detailed Volumetric Worlds

## Overview
Dynamic Parallelism GigaVoxels is a real-time volume rendering method for large, detailed volumetric worlds that eliminates GPU-core starvation by executing rendering and brick production tasks concurrently via CUDA Dynamic Parallelism [S1]. Unlike the original GigaVoxels method, which relied on CPU-driven synchronization between alternating rendering, stream-reduction, and production passes, this approach allows rendering threads to asynchronously launch production tasks for missing bricks, maintaining near-optimal GPU occupancy [S1].

## How it works
### Inputs and Outputs
*   **Input:** A large volumetric world defined by procedural or static data; camera parameters (position, direction, field of view); screen resolution.
*   **Output:** A rendered image with opacity and color per pixel.

### Data Structures
The method relies on constant-size voxel bricks stored in a pool to compress empty space and manage dynamic caching [S1].

1.  **Brick Pool:** A large 3D texture atlas acting as the brick cache. Each texel stores opacity and material parameters (color, normal). Bricks are $8^3$ voxels in the implementation [S1].
2.  **Indirection Table:** Maps a brick position (XYZ coordinates + Level of Detail) to a slot in the Brick Pool or a special state value (`empty`, `missing`, `inProduction`). Implemented as a clipmap [S1].
3.  **Inverse Indirection Table:** Maps each Brick Pool slot to the position (XYZ + LOD) of the corresponding brick. Used to invalidate bricks during LRU eviction [S1].
4.  **Timestamp Buffer:** A buffer the size of the Brick Pool storing the last timestamp (frame number) at which the corresponding brick was accessed. Used for LRU management [S1].
5.  **Free Slot List:** A fixed-size continuous buffer list of available Brick Pool slots. Slots are available if never used, freed by LRU, or fallen out of the clipmap. Capacity is 10% of the Brick Pool capacity to prevent regeneration during normal traversal [S1].
6.  **Ray Payload Buffer:** A screen-size buffer storing ray state. Each entry contains:
    *   Distance traveled ($t$).
    *   RGBA color accumulated.
    *   Boolean lock (to prevent concurrent execution of the same pixel).
7.  **Clipmap Width:** The width of the clipmap is calculated as:
    $$ \text{clipmapWidth} = \left\lfloor \frac{\text{screenWidth}}{\text{screenHeight}} \cdot \frac{\text{screenHeight}}{\text{brickWidth}} \cdot \frac{1}{\tan(\text{Lov}/2)} \right\rfloor $$
    where $\text{Lov}$ is the Level of View distance parameter. In examples, this value is 3003 [S1].

### Parameters
*   **CUDA Dynamic Parallelism:** Version 2 (CDP2) is used [S1].
*   **Brick Size:** $8^3$ voxels [S1].
*   **LOD Levels:** 8 levels were sufficient in examples [S1].
*   **Task Launch Size:** Initial rendering tasks launch rays for $32 \times 16$ pixels. Size varies at later relaunches [S1].

### Algorithm Steps

#### 1. Rendering Task
The rendering task processes rays for a block of pixels.

1.  **Initialization:** Launch a ray-tracing thread for every pixel in tasks of $32 \times 16$ pixels [S1].
2.  **Lock Acquisition:** Each thread attempts to acquire its pixel lock using `atomicCAS` on `payload.lock`. If the lock is already held, the thread returns [S1].
3.  **Ray Marching Loop:** While the accumulated opacity `payload.color.a` is less than 1:
    a.  Compute current position $p = \text{ray.origin} + \text{ray.direction} \times \text{payload.t}$ [S1].
    b.  Determine the brick index for position $p$ at the current LOD using `getBrickIndex(p)` [S1].
    c.  Attempt to claim the brick for production using `atomicCAS(indirectionTable[brickIndex], missing, inProduction)` [S1].
    d.  **Case: Missing Brick:** If `atomicCAS` returns `missing`:
        i.  Save the current ray state (position, accumulated color) to `Ray Payload Buffer` [S1].
        ii. Release the lock by setting `payload.lock` to `false` [S1].
        iii. Launch a **Production Task** for this `brickIndex` using CUDA Dynamic Parallelism [S1].
        iv. Return from the current thread [S1].
    e.  **Case: In-Production Brick:** If `atomicCAS` returns `inProduction`:
        i.  Release the lock by setting `payload.lock` to `false` [S1].
        ii. Return from the current thread to wait for the brick to be produced [S1].
    f.  **Case: Empty Brick:** If `atomicCAS` returns `empty`:
        i.  Call `skipBrick(brickIndex, ray, payload)` to update `payload.t` to skip past the empty brick [S1].
    g.  **Case: Existing Brick:** If `atomicCAS` returns a valid slot index:
        i.  Sample the brick at position $p$ using `sampleBrick(slot, p)` [S1].
        ii. Compute shading `c` from the sampled data `d` [S1].
        iii. Update `payload.color` and `payload.t` based on the sample [S1].

#### 2. Production Task
Launched asynchronously by a rendering thread when a missing brick is encountered.

1.  **Voxel Computation:** One thread per voxel in the $8^3$ brick computes the voxel data in parallel. Thread 0 is responsible for data structure updates [S1].
2.  **Empty Brick Handling:** If the computed voxel data is empty:
    a.  Thread 0 updates `indirectionTable[brickIndex]` to `empty` [S1].
    b.  The task ends [S1].
3.  **Non-Empty Brick Handling:**
    a.  Thread 0 obtains a slot from the `Free Slot List` using `atomicAdd` on `slotListIndex` [S1].
    b.  If `slotListIndex` exceeds the list capacity, stop all production, regenerate the list, and relaunch full-screen ray tracing [S1].
    c.  Store the computed voxels into `brickPool[brickSlot, voxelIndex]` [S1].
    d.  Thread 0 updates `indirectionTable[brickIndex]` with the obtained `brickSlot` [S1].
4.  **Restart Rendering:**
    a.  Thread 0 calculates the screen-space bounding box of the brick using `getBrickBbox(brickIndex)` [S1].
    b.  Launch a new **Rendering Task** for all pixels in this bounding box using CUDA Dynamic Parallelism [S1].
5.  **Ray Restart Validation:**
    a.  Restarted rendering threads attempt to acquire their respective pixel lock via `atomicCAS` [S1].
    b.  If successful, reload the state from `Ray Payload Buffer` and continue ray marching [S1].
    c.  If failed (lock held by another thread or ray already finished), stop immediately [S1].

#### 3. LRU Management and Free Slot List Maintenance
1.  **Timestamp Update:** On every access to a brick slot (read or write), update the `Timestamp Buffer` with the current frame timestamp [S1].
2.  **List Regeneration (Frame Start):**
    a.  Sort slots in the `Timestamp Buffer` using GPU radix sort to determine LRU order [S1].
    b.  Fill the `Free Slot List` with the least recently used slots [S1].
3.  **Freeing Bricks:**
    a.  For bricks in the `Free Slot List`, use the `Inverse Indirection Table` to find their position in the `Indirection Table` [S1].
    b.  Set the state of those positions to `missing` [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Rendering Task Core Loop
def render_task(ray_index):
    ray = get_ray(ray_index)
    payload = payload_buffer[ray_index]
    
    # Acquire lock for this pixel
    if atomic_cas(payload.lock, False, True):
        return

    while payload.color.a < 1.0:
        p = ray.origin + ray.direction * payload.t
        brick_index = get_brick_index(p)
        
        # Try to claim brick for production
        brick_slot = atomic_cas(indirection_table[brick_index], MISSING, IN_PRODUCTION)
        
        if brick_slot == MISSING:
            # Save state and launch production
            payload.lock = False
            payload_buffer[ray_index] = payload
            launch_brick_production(brick_index)
            return
        elif brick_slot == IN_PRODUCTION:
            # Brick is being produced, release lock and wait
            payload.lock = False
            payload_buffer[ray_index] = payload
            return
        elif brick_slot == EMPTY:
            # Skip empty brick
            skip_brick(brick_index, ray, payload)
        else:
            # Brick exists, sample it
            d = sample_brick(brick_slot, p)
            c = compute_shading(d)
            # Update payload with shading result (implementation detail not fully specified in source)
            pass

# Production Task
def production_task(brick_index, voxel_index):
    p = get_position(brick_index, voxel_index)
    d = compute_volume_data(p) # Custom procedural/static evaluation
    
    if is_empty(d):
        if voxel_index == 0:
            indirection_table[brick_index] = EMPTY
    else:
        if voxel_index == 0:
            # Get slot from Free Slot List
            slot_idx = atomic_add(slot_list_index, 1)
            if slot_idx >= free_slot_list_capacity:
                # Handle overflow: stop production, regenerate list, relaunch full screen
                regenerate_free_slot_list()
                launch_full_screen_render()
                return
            brick_slot = free_slot_list[slot_idx]
        
        # Store voxel data
        brick_pool[brick_slot, voxel_index] = d
        
        if voxel_index == 0:
            # Update indirection table
            indirection_table[brick_index] = brick_slot
            
            # Restart rendering for pixels covering this brick
            brick_bbox = get_brick_bbox(brick_index)
            launch_ray_tracing(brick_bbox)

# Ray Restart Validation (inside launched render task)
def ray_restart_validation(ray_index):
    payload = payload_buffer[ray_index]
    if atomic_cas(payload.lock, False, True):
        # Successfully acquired lock, reload state and continue
        ray = get_ray(ray_index) # Or reload from buffer
        # Continue marching loop
    else:
        # Lock failed, ray is already active or finished
        return
```

### Edge Cases and Pitfalls
*   **Data Race:** A race condition exists between a ray seeing `inProduction` and releasing its lock, while production finishes and attempts to restart the ray. The restart thread may fail to acquire the lock, leaving the ray un-terminated and the pixel empty. This occurs approximately once every 1000 frames in tests [S1].
*   **Parallel Domain Mismatch:** Neighbor pixels on screen do not correspond to neighbor voxels in bricks. A rendering warp can touch several bricks, while a single brick can be requested by several rays, requiring careful scheduling to avoid contention [S1].
*   **List Capacity Overflow:** If the `Free Slot List` index exceeds its capacity, all production must stop, the list must be regenerated, and full-screen ray tracing must be relaunched [S1].
*   **Sanity Fix:** An extra full-screen render pass is relaunched until no pixel is empty to ensure completeness [S1].

## Operating characteristics
*   **Performance:** Achieves a 2x performance gain compared to the original GigaVoxels approach [S1]. In tests at 1500x1000 resolution on an Nvidia 4080, rendering took 12.8ms compared to 20.2ms for the original method [S1].
*   **GPU Occupancy:** Near-optimal GPU core occupancy due to asynchronous execution of rendering and production tasks, avoiding the starvation caused by CPU synchronization in static parallelism models [S1].
*   **Memory:** Uses a fixed-size Brick Pool and Free Slot List (10% of pool capacity). The Indirection Table is implemented as a clipmap with a width dependent on screen resolution and field of view [S1].
*   **Strengths:** Eliminates CPU-GPU synchronization bottlenecks; handles large, detailed worlds with mostly opaque objects; supports procedural brick producers (e.g., Perlin noise, SDFs) efficiently [S1].
*   **Limitations:** Requires CUDA Dynamic Parallelism (CDP2); complex scheduling logic to handle data races and LRU management; stress tests (e.g., moving back through a full-screen wall) can require up to 25% of the Free Slot List capacity [S1].

## Background
*   **Origin:** Proposed by Antoine Richermoz and Fabrice Neyret from INRIA / LJK (CNRS, UGA, INP-G), France [S1].
*   **Motivation:** The original GigaVoxels method [Crassin et al. 2009] used an octree of bricks and CPU-driven task scheduling. This caused efficiency losses due to synchronizations between iterated alternate invocations of rendering, stream-reduction, and production passes, leading to GPU-core starvation [S1].
*   **Development:** The method replaces static parallelism with CUDA Dynamic Parallelism to allow rendering threads to launch production tasks directly on the GPU, running them asynchronously [S1]. It uses clipmaps instead of octrees for the indirection table to support efficient space-skipping and LOD hierarchy [S1].
*   **Usage:** Used for real-time walk-throughs of very large and detailed volumetric worlds made of mostly opaque objects, particularly in prototypes involving procedural brick producers [S1].

## Sources
[S1] GigaVoxels DP: Starvation-Less Render and Production for Large and Detailed Volumetric Worlds Walkthrough, https://hal.science/hal-04654692v1, fetched 2026-10-26
