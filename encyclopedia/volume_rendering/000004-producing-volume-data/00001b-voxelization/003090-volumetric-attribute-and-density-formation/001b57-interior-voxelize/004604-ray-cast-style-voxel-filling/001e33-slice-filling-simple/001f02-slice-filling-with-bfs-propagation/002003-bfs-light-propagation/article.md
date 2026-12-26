# BFS Light Propagation

Also called: Cellular Automata Lighting, Flood Fill Lighting, Light Propagation (BFS), Voxel Light Propagation

## Overview
BFS Light Propagation computes light intensity in a voxel volume by flooding non-opaque space from light sources using a Breadth-First Search (BFS) queue, attenuating intensity by a fixed amount per step [S1, unofficial][S3, unofficial][S5]. It solves the problem of efficiently updating dynamic lighting in voxel worlds where blocks are added, removed, or changed, avoiding the high computational cost of ray-casting or global illumination for every frame [S2, unofficial][S5]. Unlike [Slice Filling with BFS Propagation](1909-slice-filling-with-bfs-propagation.md), which propagates light only within a single slice plane, BFS Light Propagation operates in full 3D volume, handling vertical attenuation and cross-chunk boundaries [S2, unofficial][S3, unofficial]. It differs from [Flood Fill for Minkowski Sum Boundary Identification](14571-flood-fill-for-minkowski-sum-boundary-identification.md) by tracking scalar light intensity values rather than binary boundary states [S2, unofficial].

## How it works
**Inputs and Outputs:**
- **Input:** A voxel grid containing block types (opaque/non-opaque) and light sources; a list of changed voxels (additions, removals, or updates) [S2, unofficial][S3, unofficial].
- **Output:** Updated light intensity values for all voxels in the affected region, stored in a light map [S2, unofficial][S6, unofficial].

**Data Structures:**
- **Voxel Grid:** Stores block types. Opaque blocks block light; transparent or empty blocks allow propagation [S2, unofficial][S3, unofficial].
- **Light Map:** A 1D array indexed by flat voxel coordinate.
    - **Layout (Byte Array):** Each element represents the total light level (0–15) for that voxel [S2, unofficial][S4, unofficial].
    - **Layout (Nibble Packing):** Alternatively, a `uint8_t` array where the upper 4 bits store sky light and the lower 4 bits store block light [S6, unofficial].
- **Propagation Queue:** A FIFO queue storing tuples of `(voxel_index, light_level)` [S1, unofficial][S2, unofficial][S3, unofficial].
- **Removal Queue:** A FIFO queue storing tuples of `(voxel_index, old_light_level)` for propagating light decay [S2, unofficial].
- **Neighbor Strides:** Precomputed offsets for 6-connected neighbors in a padded chunk layout: `[1, -1, PADDED, -PADDED, PADDED*PADDED, -PADDED*PADDED]` [S1, unofficial].

**Parameters:**
- **Attenuation:** Light intensity decreases by 1 per propagation step [S1, unofficial][S3, unofficial][S6, unofficial].
- **Max Light Level:** Typically 15 (4-bit range) [S2, unofficial][S6, unofficial].
- **Opaque Check:** A voxel is opaque if `is_opaque(block_type)` returns true [S1, unofficial][S3, unofficial].

**Algorithm Steps:**

1. **Initialization (Sky Light):**
   - For each column $(x, z)$ in the chunk, iterate $y$ from the top ($chunk\_size.y - 1$) down to 0 [S6, unofficial].
   - If the block at $(x, y, z)$ is opaque, stop the column [S6, unofficial].
   - Otherwise, set the sky light component to the current height-based intensity (starting at 15, decrementing per step) [S6, unofficial].
   - Trigger a flood fill from the top-most non-opaque voxel in the column with the calculated sky light value [S6, unofficial].

2. **Initialization (Block Light Sources):**
   - Initialize the propagation queue with all voxels where `propagated_light > 0` [S1, unofficial].

3. **Processing Added/Changed Light:**
   - While `PropagationQueue` is not empty:
     a. Dequeue $(idx, level)$ [S1, unofficial].
     b. If $level \le 1$, skip [S1, unofficial].
     c. Compute $new\_level = level - 1$ [S1, unofficial].
     d. For each of the 6 neighbors $ni$ of $idx$ (using strides or coordinate offsets):
        i. Check if $ni$ is within bounds [S1, unofficial].
        ii. Check if the block at $ni$ is non-opaque (exists and is not opaque) [S2, unofficial][S3, unofficial].
        iii. Get the current light level $current\_light$ at $ni$ [S3, unofficial].
        iv. If $new\_level > current\_light$:
            - Update $lights[ni] = new\_level$ [S2, unofficial].
            - If $new\_level > 1$, enqueue $(ni, new\_level)$ into `PropagationQueue` [S3, unofficial].

4. **Processing Removed/Occluded Light:**
   - When a light source is removed or a voxel becomes opaque (blocking light):
     a. Identify the affected voxel and its previous light level $L_{old}$ [S2, unofficial].
     b. Enqueue $(voxel\_index, L_{old})$ into the `RemovalQueue` [S2, unofficial].
   - While `RemovalQueue` is not empty:
     a. Dequeue $(idx, L_{old})$ [S2, unofficial].
     b. For each neighbor $ni$:
        i. If $ni$ is within bounds and non-opaque:
           - Get current light $current\_light$ at $ni$ [S2, unofficial].
           - If $current\_light > 0$ and $current\_light < L_{old}$:
               - Set $lights[ni] = 0$ [S2, unofficial].
               - Enqueue $(ni, L_{old})$ into `RemovalQueue` to propagate the decay [S2, unofficial].
           - Else if $current\_light \ge L_{old}$:
               - Enqueue $(ni, current\_light)$ into `PropagationQueue` to re-propagate existing light from other sources [S2, unofficial].

5. **Cross-Chunk Propagation:**
   - When processing a neighbor $ni$ that lies outside the current chunk:
     a. Calculate the target chunk coordinates and local voxel coordinates in the adjacent chunk [S3, unofficial].
     b. Create a `NeighborLightPropagation` event with the side, target voxel, light type, and intensity [S3, unofficial].
     c. Add this event to a list of pending cross-chunk updates [S3, unofficial].
     d. Apply the intensity reduction (decrement by 1 for non-downward propagation) before sending to the neighbor chunk [S3, unofficial].

6. **Flood Fill (Sky Light Specific):**
   - Recursive or iterative flood fill starting from sky-light-exposed voxels [S6, unofficial].
   - Base case: If voxel is out of bounds or opaque, return [S6, unofficial].
   - Update rule: If the incoming light value $v$ is greater than the current sky light $lv$ (or first visit), set sky light to $v$ and enqueue neighbors with $v-1$ [S6, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import collections

def propagate_light(grid, lights, chunk_size, changes):
    """
    grid: 3D list of block types (1 = opaque, 0 = non-opaque)
    lights: 1D list of light levels (0-15)
    chunk_size: tuple (cx, cy, cz)
    changes: list of (index, change_type) where change_type is 'add', 'remove', 'update'
    """
    cx, cy, cz = chunk_size
    PADDED = cx
    strides = [1, -1, PADDED, -PADDED, PADDED * PADDED, -PADDED * PADDED]
    
    propagation_queue = collections.deque()
    removal_queue = collections.deque()
    cross_chunk_events = []

    def is_in_bounds(idx):
        x = idx % PADDED
        y = (idx // PADDED) % cy
        z = idx // (PADDED * cy)
        return 0 <= x < PADDED and 0 <= y < cy and 0 <= z < cz

    def is_opaque(idx):
        return grid[idx] == 1

    def get_neighbors(idx):
        return [idx + s for s in strides if is_in_bounds(idx + s)]

    # 1. Initialize Sky Light (Top-Down)
    for x in range(cx):
        for z in range(cz):
            light_level = 15
            for y in range(cy - 1, -1, -1):
                idx = x + y * PADDED + z * PADDED * cy
                if is_opaque(idx):
                    break
                # Set sky light component (upper 4 bits)
                current_val = lights[idx]
                block_light = current_val & 0x0F
                lights[idx] = (light_level << 4) | block_light
                # Trigger flood fill for sky light
                if light_level > 0:
                    propagation_queue.append((idx, light_level))
                light_level -= 1

    # 2. Process Changes
    for (idx, change_type) in changes:
        if change_type in ('add', 'update'):
            # Check if voxel is a source or became opaque
            if grid[idx] == 0: # Assuming sources are non-opaque with high initial light
                source_level = 15 # Max light for new sources
                if source_level > lights[idx]:
                    lights[idx] = source_level
                    propagation_queue.append((idx, source_level))
            else:
                # Voxel became opaque, trigger removal
                old_level = lights[idx]
                lights[idx] = 0
                removal_queue.append((idx, old_level))
        elif change_type == 'remove':
            # Voxel became empty/transparent, handled by neighbor checks during propagation
            pass

    # 3. Process Propagation Queue (Adding Light)
    while propagation_queue:
        idx, level = propagation_queue.popleft()
        if level <= 1:
            continue
        new_level = level - 1
        neighbors = get_neighbors(idx)
        for ni in neighbors:
            if is_opaque(ni):
                continue
            current_light = lights[ni]
            if new_level > current_light:
                lights[ni] = new_level
                if new_level > 1:
                    propagation_queue.append((ni, new_level))

    # 4. Process Removal Queue (Removing Light)
    while removal_queue:
        idx, old_level = removal_queue.popleft()
        neighbors = get_neighbors(idx)
        for ni in neighbors:
            if is_opaque(ni):
                continue
            current_light = lights[ni]
            if current_light > 0 and current_light < old_level:
                lights[ni] = 0
                removal_queue.append((ni, old_level))
            elif current_light >= old_level:
                propagation_queue.append((ni, current_light))

    # 5. Apply Cross-Chunk Events
    for event in cross_chunk_events:
        # A step the sources do not give is a comment saying so.
        # send_to_neighbor_chunk(event)
        pass

    # 6. Flood Fill (Sky Light Specific)
    # Handled implicitly by the propagation queue seeded with top-exposed voxels.
    # Recursive implementation matches S6: if v > current_sky, set sky light and enqueue neighbors with v-1.
```

## Subtopics

### Voxel Light Propagation via Component-wise Max
- **Definition:** A variant that propagates colored light using component-wise maximum operations across neighbors instead of averaging or simple BFS decrement [S7, unofficial].
- **Mechanism:** Replaces the standard decay with a max-filter approach, where each voxel takes the maximum light value from its neighbors, fading tint at the volume's edge [S7, unofficial].
- **Parameters:** Per-block falloff factor of 0.8 [S7, unofficial].
- **Advantages:** Converges significantly faster than Jacobi diffusion (8 frames vs 179 frames for 8 blocks) and reaches further (15 blocks vs 3 blocks) [S7, unofficial].
- **Pitfalls:** Initial Jacobi diffusion was too slow and decayed exponentially, leaving sealed rooms black [S7, unofficial].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels affected by changes, as each voxel is processed a constant number of times per update [S2, unofficial][S5].
- **Memory Complexity:** $O(V)$ for the light map storage, where $V$ is the number of voxels [S2, unofficial][S6, unofficial].
- **Performance:** Highly efficient for dynamic voxel worlds. The BFS approach ensures that only reachable non-opaque voxels are updated [S5].
- **Strengths:** Simple to implement, handles dynamic changes efficiently, low memory overhead [S2, unofficial][S5].
- **Limitations:** Does not produce soft shadows or diagonal light effects (rhombus/diamond artifacts may appear) [S5]. Requires diagonal spreading to mitigate shape artifacts, which increases computational cost [S5]. Recursion depth in flood fill can cause stack overflow in deep shafts if not implemented iteratively [S6, unofficial].
- **When to Use:** Real-time voxel games with frequent block placement/destruction [S2, unofficial][S5].
- **When Not to Use:** Unsuitable for scenes requiring realistic shadows, global illumination, or diagonal light propagation [S5].

## Background
BFS Light Propagation is widely used in voxel engines like Minecraft, where efficient lighting updates are critical for performance [S2, unofficial][S6, unofficial]. It is often referred to as "Cellular Automata Lighting" or "Flood Fill Lighting" in the context of voxel engines [S1, unofficial][S4, unofficial][S5]. The method was popularized by the need to handle dynamic lighting in large, mutable voxel grids without resorting to expensive ray-tracing or precomputed lightmaps [S5]. Variants using component-wise max operations were developed to address convergence speed and color fidelity issues in earlier diffusion-based approaches [S7, unofficial].

## Sources
[S1] finnbear/voxmesh, https://github.com/finnbear/voxmesh, fetched 2026-10-26 (unofficial)
[S2] generatives/Wrecker, https://github.com/generatives/Wrecker, fetched 2026-10-27 (unofficial)
[S3] afonsolage/projekto, https://github.com/afonsolage/projekto, fetched 2026-10-27 (unofficial)
[S4] rpereira-dev/CubeEngine, https://github.com/rpereira-dev/CubeEngine, fetched 2026-10-27 (unofficial)
[S5] Rendering - Voxel.Wiki, https://voxel.wiki/wiki/rendering/, fetched 2026-10-27
[S6] StormCreeper/Voxel_Game, https://github.com/StormCreeper/Voxel_Game, fetched 2026-10-27 (unofficial)
[S7] Hearthlight: sun/moon shadows, voxel local lights, hand fixed, https://github.com/MeYashverma/Hearthlight/pull/1, fetched 2026-10-26 (unofficial)
