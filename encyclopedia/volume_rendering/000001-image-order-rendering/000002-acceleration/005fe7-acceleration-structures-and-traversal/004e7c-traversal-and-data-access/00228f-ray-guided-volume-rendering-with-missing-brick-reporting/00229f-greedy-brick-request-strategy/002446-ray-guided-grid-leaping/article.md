# Ray-Guided Grid Leaping

Also called: Out-of-core ray-guided rendering

## Overview
Ray-Guided Grid Leaping is an out-of-core volume rendering technique that couples the rendering process with the identification of which sub-volumes ('bricks') must be loaded, using ray-sampling characteristics to determine future data requirements in concert with standard ray traversal and accumulation [S1]. It differs from Hadwiger et al. by performing brick lookup once per brick rather than every sample, maintaining a simple ray-marching core, and utilizing an out-of-core, progressive rendering methodology that breaks the GPU-memory-size barrier [S1].

## How it works
**Inputs:**
*   Input volume data existing at a single resolution [S1].
*   Transfer function [S1].
*   Camera parameters [S1].

**Outputs:**
*   Rendered image [S1].
*   Updated GPU texture pool with paged-in bricks [S1].

**Data Structures:**
1.  **Multiresolution Hierarchy:** A preprocess built from the single-resolution input data, consisting of simple multiresolution Cartesian grids (bricks) [S1].
2.  **Lookup Table:** Stores the status for each brick index [S1]. It has three states:
    *   Empty
    *   Non-empty and present on the GPU
    *   Non-empty and absent [S1]
3.  **GPU Hash Table:** A lock-free hash table used to record missing bricks for feedback to the I/O layer [S1].

**Parameters:**
*   **Pixel Error Threshold:** The level of detail is computed to maintain a pixel error of less than one [S1].

**Algorithm Steps:**
1.  **Preprocessing:** Build a multiresolution hierarchy as a preprocess for input data which exist at only one resolution [S1].
2.  **Ray Processing (Per Ray):**
    a.  Compute the level of detail (LOD) required to maintain a pixel error of less than one [S1].
    b.  Compute a brick index from the LOD and the position in the volume [S1].
    c.  Use the brick index to fetch information from the lookup table to identify the brick's state:
        i.  If the brick is **empty**, skip the brick and repeat the process at the brick’s exit point [S1].
        ii. If the brick is **non-empty and present** on the GPU, ray-cast that brick [S1].
        iii. If the brick is **non-empty and absent** from GPU memory, return the finest coarser level available and add the missing entry to the GPU hash table [S1].
3.  **End of Frame:**
    a.  Read back the GPU hash table to host memory [S1].
    b.  Use the read-back data to page in bricks from disk or cache [S1].
    c.  Upload paged-in bricks to a GPU texture pool [S1].
4.  **Subsequent Frame:** Use the portion of the brick pool for sampling [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

EMPTY = 0
NON_EMPTY_PRESENT = 1
NON_EMPTY_ABSENT = 2

def ray_guided_grid_leaping(ray_origin, ray_direction, volume_min, volume_max, brick_size, lookup_table, brick_pool, missing_bricks_hash_table):
    # Compute max t for volume bounds
    t_min_vol = float('-inf')
    t_max_vol = float('inf')
    for i in range(3):
        if ray_direction[i] != 0.0:
            t1 = (volume_min[i] - ray_origin[i]) / ray_direction[i]
            t2 = (volume_max[i] - ray_origin[i]) / ray_direction[i]
            t_min_vol = max(t_min_vol, min(t1, t2))
            t_max_vol = min(t_max_vol, max(t1, t2))
    t_max_vol = max(0.0, t_max_vol)

    t = 0.0
    color = [0.0, 0.0, 0.0, 0.0]
    alpha = 0.0

    # DDA initialization
    step = [1 if d >= 0 else -1 for d in ray_direction]
    t_max = [0.0, 0.0, 0.0]
    t_delta = [0.0, 0.0, 0.0]
    brick_idx = [0, 0, 0]

    for i in range(3):
        if ray_direction[i] != 0.0:
            t_delta[i] = brick_size / abs(ray_direction[i])
            # Correct fractional distance to next brick boundary for any sign
            frac = ray_origin[i] - math.floor(ray_origin[i] / brick_size) * brick_size
            if step[i] > 0:
                t_max[i] = (brick_size - frac) / ray_direction[i]
            else:
                t_max[i] = -frac / ray_direction[i]
            brick_idx[i] = int(math.floor(ray_origin[i] / brick_size))
        else:
            t_max[i] = float('inf')
            t_delta[i] = float('inf')

    while t < t_max_vol:
        # 1. Compute LOD to maintain pixel error < 1 [S1]
        # Standard LOD selection based on step size [G]
        lod = max(0, int(-math.log2(max(t_delta[0], t_delta[1], t_delta[2]) / 1.0)))

        # 2. Compute brick index from LOD and position [S1]
        lod_scale = brick_size * (2 ** lod)
        current_brick_idx = tuple(b // lod_scale for b in brick_idx)
        brick_key = (lod, current_brick_idx)

        # 3. Lookup Brick Status [S1]
        status = lookup_table.get(brick_key)

        if status == EMPTY:
            # Skip to exit point
            t_next = min(t_max[0], t_max[1], t_max[2])
            t = t_next
            for i in range(3):
                if t_next == t_max[i]:
                    brick_idx[i] += step[i]
                    t_max[i] += t_delta[i]
            continue

        elif status == NON_EMPTY_PRESENT:
            # Ray-cast the present brick
            brick_data = brick_pool.get(brick_key)
            color, alpha, t = ray_cast_brick(ray_origin, ray_direction, t, brick_data, color, alpha)
            t_next = min(t_max[0], t_max[1], t_max[2])
            t = t_next
            for i in range(3):
                if t_next == t_max[i]:
                    brick_idx[i] += step[i]
                    t_max[i] += t_delta[i]

        elif status == NON_EMPTY_ABSENT:
            # Return finest coarser level available [S1]
            missing_bricks_hash_table.insert(brick_key)
            coarser_lod = lod + 1
            coarser_scale = brick_size * (2 ** coarser_lod)
            coarser_brick_idx = tuple(b // coarser_scale for b in brick_idx)
            coarser_key = (coarser_lod, coarser_brick_idx)
            coarser_data = brick_pool.get(coarser_key)
            color, alpha, t = ray_cast_brick(ray_origin, ray_direction, t, coarser_data, color, alpha)
            t_next = min(t_max[0], t_max[1], t_max[2])
            t = t_next
            for i in range(3):
                if t_next == t_max[i]:
                    brick_idx[i] += step[i]
                    t_max[i] += t_delta[i]

    return color

def ray_cast_brick(ray_origin, ray_direction, t_start, brick_data, color, alpha):
    # Standard ray-marching accumulation within brick bounds [G]
    brick_min = [b * brick_size for b in brick_data.brick_idx]
    brick_max = [m + brick_size for m in brick_min]
    t_local_start = max(t_start, 
        (brick_min[0] - ray_origin[0]) / ray_direction[0] if ray_direction[0] != 0 else float('-inf'),
        (brick_min[1] - ray_origin[1]) / ray_direction[1] if ray_direction[1] != 0 else float('-inf'),
        (brick_min[2] - ray_origin[2]) / ray_direction[2] if ray_direction[2] != 0 else float('-inf'))
    t_local_end = min(t_start + brick_size / max(abs(ray_direction[0]), abs(ray_direction[1]), abs(ray_direction[2])),
        (brick_max[0] - ray_origin[0]) / ray_direction[0] if ray_direction[0] != 0 else float('inf'),
        (brick_max[1] - ray_origin[1]) / ray_direction[1] if ray_direction[1] != 0 else float('inf'),
        (brick_max[2] - ray_origin[2]) / ray_direction[2] if ray_direction[2] != 0 else float('inf'))

    t = t_local_start
    while t < t_local_end:
        pos = ray_origin + ray_direction * t
        sample = brick_data.sample(pos)
        color, alpha = standard_volume_accumulate(color, alpha, sample)
        t += 1.0 # Sample spacing [G]
    return color, alpha, t

def standard_volume_accumulate(color, alpha, sample):
    # Standard front-to-back compositing [G]
    c, a = sample.color, sample.alpha
    new_alpha = alpha + (1.0 - alpha) * a
    new_color = color + (1.0 - alpha) * c * a
    return new_color, new_alpha

def end_of_frame_processing(missing_bricks_hash_table, brick_pool, disk_cache):
    """
    Handles I/O for missing bricks identified during the frame.
    """
    # 1. Read back GPU hash table to host memory [S1]
    missing_bricks = missing_bricks_hash_table.read_back_to_host()

    # 2. Page in bricks from disk or cache [S1]
    paged_bricks = []
    for brick_idx in missing_bricks:
        data = disk_cache.load(brick_idx)
        paged_bricks.append((brick_idx, data))

    # 3. Upload paged-in bricks to GPU texture pool [S1]
    for brick_idx, data in paged_bricks:
        brick_pool.upload(brick_idx, data)

    # 4. Clear hash table for next frame
    missing_bricks_hash_table.clear()
```

**Edge Cases and Pitfalls:**
*   **Precision:** The level of detail calculation must ensure pixel error remains below one to maintain visual fidelity while optimizing performance [S1].
*   **Boundaries:** When skipping empty bricks, the algorithm must correctly calculate the exit point to resume marching [S1].
*   **Missing Data:** If a brick is non-empty but absent, the system must gracefully degrade to the finest coarser level available rather than failing [S1].

## Subtopics

### Greedy Brick Request Strategy
A strategy where a ray requests intermediate levels of detail (bricks) along its path when a resolution is missing, flooding the hash table with requests [S1]. It is chosen when iterative refinement and responsive image convergence are prioritized over single-frame completeness [S1]. [Link](2843-greedy-brick-request-strategy.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** The renderer is designed to render massive datasets extremely fast on commodity GPU hardware [S1]. It breaks the GPU-memory-size barrier that limits data sizes in prior work [S1].
*   **Scaling:** The methodology allows graceful scaling down to consumer-level graphics cards [S1].
*   **Strengths:**
    *   Performs brick lookup once per brick instead of every sample, maintaining a simple and familiar ray-marching core [S1].
    *   Utilizes modern GPU features to implement a lock-free feedback data structure, enabling the implementation to spend more time computing on the GPU and less time pushing data around [S1].
    *   Out-of-core, progressive rendering methodology breaks the GPU-memory-size barrier [S1].
*   **Limitations:** Not given in the sources [S1].
*   **When to use:** When rendering massive datasets on commodity GPU hardware where GPU memory is insufficient to hold the entire volume [S1].
*   **When not to use:** The method is specifically aimed at volume rendering highly anisotropic data streamed real-time from high-resolution microscopes [S1].

## Background
Ray-Guided Grid Leaping is reminiscent of the recent work of Hadwiger et al. [2] and Engel’s CERA-TVR [26], which in turn is based on the Gigavoxels system [3] [S1]. It shares with Hadwiger et al. the requirement of a set of simple multiresolution Cartesian grids and an OpenGL-based table to report missing bricks [S1]. From the CERA-TVR system, it inherits the idea to only recompute and request grid cells at boundaries [S1]. The work provides new depth to discussions of parameters relevant in the development of a ray-guided direct volume renderer, including strategies for loading higher resolution data, issues surrounding bricking and brick sizes, and the effect of brick layout strategies on large volume access times [S1].

## Sources
[S1] An Analysis of Scalable GPU-Based Ray-Guided Volume Rendering, https://pmc.ncbi.nlm.nih.gov/articles/PMC4260263/, fetched 2026-10-26
