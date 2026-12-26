# Warp-level Culling

Also called: Warp-level Splat Culling

## Overview
Warp-level Culling is a pre-computation optimization that rejects splats with no geometric overlap to a pixel's sub-tile before performing expensive alpha evaluation, reducing memory fetches and compute load while maintaining bit-identical output [S1]. It differs from standard blending by inserting a cheap boolean bounding box overlap check before the expensive Gaussian alpha evaluation, reducing instruction count and memory traffic [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A batch of 32 splats containing bounding box data, and a sub-tile of 32 pixels arranged in an 8×4 grid [S1].
*   **Output:** A 32-bit bitmask indicating which splats intersect the sub-tile, allowing threads to skip non-contributing splats during the rendering phase [S1].

**Data Structures**
*   **Splat Bounding Box:** Axis-aligned rectangle defined by minimum and maximum screen-space coordinates $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$ [S1].
*   **Sub-tile:** Rectangular region of 32 pixels, specifically an 8×4 grid [S1].
*   **Bitmask:** 32-bit integer where bit $i$ is set to 1 if splat $i$ intersects the sub-tile, and 0 otherwise [S1].

**Steps**
1.  **Subdivision:** Subdivide image tiles into sub-tiles of 32 pixels (8×4 grid) and map each pixel in the sub-tile to a unique thread in a warp [S1].
2.  **Batching:** Iterate through splat batches in chunks of 32, mapping the warp's 32 threads to the 32 splats in the current batch [S1].
3.  **Geometric Intersection Test:** Each thread pulls the bounding box of its assigned splat and performs a boolean geometric intersection test against the sub-tile boundaries [S1].
4.  **Bitmask Creation:** Threads share intersection results using the ballot primitive to aggregate them into a 32-bit bitmask [S1].
5.  **Culling:** Each thread iterates through the 32 splats in the batch, checks the bitmask, and skips loading full splat data and evaluating alpha for splats with a 0 bit [S1].

**Formulas**
The axis-aligned bounding box (AABB) overlap test determines intersection between a splat's bounding box and the sub-tile boundaries [S1]:
$$x_{\text{overlap}} = (x_{\min}^{\text{splat}} < x_{\max}^{\text{sub}}) \land (x_{\max}^{\text{splat}} > x_{\min}^{\text{sub}})$$
$$y_{\text{overlap}} = (y_{\min}^{\text{splat}} < y_{\max}^{\text{sub}}) \land (y_{\max}^{\text{splat}} > y_{\min}^{\text{sub}})$$
$$\text{intersects} = x_{\text{overlap}} \land y_{\text{overlap}}$$
where $(x_{\min}^{\text{splat}}, y_{\min}^{\text{splat}}, x_{\max}^{\text{splat}}, y_{\max}^{\text{splat}})$ are the splat's screen-space bounds, and $(x_{\min}^{\text{sub}}, y_{\min}^{\text{sub}}, x_{\max}^{\text{sub}}, y_{\max}^{\text{sub}})$ are the sub-tile boundaries [S1].

**Parameters**
*   **Sub-tile size:** 32 pixels, arranged in an 8×4 grid [S1].
*   **Batch processing unit:** 32 splats per warp iteration [S1].

**Edge Cases and Pitfalls**
*   **Synchronization Stalls:** The general blend stage suffers from stalled threads at synchronization fences due to uneven work distribution among threads [S1]. The warp-level culling kernel ingests splat batches in multiples of 32 to mitigate this [S1]. However, the culling step itself avoids block-wide synchronization fences by using warp-level lock-step execution, meaning the ballot primitive does not create stalls [S1].
*   **Workload Imbalance:** Not all splats in a tile overlap and contribute to a pixel, creating an uneven distribution of work among threads [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

WARP_SIZE = 32

def warp_ballot(warp_predicates):
    # Simulates hardware warp ballot: returns a 32-bit integer where bit i is set if thread i's predicate is true.
    # In hardware, all threads in the warp execute this lock-step and receive the identical mask.
    mask = 0
    for i in range(WARP_SIZE):
        if warp_predicates[i]:
            mask |= (1 << i)
    return mask

def evaluate_gaussian_alpha(splat_data, pixel_coords):
    # Standard 2D Gaussian evaluation [G]
    dx = splat_data.x - pixel_coords.x
    dy = splat_data.y - pixel_coords.y
    var_x = splat_data.var_x
    var_y = splat_data.var_y
    return splat_data.opacity * math.exp(-0.5 * (dx*dx/var_x + dy*dy/var_y))

def warp_level_culling(thread_id, splat_batch, sub_tile_bounds, pixel_coords):
    # Step 1 & 2: Map thread to splat index (0-31)
    splat_index = thread_id

    # Step 3: Geometric Intersection Test
    splat = splat_batch[splat_index]
    sx_min, sy_min, sx_max, sy_max = splat.bounding_box
    st_x_min, st_y_min, st_x_max, st_y_max = sub_tile_bounds

    # Boolean overlap check for axis-aligned rectangles
    x_overlap = (sx_min < st_x_max) and (sx_max > st_x_min)
    y_overlap = (sy_min < st_y_max) and (sy_max > st_y_min)
    intersects = x_overlap and y_overlap

    # Step 4: Bitmask Creation
    # In hardware, all 32 threads execute this lock-step.
    # We simulate the warp state for the ballot primitive.
    warp_predicates = [False] * WARP_SIZE
    warp_predicates[thread_id] = intersects
    bitmask = warp_ballot(warp_predicates)

    # Step 5: Culling during rendering loop
    for i in range(WARP_SIZE):
        is_contributing = (bitmask >> i) & 1
        if is_contributing:
            splat_data = splat_batch[i]
            alpha = evaluate_gaussian_alpha(splat_data, pixel_coords)
            # Perform blending with alpha
        else:
            # Skip full data load and alpha evaluation
            pass
```

## Operating characteristics
*   **Time Complexity:** Reduces the number of expensive Gaussian alpha evaluations and memory fetches for non-contributing splats [S1]. The overhead is a cheap boolean bounding box check [S1].
*   **Memory Complexity:** Reduces memory traffic by avoiding loading full splat data for culled splats [S1].
*   **Performance:** Maintains bit-identical output to the baseline (Faster-GS) because it only optimizes the culling of non-contributing splats, not the rendering of contributing ones [S1].
*   **Strengths:** Significant reduction in instruction count and memory traffic for sparse scenes or large tiles [S1].
*   **Limitations:** Not given in the sources.

## Background
Warp-level Culling was introduced to optimize 3D Gaussian Splatting rendering [S1]. It builds on the observation that many splats do not contribute to a given pixel, and that a cheap geometric check can preempt the expensive alpha evaluation [S1]. The method leverages the warp-level ballot primitive, a feature of GPU architectures like NVIDIA's CUDA, to efficiently aggregate intersection results across threads [S1].

## Sources
[S1] Warp-Level Culling for Efficient Blending in 3D Gaussian Splatting, https://doi.org/10.1145/3820019, fetched 2026-11-01
