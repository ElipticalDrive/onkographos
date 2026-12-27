# Broad-phase Collision Detection (Sweep and Prune)

Also called: GPU Broad-phase collision system, Sweep and Prune

## Overview
A broad-phase collision detection algorithm that sorts projected extents of objects' bounding boxes on cartesian axes to determine overlaps [S1, unofficial]. It sets itself apart from narrow-phase methods by using a parallel scan for out-of-order indices on GPU-sorted records to filter overlapping pairs before narrow-phase testing [S1, unofficial].

## How it works
**Inputs:** A set of $N$ objects, each represented by an Axis-Aligned Bounding Box (AABB) [S1, unofficial].
**Outputs:** A list of AABBs that overlap in all three dimensions, returned for narrow-phase collision detection on the CPU [S1, unofficial].

**Data Structures:**
1.  **AABB List:** Each object $k$ has an AABB defined by minimum and maximum coordinates $(min_x, min_y, min_z)$ and $(max_x, max_y, max_z)$ [S1, unofficial].
2.  **Sort Records:** A list of $2N$ records, one for each face of an AABB [S1, unofficial].
    *   **Fields:**
        *   `coordinate`: The scalar value of the min or max extent along the current axis (e.g., $x$) [S1, unofficial].
        *   `object_index`: The integer ID of the object ($0 \dots N-1$) [S1, unofficial].
        *   `type_bit`: A bit flag (0 for min, 1 for max) [S1, unofficial].
    *   **Layout:** Packed or structured array for efficient GPU sorting [G].

**Algorithm Steps:**

1.  **Compute AABBs:** Compute the axis aligned bounding boxes (AABBs) of the objects using parallel reduction max and min on the input meshes [S1, unofficial].
2.  **Generate Sort Records:** Generate a list of records from the AABBs, where each AABB contributes two records: the max/min AABB-coordinates combined with an object index and a bit indicating if it is max or min [S1, unofficial].
3.  **Sort:** Sort the list with respect to the x-coordinate [S1, unofficial].
4.  **Scan for Overlaps (X-axis):** Scan for out-of-order indices in parallel [S1, unofficial]. Out-of-order means a min index of one bounding box is not followed by the max index of the same AABB but by an index of another AABB [S1, unofficial].
5.  **Generate Overlap List:** Generate a new list of AABBs which overlap in x-projection from the AABBs associated with the out-of-order indices [S1, unofficial].
6.  **Deduplicate:** Use the min/max bit to ensure every collision is detected only once [S1, unofficial].
7.  **Refine by Y- and Z-axis:** Repeat the process in y- and z-directions using the overlap list from the previous scan [S1, unofficial].
8.  **Return:** Return the small list of actually overlapping AABBs for narrow-phase collision detection on the CPU [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def broad_phase_sweep_and_prune(objects):
    """
    objects: List of dicts with keys 'id', 'min', 'max' (vectors).
    Returns: List of tuples (id_a, id_b) where id_a < id_b.
    """
    def sweep_axis(obj_list, axis):
        # Step 2: Generate 2N records
        records = []
        for obj in obj_list:
            records.append((obj['min'][axis], obj['id'], 0)) # 0 for min
            records.append((obj['max'][axis], obj['id'], 1)) # 1 for max
        # Step 3: Sort by coordinate
        records.sort(key=lambda r: r[0])
        # Step 4 & 5: Scan for out-of-order indices and collect overlaps
        overlaps = set()
        active = set()
        for coord, obj_id, type_bit in records:
            if type_bit == 0: # Min
                # Object starts. It overlaps with all currently active objects.
                for other_id in active:
                    pair = (min(obj_id, other_id), max(obj_id, other_id))
                    overlaps.add(pair)
                active.add(obj_id)
            else: # Max
                # Object ends. Remove from active set.
                active.discard(obj_id)
        return overlaps

    # Step 1: Compute AABBs (assumed pre-computed per evidence)
    # Step 3 & 4: Sort and scan X-axis
    overlaps_x = sweep_axis(objects, 'x')
    # Step 5: Refine by Y-axis
    candidate_ids_x = set()
    for a, b in overlaps_x:
        candidate_ids_x.add(a)
        candidate_ids_x.add(b)
    candidate_objects_x = [obj for obj in objects if obj['id'] in candidate_ids_x]
    overlaps_xy = sweep_axis(candidate_objects_x, 'y')
    # Step 6: Refine by Z-axis
    candidate_ids_y = set()
    for a, b in overlaps_xy:
        candidate_ids_y.add(a)
        candidate_ids_y.add(b)
    candidate_objects_y = [obj for obj in objects if obj['id'] in candidate_ids_y]
    overlaps_xyz = sweep_axis(candidate_objects_y, 'z')
    # Step 7: Return
    return list(overlaps_xyz)
```

**Parameters:**
*   **Sorting Algorithm:** Parallel Radix Sort. The specific variant (e.g., 4-way parallel) is not detailed in the method description but is cited as the core accelerator [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Floating point precision in coordinate comparison can lead to missed overlaps or false positives. The source notes that the GPU sorter lifts previously imposed limitations on sorting precision [S1, unofficial].
*   **Boundary Conditions:** The scan must correctly handle the transition from min to max. The "out-of-order" definition is critical: a min of A is out of order if it is not followed by the max of A [S1, unofficial].

## Subtopics

### Sweep and Prune Collision Detection
A variant that performs a swept collision check over a movement length by dividing the path into segments and using binary search to find the exact collision boundary [S2, unofficial].
**Steps:**
1. Initialize `clear = 0` [S2, unofficial].
2. Loop `i` from 1 to `count`. Calculate `boundary = extent * i / count`. If `hit(boundary)` is true, perform binary search: loop `j` from 0 to 15. Calculate `mid = (clear + boundary) * 0.5f`. If `hit(mid)` is true, set `boundary = mid`, else set `clear = mid`. After binary search, if `contact(boundary)` is true, return true. Else, set `clear = boundary` [S2, unofficial].
3. If the loop completes without returning true, return false [S2, unofficial].
**Parameter:**
*   Walk movement budget limit: 4096 steps. Exceeding this throws a `collisionError` with code `ResourceExhausted` [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by the sorting step. The source states that sorting accounts for about 70% of the overall performance [S1, unofficial]. The implementation relies on a GPU linear-time sorting framework [S1, unofficial].
*   **Memory Complexity:** $O(N)$ for storing the AABBs and the $2N$ sort records [G].
*   **Measured Performance:** On an NVIDIA Quadro FX 5600, the GPU implementation shows a 1.5x to 2.0x speedup compared to a highly optimized CPU implementation using an optimized radix sort on a quad dual-core AMD Opteron 275 processor with 6 GB memory [S1, unofficial]. The GPU becomes more efficient with increasing data size [S1, unofficial].
*   **Strengths:** Highly parallelizable on GPU; efficient for large numbers of objects; reduces narrow-phase checks significantly [G].
*   **Limitations:** Sorting is the bottleneck; performance degrades if the sorting algorithm is not optimized for the specific hardware; requires AABB representation [G].

## Background
The method is based on the sweep and prune strategy, a broad-phase algorithm developed for collision detection [S1, unofficial]. The specific GPU implementation described was presented in a paper by Linh et al., submitted to COMPUTER GRAPHICS Forum in 2009, which introduced a fast 4-way parallel radix sorting system on GPUs [S1, unofficial].

## Sources
[S1] Fast 4-way parallel radix sorting on GPUs, https://www.sci.utah.edu/~csilva/papers/cgf.pdf, fetched 2026-10-29 (unofficial)
[S2] MrNeRF/LichtFeld-Studio, https://github.com/MrNeRF/LichtFeld-Studio, fetched 2026-10-27 (unofficial)
