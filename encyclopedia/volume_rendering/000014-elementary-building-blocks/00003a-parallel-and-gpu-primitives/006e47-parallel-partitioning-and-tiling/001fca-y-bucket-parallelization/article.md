# Y-Bucket Parallelization

Also called: Y-bucket grouping

## Overview
Y-Bucket Parallelization is a parallel algorithm for direct volume rendering that groups polygons into y-buckets to allocate output space and create processing structures, followed by a third component that processes scanlines bottom-to-top using x-buckets for front-to-back visibility [S1].

## How it works
The method processes polygons stored in counter-clockwise order when viewed from outside the grid to recognize boundaries and visibility order [S1].

**Inputs:**
- A set of polygons [S1].
- Number of processors [G].
- Number of scanlines [S1].

**Outputs:**
- Rendered pixel data [G].

**Data Structures:**
1. **Y-Bucket Array:** Stores the count of polygons belonging to each y-bucket [S1].
2. **Output Array:** A common array partitioned to store final pixel data [S1].
3. **X-Bucket Structures:** Linked lists associated with the leftmost pixel of a polygon's horizontal span, maintaining polygons in front-to-back visibility order [S1].

**Steps:**

1. **First Pass (Polygon Distribution):**
    - Each processor distributes polygons into y-buckets based on their vertical extent [S1].
    - Invalidated polygons are excluded [S1].

2. **Second Pass (Bucket Allocation and Structure Creation):**
    - The number of polygons belonging to each y-bucket is determined by accessing the Y-Bucket Array [S1].
    - Space for each y-bucket is allocated by partitioning the common Output Array [S1].
    - The space for one y-bucket is further partitioned into space for each processor to fill within that y-bucket [S1].
    - Each processor creates appropriate y-bucket structures for all polygons it processed in the first pass, excluding those invalidated [S1].
    - This step is transitional; its work per processor is proportional to the number of scanlines, not the number of polygons [S1].

3. **Third Parallelizable Component (Scanline Processing):**
    - Scanlines are processed in order from bottom to top [S1].
    - For each active polygon, information is transferred to an x-bucket data structure associated with the leftmost pixel in which the polygon appears [S1].
    - A linked list of these x-bucket structures is maintained in front-to-back visibility order [S1].
    - This component involves the bulk of the computation [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def y_bucket_parallelization(polygons, num_processors, num_scanlines):
    # Step 1: First Pass - Distribute polygons to y-buckets
    y_bucket_counts = [0] * num_scanlines
    for polygon in polygons:
        if polygon.is_invalidated:
            continue
        for y in range(polygon.y_min, polygon.y_max + 1):
            y_bucket_counts[y] += 1

    # Step 2: Second Pass - Allocate space and create structures
    # Partition common output array based on y_bucket_counts
    output_offsets = [0] * (num_scanlines + 1)
    current_offset = 0
    for y in range(num_scanlines):
        output_offsets[y] = current_offset
        current_offset += y_bucket_counts[y]
    output_offsets[num_scanlines] = current_offset

    # Partition space for each processor within each y-bucket
    processor_offsets = [[0] * num_processors for _ in range(num_scanlines)]
    for y in range(num_scanlines):
        count = y_bucket_counts[y]
        per_proc = count // num_processors
        remainder = count % num_processors
        offset = output_offsets[y]
        for p in range(num_processors):
            processor_offsets[y][p] = offset
            offset += per_proc + (1 if p < remainder else 0)

    # Each processor creates structures for its polygons
    output_array = [None] * output_offsets[num_scanlines]
    for p in range(num_processors):
        for polygon in polygons:
            if polygon.is_invalidated:
                continue
            y = polygon.primary_scanline
            idx = processor_offsets[y][p]
            processor_offsets[y][p] += 1
            output_array[idx] = polygon

    # Step 3: Third Parallelizable Component - Process scanlines
    for y in range(num_scanlines): # Bottom to top
        x_buckets = {}
        for polygon in output_array:
            if polygon is None:
                continue
            if polygon.y_min <= y <= polygon.y_max:
                x_min = polygon.leftmost_pixel
                if x_min not in x_buckets:
                    x_buckets[x_min] = []
                x_buckets[x_min].append(polygon)
                # Sort by front-to-back visibility order [G]
                x_buckets[x_min].sort(key=lambda p: p.z_depth)

        # Perform compositing for the scanline [G]
        for x_min in sorted(x_buckets.keys()):
            alpha_acc = 0.0
            color_acc = [0.0, 0.0, 0.0]
            for polygon in x_buckets[x_min]:
                alpha = polygon.alpha
                color = polygon.color
                color_acc = color_acc + color * alpha * (1.0 - alpha_acc)
                alpha_acc = alpha_acc + alpha * (1.0 - alpha_acc)
            # Store color_acc to output_array at corresponding pixel
```

**Parameters:**
- Number of processors: Determines the partitioning of space within y-buckets [S1].
- Number of scanlines: Determines the work per processor in the second pass, which is proportional to the number of scanlines rather than the number of polygons [S1].

**Edge Cases and Pitfalls:**
- The second pass is a transitional step and can be parallelized by standard techniques, but its workload is small relative to the third pass [S1].
- Polygons must be stored in counter-clockwise order to correctly identify boundaries and visibility order [S1].

## Subtopics

### [Parallel Direct Volume Rendering with Y-Buckets and X-Buckets](2123-parallel-direct-volume-rendering-with-y-buckets-and-x-bucket.md)
This method extends Y-Bucket Parallelization by introducing "x-buckets" and "x-actives" lists to maintain front-to-back visibility order within a scanline. It is chosen when rendering irregular and multiple grids in software to maximize coherence and avoid ray-casting intersecting cells. Unlike tile-based parallelization methods that break scanlines and lose coherence, this method parallelizes on a scanline basis to limit duplication.

## Operating characteristics
- **Time Complexity:** The second pass work is proportional to the number of scanlines, not the number of polygons [S1]. The third parallelizable component involves the bulk of the computation, processing each scanline and managing linked lists of active polygons [S1].
- **Memory Complexity:** Requires storage for y-bucket counts, the partitioned output array, and x-bucket linked lists [S1].

## Background
The method was introduced in the 1996 paper "Hierarchical and parallelizable direct volume rendering for irregular and multiple grids" [S1].

## Sources
[S1] Hierarchical and parallelizable direct volume rendering for irregular and multiple grids, https://doi.org/10.1109/visual.1996.567606, fetched 2026-10-24
