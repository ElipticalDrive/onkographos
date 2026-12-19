# Shuffled Morton Order

Also called: Morton Ordering and Block Shuffling, Morton-shuffled vertex order, Optimized vertex order, Shuffled Morton, Shuffled Morton Order Vertex Reordering, Z-ordering

## Overview
Shuffled Morton Order is a vertex reordering policy for point clouds that combines Morton code sorting with block shuffling to improve GPU cache coherency and reduce atomic contention during rendering [S1][S2, unofficial]. It addresses the trade-off between spatial locality and workload balance: pure Morton sorting provides excellent cache locality but can cause excessive atomic contention when multiple GPU waves map to the same screen pixel, while pure shuffling causes cache thrashing [S1]. By sorting points by Morton code and then shuffling contiguous batches, it achieves high rendering performance with low sensitivity to viewpoint changes [S1].

## How it works
**Inputs:** An unsorted array of $N$ points, where each point $P_i$ has 3D coordinates $(x_i, y_i, z_i)$ [S1][S2, unofficial].
**Outputs:** A reordered array of points $P'_0, \dots, P'_{N-1}$ [S1][S2, unofficial].

**Data Structures:**
1. **Point Array:** An array of structures containing the point data [S1].
2. **Morton Code Array:** An array of integers storing the Morton code for each point [S1].
3. **Index Array:** An array of indices $0 \dots N-1$ used to track positions during sorting [S1].

**Parameters:**
* **Batch Size ($B$):** The size of contiguous blocks to shuffle [S1]. The recommended value is 128 points [S1]. This size must be at least the GPU wave execution size (wavefront/warp size) to ensure that threads within a wave process points that are spatially close but distributed across different memory locations [S2, unofficial].

**Steps:**
1. **Compute Morton Codes:** For each point $P_i$, compute its Morton code $M_i$. This maps the 3D coordinates to a 1D value such that spatially close points have similar codes [S2, unofficial].
2. **Sort by Morton Code:** Sort the points based on their Morton codes $M_i$. This creates a sequence where points are grouped by spatial locality [S1][S2, unofficial].
3. **Divide into Batches:** Divide the sorted sequence into contiguous batches of size $B$. Let the batches be $Batch_0, Batch_1, \dots, Batch_k$, where $k = \lfloor N/B \rfloor - 1$ [S1].
4. **Shuffle Batches:** Shuffle the order of the batches. This can be done by generating a random permutation of the batch indices and reordering the batches accordingly [S1]. The internal order of points within each batch is preserved [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def shuffled_morton_order(points, batch_size=128):
    n = len(points)
    if n == 0:
        return []

    # Step 1: Compute Morton codes
    morton_codes = []
    for p in points:
        code = interleave_3d_morton(p.x, p.y, p.z)
        morton_codes.append(code)

    # Step 2: Sort points by Morton code
    indices = list(range(n))
    indices.sort(key=lambda i: morton_codes[i])
    sorted_points = [points[i] for i in indices]

    # Step 3: Divide into batches
    batches = []
    for i in range(0, n, batch_size):
        batches.append(sorted_points[i:i + batch_size])

    # Step 4: Shuffle batches
    random.shuffle(batches)

    # Flatten the shuffled batches
    shuffled_points = []
    for batch in batches:
        shuffled_points.extend(batch)

    return shuffled_points

def interleave_3d_morton(x, y, z):
    # Interleaves bits of three 21-bit coordinates into a 63-bit Morton code [G].
    x = (x | (x << 16)) & 0x00030000FF
    x = (x | (x << 8))  & 0x0300F00FF
    x = (x | (x << 4))  & 0x030C30C3
    x = (x | (x << 2))  & 0x09249249
    y = (y | (y << 16)) & 0x00030000FF
    y = (y | (y << 8))  & 0x0300F00FF
    y = (y | (y << 4))  & 0x030C30C3
    y = (y | (y << 2))  & 0x09249249
    z = (z | (z << 16)) & 0x00030000FF
    z = (z | (z << 8))  & 0x0300F00FF
    z = (z | (z << 4))  & 0x030C30C3
    z = (z | (z << 2))  & 0x09249249
    return (x | (y << 1) | (z << 2))
```

**Edge Cases and Pitfalls:**
* **Atomic Contention:** If data is sorted perfectly without shuffling, multiple GPU waves may map points to the same screen pixel simultaneously, causing threads to stall while waiting for atomic write access [S2, unofficial].
* **Cache Thrashing:** Pure shuffling causes cache thrashing because spatial locality is lost [S1].
* **Batch Size:** The batch size must be at least the GPU wave execution size to be effective [S2, unofficial].
* **Coordinate Range:** Morton code computation requires coordinates to be mapped to a fixed integer range. The number of bits used for interleaving must be sufficient to distinguish all points in the scene [G].

## Operating characteristics
**Performance:** On an NVIDIA RTX 3090, this optimized vertex order boosts the efficiency of `GL_POINTS` by a factor of 5x compared to other orderings in cases where hardware rendering is compulsory [S1]. It allows rendering 796 million points (12.7GB) at rates of 62 to 64 frames per second (50 billion points per second, 802GB/s) without level-of-detail structures [S1].
**Strengths:**
* High rendering performance [S1].
* Low sensitivity to viewpoint changes [S1].
* Reduces atomic contention [S2, unofficial].
* Improves GPU cache coherency [S2, unofficial].
**Limitations:**
* Requires preprocessing step to reorder points [S1].
* Effectiveness depends on matching the batch size to the GPU wave execution size [S2, unofficial].

## Background
Shuffled Morton Order was introduced in the paper "Rendering Point Clouds with Compute Shaders and Vertex Order Optimization" [S1]. It was developed to address the limitations of existing vertex ordering techniques for point cloud rendering on GPUs [S1]. The method builds on the concept of Morton code sorting, which is also known as Z-ordering [S2, unofficial]. The technique was evaluated on NVIDIA RTX 3090, NVIDIA RTX 2070 Super, and AMD Ryzen 7 2700X systems [S1]. It is particularly useful for rendering large point clouds obtained from laser scanners or photogrammetry [S1].

## Sources
[S1] Rendering Point Clouds with Compute Shaders and Vertex Order Optimization, https://doi.org/10.1111/cgf.14345, fetched 2026-10-26
[S2] How we render extremely large point clouds — Magnopus, https://www.magnopus.com/blog/how-we-render-extremely-large-point-clouds, fetched 2026-10-26 (unofficial)
