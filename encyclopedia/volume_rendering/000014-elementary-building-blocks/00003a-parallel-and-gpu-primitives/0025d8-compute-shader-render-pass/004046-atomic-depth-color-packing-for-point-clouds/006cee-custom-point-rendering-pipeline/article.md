# Custom Point Rendering Pipeline
Also called: Software Rasterization of 2 Billion Points

## Overview
A rendering pipeline that generates Level-of-Detail (LOD) point clouds via compute shaders, renders them to an attribute buffer using atomic operations, and copies the result to the framebuffer [S1, unofficial]. It solves the problem of rendering massive point clouds by amortizing LOD generation over multiple frames and using batch-based frustum culling [S1, unofficial]. It uses 32-bit atomic operations to avoid the requirement for Shader Model 6.6 and the DXC compiler [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of `PointCloudBatch` structures defining spatial bounds and offsets; structured buffers for point positions (split into low, medium, and high parts for LOD) and colors; the view-projection matrix [S1, unofficial].
*   **Output:** A framebuffer containing the final rendered point cloud image [S1, unofficial].

**Data Structures:**
The input point cloud is organized into batches [S1, unofficial]. The layout is defined as [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct PointCloudBatch {
    float3 Min;   // World-space minimum corner of the batch bounding box
    uint Offset;  // Index offset into the position/color buffers
    float3 Max;   // World-space maximum corner of the batch bounding box
    uint Count;   // Number of points in this batch
};
```
The attribute buffer used for rendering stores per-pixel attributes [S1, unofficial]. The layout is defined as [S1, unofficial]:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct PointCloudPixelAttributes {
    uint colorCount; // Number of points contributing to this pixel
    uint3 color;     // Accumulated color
    uint depth;      // Closest depth value (unsigned integer)
    uint3 pad;       // Padding to align the struct
};
```

**Steps:**
1.  **LOD Generation (Compute Shader):**
    1.  Execute a compute shader where each thread evaluates a batch of points [S1, unofficial].
    2.  Test the batch's bounding box (`Min`, `Max`) against the view frustum [S1, unofficial].
    3.  If the batch is invisible, exit the thread early [S1, unofficial].
    4.  For visible batches, iterate over the points [S1, unofficial].
    5.  Evaluate the CLOD (Continuous Level of Detail) visibility for each point [S1, unofficial].
    6.  If a point passes the CLOD check, project its position into world-space and copy it to the LOD point cloud buffer [S1, unofficial].
    7.  **Amortization:** Set an upper bound on the number of points evaluated per frame [S1, unofficial]. Track the last evaluated point index and resume in the next frame [S1, unofficial].
    8.  **Double-Buffering:** Double-buffer the LOD point cloud buffers [S1, unofficial]. Present the completed buffer while evaluating the other [S1, unofficial]. Swap buffers once all points are evaluated to hide partial culling results [S1, unofficial].
2.  **Attribute Buffer Initialization:**
    1.  Clear the `PointCloudPixelAttributes` buffer to zero to prevent corruption from previous frames [S1, unofficial].
3.  **Depth Pass:**
    1.  Project points from the LOD buffer into clip-space using the view-projection matrix [S1, unofficial].
    2.  Convert the depth value to an unsigned integer via a bit-cast equivalent (e.g., HLSL `asuint`) to preserve ordering for atomic comparison [S1, unofficial].
    3.  Perform atomic operations to store the closest depth and accumulate color in the attribute buffer [S1, unofficial].
    4.  Use 32-bit `uint` atomics for depth and color components separately because 64-bit atomics require Shader Model 6.6 and DXC, which may not be available [S1, unofficial].
4.  **Framebuffer Copy:**
    1.  Copy the contents of the attribute buffer to the final framebuffer [S1, unofficial].

**Formulas:**
*   Clip-space projection: $P_{clip} = M_{vp} \times P_{world}$, where $M_{vp}$ is the view-projection matrix and the model matrix is identity because the LOD cloud is stored in world-space [S1, unofficial].
*   Depth conversion: $D_{uint} = \text{asuint}(P_{clip}.z)$, leveraging binary floating-point ordering to guarantee that smaller depth values map to smaller unsigned integers [S1, unofficial].

**Parameters:**
*   Maximum batch size: 10,240 points [S1, unofficial].

**Pitfalls:**
*   **Atomic Precision:** Using 32-bit atomics instead of 64-bit atomics limits the precision of depth and color packing, potentially leaving performance improvements on the table if hardware supports SM 6.6 [S1, unofficial].
*   **Synchronization:** In variants using early depth tests, reading the current framebuffer value is not synchronized with other threads [S2]. This is safe because depth values only decrease, but may lead to superfluous atomic calls [S2].

## Subtopics

### Early Depth Test
An optimization that avoids expensive atomicMin calls by checking if the current point's depth is smaller than the value currently in the framebuffer before performing the atomic operation [S2]. It differs from standard atomic-only approaches by exploiting L1 cache availability to skip redundant writes [S2]. Choose it when the scene has high overdraw and atomic contention is a bottleneck [S2].
*   **Definition:** Read the current value from the framebuffer storage buffer, compare the current point's depth with the old point's depth, and only perform `atomicMin` if the current point is closer [S2].
*   **Pseudocode:**
    ```python
    # framebuffer: storage buffer of packed depth/color values
    # pixelID: integer index of the target pixel in the framebuffer
    # point: packed value containing depth and color for the current point
    # atomic_min(addr, val): standard GPU atomic operation that atomically updates *addr to min(*addr, val)
    old_point = framebuffer[pixelID]
    if point < old_point:
        atomic_min(framebuffer[pixelID], point)
    ```
*   **Pitfall:** The read of the current depth value is not synchronized [S2]. This does not affect correctness because the real depth buffer value can only become smaller [S2]. In the worst case, superfluous `atomicMin` calls are invoked [S2].

### Full Warp-Wide Deduplication
A method using GLSL extensions to fully deduplicate pixel updates within a subgroup, ensuring only one atomicMin per accessed pixel per subgroup [S2]. It differs from per-thread atomic approaches by reducing framebuffer writes to a single operation per subgroup per pixel [S2]. Choose it when subgroup-level primitives are available and write coalescing is critical [S2].
*   **Definition:** Request a mask of all threads in the subgroup that intend to write to the same pixel ID, compute the minimum depth among threads sharing the same pixel ID using the partition mask, and perform atomicMin only if the current thread holds the point with the minimum depth [S2].
*   **Pseudocode:**
    ```python
    # pixelID: integer index of the target pixel in the framebuffer
    # depth: depth value of the current point
    # point: packed value containing depth and color for the current point
    # framebuffer: storage buffer of packed depth/color values
    # subgroup_partition_nv(id): returns a subgroup mask of threads with the same id
    # subgroup_partitioned_min_nv(val, mask): returns the minimum val among threads in mask
    # atomic_min(addr, val): standard GPU atomic operation that atomically updates *addr to min(*addr, val)
    sg_mask = subgroup_partition_nv(pixelID)
    min_depth = subgroup_partitioned_min_nv(depth, sg_mask)
    if depth == min_depth:
        atomic_min(framebuffer[pixelID], point)
    ```
*   **Pitfall:** Superfluous atomicMin calls may still occur if two or more points in a warp have the same pixel ID and the same depth value [S2]. Removing these duplicates offers no discernible benefit in practice [S2].

## Operating characteristics
*   **Time Complexity:** The LOD generation pass is amortized over multiple frames, with an upper bound on points evaluated per frame [S1, unofficial]. Batch-based frustum culling provides measurable improvement by allowing early exit for invisible batches [S1, unofficial].
*   **Memory Complexity:** Requires double-buffering for the LOD point cloud to hide partial culling results [S1, unofficial]. Requires an attribute buffer to store per-pixel depth and color attributes [S1, unofficial].
*   **Strengths:** Capable of rendering extremely large point clouds (billions of points) by organizing data into batches and amortizing computation [S1, unofficial].
*   **Limitations:** Relies on 32-bit atomics if 64-bit support is unavailable, potentially sacrificing precision or performance [S1, unofficial]. Requires careful management of LOD generation across frames to ensure visual consistency [S1, unofficial].

## Background
The method is described in a technical blog post by Magnopus detailing their approach to rendering extremely large point clouds in real-time [S1, unofficial]. It was published as a practical implementation guide for handling massive datasets using compute shaders and atomic operations [S1, unofficial].

## Sources
[S1] How we render extremely large point clouds — Magnopus, https://www.magnopus.com/blog/how-we-render-extremely-large-point-clouds, fetched 2026-10-26 (unofficial)
[S2] Rendering Point Clouds with Compute Shaders and Vertex Order Optimization, https://doi.org/10.1111/cgf.14345, fetched 2026-10-26
