# Ray Occlusion Test

Also called: Embree Batch Raycasting (8 rays), hitSomething, hitSomething8, intersect8, rtcOccluded1, rtcOccluded8

## Overview
The Ray Occlusion Test determines whether rays intersect any geometry in a scene without retrieving detailed hit information, serving as a fast binary check for visibility or occlusion [S2, unofficial]. It builds on [Ray-primitive intersection](769-ray-primitive-intersection.md) by casting 8 rays simultaneously against a scene to maximize performance [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs**: Ray origins $\mathbf{o}$ and directions $\mathbf{d}$ for 8 rays [S1, unofficial]. `valid8` mask (std::vector<int>, default -1) indicating which rays are active [S1, unofficial]. `minDist` (float) for the `tnear` threshold [S1, unofficial]. Scene data structure managed by the intersection accelerator [S1, unofficial].
*   **Outputs**: Boolean hit flags for each ray [S2, unofficial]. (Optional) `tfar` of the closest hit for valid rays [S1, unofficial].

**Data Structures**
*   **RTCRay/RTCRay8**: Contains fields for origin $(x, y, z)$, direction $(x, y, z)$, `tnear` (minDist), and `tfar` (InfinityDist) [S2, unofficial].
*   **RTCIntersectContext**: Internal state structure initialized by the API to manage traversal state [S1, unofficial].
*   **RayHit** struct: Contains `Ray origin`, `float tfar`, `BCCoord {u, v}`, `Vector3f Ng`, and `Primitive {primID, geomID, instID}` [S1, unofficial].
*   **valid8**: A vector or array of integers (often -1 for valid, 0 for invalid) determining which rays in the batch participate in the test [S1, unofficial].

**Numbered Steps**
1.  Initialize ray origins, directions, `tnear`, and `tfar` for 8 rays [S1, unofficial].
2.  Set `geomID` to `RTC_INVALID_GEOMETRY_ID` [S1, unofficial].
3.  Call `init()` to ensure the accelerator is ready [S1, unofficial].
4.  Initialize `RTCIntersectContext` with `rtcInitIntersectContext` [S1, unofficial].
5.  Call `rtcIntersect8` or `rtcOccluded8` with the valid mask, scene, context, and ray data [S1, unofficial][S2, unofficial].
6.  Iterate $r$ from 0 to 7: if `valid8[r]` is true, construct the result struct with origin, `tfar`, barycentric coordinates $(u, v)$, geometric normal $(N_g)$, and primitive ID [S1, unofficial].

**Formulas**
*   Ray segment: $\mathbf{r}(t) = \mathbf{o} + t\mathbf{d}$ for $t \in [\text{minDist}, \text{tfar}]$ [G].
*   Hit condition: $\exists t \in [\text{minDist}, \text{tfar}]$ such that $\mathbf{r}(t)$ intersects geometry [G].

**Parameters**
*   `minDist`: Float. Minimum ray distance for intersection [S2, unofficial].
*   `tfar`: Float. Maximum distance, typically initialized to infinity or scene bounds [S2, unofficial].
*   `valid8`: Integer array. Bitmask indicating which of the 8 rays are valid to cast; default is `std::vector<int>(8, -1)` [S1, unofficial].

**Pitfalls**
*   **Instance ID Access**: Windows vs non-Windows Embree API differences require conditional compilation (e.g., `#ifdef SIBR_OS_WINDOWS`) to correctly access `instID[r]` vs `instID[0][r]` [S1, unofficial].
*   **Precision & Initialization**: `tfar` must be initialized to a value larger than any possible hit distance; using `tfar < 0.0f` or `tfar < initial_tfar` as a hit indicator requires careful initialization [S2, unofficial].
*   **Invalid Rays**: Failing to check the `valid8` mask can lead to reading uninitialized memory or incorrect hit flags for inactive rays [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_occlusion_test_batch(origins, directions, valid8, min_dist, scene):
    """
    Tests 8 rays for occlusion using a batched accelerator API.
    Returns boolean hit flags and tfar values for valid rays.
    """
    num_rays = 8
    hits = [False] * num_rays
    tfar_results = [float('inf')] * num_rays
    
    # 1. Initialize ray data: set origin, direction, tnear=min_dist, tfar=inf
    rays = [{'origin': origins[r], 'direction': directions[r], 
             'tnear': min_dist, 'tfar': float('inf'), 'geomID': -1} for r in range(num_rays)]
    
    # 2. Initialize context: reset traversal state
    context = {'state': 'initialized'}  # Represents rtcInitIntersectContext
    
    # 3. Execute batch test: call the accelerator's batch intersection function
    # This performs parallel BVH traversal for all 8 rays, updating tfar on hit
    # Standard operation: batch_intersect(rays, valid8, scene, context)
    
    # 4. Iterate and construct results
    for r in range(num_rays):
        if valid8[r] == -1:  # Check validity mask
            if rays[r]['tfar'] < float('inf'):
                hits[r] = True
                tfar_results[r] = rays[r]['tfar']
            else:
                hits[r] = False
                tfar_results[r] = float('inf')
                
    return hits, tfar_results
```

## Subtopics

### [Ray-cast Occlusion with Sampling Masks](11726-ray-cast-occlusion-with-sampling-masks.md)
An optimized variant that uses pre-generated sampling masks to update occlusion values along a ray, accelerating local density average computation in 3D volumes. Choose this when computing volume occlusion intensity rather than simple binary visibility.

## Operating characteristics
*   **Time Complexity**: $O(N \cdot \log M)$ where $N$ is the number of rays and $M$ is the number of primitives, dominated by the BVH traversal [G]. Batched execution reduces per-ray overhead [S1, unofficial].
*   **Memory Complexity**: $O(M)$ for the scene acceleration structure. The method itself uses $O(N)$ for ray state [G].
*   **Performance**: Significantly faster than full intersection queries when only hit/miss status is needed, due to early termination and reduced data movement [S2, unofficial].
*   **Strengths**: High throughput for binary visibility checks; minimal memory footprint for hit data [G].
*   **Limitations**: Cannot retrieve surface properties (normals, UVs, material IDs) [G].
*   **When to use**: Shadow ray casting, visibility culling, simple occlusion queries [G].
*   **When not to use**: When surface interaction details are required [G].

## Background
The method is primarily associated with the Embree ray tracing kernel, which provides optimized primitives for batched ray intersection [S1, unofficial]. The "8 rays" batching strategy leverages SIMD instructions (SSE/AVX) to process multiple rays in parallel, a common optimization in modern CPU-based ray tracers [G]. It is widely used in real-time rendering and offline rendering pipelines for efficient visibility testing [G].

## Sources
[S1] whoiszzj/FDS-GS, https://github.com/whoiszzj/FDS-GS, fetched 2026-10-27 (unofficial)
[S2] whu-lyh/flod, https://github.com/whu-lyh/flod, fetched 2026-10-27 (unofficial)
