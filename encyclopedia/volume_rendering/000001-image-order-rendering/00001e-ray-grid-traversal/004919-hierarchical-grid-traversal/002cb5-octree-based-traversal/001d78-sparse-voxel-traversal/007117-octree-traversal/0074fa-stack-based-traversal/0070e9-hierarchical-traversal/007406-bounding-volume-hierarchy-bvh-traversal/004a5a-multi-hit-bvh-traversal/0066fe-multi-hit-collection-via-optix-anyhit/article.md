# Multi-hit Collection via OptiX anyhit

Also called: Collecting all intersections using anyhit in OptiX, Multiple-hit collection via anyhit, Tetrahedral volume rendering intersection collection

## Overview
A technique to process all intersections along a ray for volume rendering on a tetrahedral mesh by modifying a payload in the anyhit shader and collecting results in the raygen program, avoiding the overhead of multiple `optixTrace` calls [S1, unofficial]. It sets itself apart from multiple closehit calls by shaving off per-ray-cast overhead at the cost of memory bandwidth for storing hits and explicit sorting [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A ray defined by origin, direction, `tmin`, `tmax`, and a traversable acceleration structure [G].
*   **Output:** A sorted list of intersection payloads (e.g., tetrahedron ID, barycentric coordinates, depth) in the raygen program [S1, unofficial].

**Data Structures:**
The payload structure is passed via `optixSetPayload` and retrieved via `optixGetPayload` [G]. A typical structure for tetrahedral volume rendering includes:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```cpp
struct Payload {
    float4 barycentric; // Barycentric coordinate of the intersection
    int tetID;          // ID of the belonging tetrahedron (-1 if boundary/missing side)
    float depth;        // Ray depth (t-value) of the intersection
};
```
The payload is stored in registers during traversal [G]. In the raygen program, a static array or dynamic buffer is used to collect these payloads [G]. Since the number of intersections varies per ray, the raygen program must track the count of collected hits [G].

**Numbered Steps:**
1.  **Ray Generation:** Initialize the payload array in the raygen program [G]. Set `tmin` to a small epsilon (scene-size dependent) and `tmax` to a large value (e.g., $10^{20}$) to trace through the entire volume [S1, unofficial].
2.  **Trace:** Call `optixTrace` once with `OPTIX_RAY_FLAG_NONE` (enabling anyhit processing) [S1, unofficial].
3.  **Anyhit Shader:** For every intersection:
    *   Compute the intersection attributes (barycentrics, tetID) [G].
    *   Update the payload in registers using `optixSetPayload` [G].
    *   Continue traversal (do not abort) to find subsequent intersections [S1, unofficial].
4.  **Miss Shader:** If no hit is found, set the payload to a sentinel value (e.g., `depth = 10^{20}`) to signal termination in raygen [S1, unofficial].
5.  **Ray Generation (Collection):** After `optixTrace` returns, iterate through the collected payloads [S1, unofficial].
6.  **Sorting:** Sort the collected payloads in increasing order of `t` (depth). This is required because anyhit programs are not guaranteed to be called in t-order [S1, unofficial].
7.  **Processing:** Use the sorted intervals for volume rendering (e.g., integration) [G].

**Formulas:**
*   **Ray Origin Update (for closehit alternative):** $O_{new} = O_{old} + D \cdot (t_{hit} + \epsilon)$ [S1, unofficial].
*   **Termination Condition:** If `payload.depth > Threshold` (e.g., $10^{15}$), stop processing [S1, unofficial].

**Parameters:**
*   `tmin`: Small epsilon (e.g., $10^{-6}$). Must be scene-size dependent [S1, unofficial].
*   `tmax`: Large value (e.g., $10^{20}$) [S1, unofficial].
*   `epsilon`: Offset added to hit position to avoid self-intersection [S1, unofficial].

**Pitfalls:**
*   **Ordering:** Anyhit calls are not ordered by t. Explicit sorting in raygen is mandatory [S1, unofficial].
*   **Performance:** Storing hits and sorting them consumes significant memory bandwidth [S1, unofficial].
*   **Epsilon Sensitivity:** If `tmin` epsilon is too small, self-intersections occur. If too large, adjacent tetrahedra at thin corners may be missed [S1, unofficial].
*   **Boundary Handling:** For boundary faces linking to only one tetrahedron, `tetID` may be -1, requiring special handling for barycentric coordinates [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Raygen Program
def raygen(origin, ray_dir, traversable, tmin, tmax):
    hits = []
    payload = [0.0, 0, (0.0, 0.0, 0.0, 0.0)]  # [depth, tetID, barycentric]

    # Call trace with anyhit enabled (OPTIX_RAY_FLAG_NONE)
    # [G] Standard graphics API call; traversal invokes anyhit/miss shaders.
    optixTrace(traversable, origin, ray_dir, tmin, tmax, 0.0, 255, 0, 0, 0, payload)

    # [G] OptiX passes payload by reference; the anyhit shader appends to a shared array or uses atomics.
    # The raygen program collects the accumulated hits after optixTrace returns.

    # Sort hits by depth (t-value)
    hits.sort(key=lambda h: h[0])

    # Process sorted hits for volume rendering
    for hit in hits:
        if hit[0] > 1e15:
            break
        # Render interval between hit and next hit
        pass

# Anyhit Program
def anyhit(intersection_t, tet_id, barycentrics):
    # Compute intersection details
    depth = intersection_t
    tetID = tet_id
    barycentric = barycentrics

    # Update payload
    # In OptiX, this modifies the payload passed to the ray
    payload[0] = depth
    payload[1] = tetID
    payload[2] = barycentric

    # Continue traversal to find more hits

# Miss Program
def miss():
    # Signal no hit with a large depth value
    payload[0] = 1e20
```

## Subtopics

### Multi-Hit BVH Traversal
The parent technique of collecting N closest intersections. Multi-hit collection via anyhit is a specific implementation using OptiX's anyhit shader for tetrahedral meshes. [Multi-Hit BVH Traversal](12728-multi-hit-bvh-traversal.md)

### Closehit Iteration
An alternative approach calling `optixTrace` multiple times, advancing the ray origin after each hit. It avoids sorting but incurs per-ray-cast overhead [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by the sorting step in raygen, $O(K \log K)$ where $K$ is the number of intersections per ray [G]. Traversal is $O(\log N)$ for BVH [G].
*   **Memory Complexity:** $O(K)$ to store hit payloads [G].
*   **Performance:** Avoids per-ray-cast overhead of multiple closehit calls but adds memory bandwidth costs for storing and sorting hits [S1, unofficial]. Performance depends on scene complexity and intersection count [S1, unofficial].
*   **Strengths:** Single ray cast, reduced API overhead [G].
*   **Limitations:** Memory bandwidth bottleneck, sorting overhead, sensitivity to epsilon values [S1, unofficial].
*   **When to Use:** When the number of intersections is moderate and the overhead of multiple ray casts is prohibitive [G].
*   **When Not to Use:** When memory bandwidth is a bottleneck or when hits can be processed out-of-order [G].

## Background
Originating from NVIDIA OptiX forums discussions on tetrahedral volume rendering, this technique was demonstrated in the OptiX 6 sample `optixParticleVolumes` and later in OptiX 7 samples `optixCutouts` and `optixWhitted` [S1, unofficial]. It addresses the limitation of closehit-only approaches in handling complex volumetric meshes with many intersections [S1, unofficial].

## Sources
[S1] How to collect all intersections using anyhit？ - OptiX - NVIDIA Developer Forums, https://forums.developer.nvidia.com/t/how-to-collect-all-intersections-using-anyhit/230282, fetched 2026-10-29 (unofficial)
