# Dynamic GPU BVH & Two-Phase Culling

Also called: Dynamic GPU Bounding Volume Hierarchy (BVH) & Two-Phase Culling, GPU-Driven Culling, HZB Occlusion Culling

## Overview
This method eliminates the rendering overhead of non-visible or heavily occluded 3D Gaussian splats by executing a two-phase culling architecture entirely on the GPU prior to submission [S1, unofficial]. It differs from standard frustum culling by adding a Hierarchical Z-Buffer (HZB) occlusion test and from static BVH approaches by using a dynamic, GPU-driven indirect draw buffer that consumes zero CPU bandwidth [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of Gaussian primitives clustered into Axis-Aligned Bounding Boxes (AABBs); the current view frustum planes in world space; the previous frame's depth buffer [S1, unofficial].
*   **Outputs:** An indirect draw argument buffer containing only visible cluster IDs, consumed by `Graphics.DrawMeshInstancedIndirect()` [S1, unofficial].

**Data Structures:**
1.  **Cluster Bounds:** An array of AABBs, where each cluster $k$ is defined by $B_k = [b_{min, k}, b_{max, k}]$ [S1, unofficial]. Clusters are formed off-line using Mortality-order space-filling curves (Z-order curve sorting) [S1, unofficial].
2.  **BVH Tree:** A binary Bounding Volume Hierarchy where each node encapsulates a spatial cluster of $M = 256$ to $1024$ Gaussians [S1, unofficial].
3.  **HZB Pyramid:** A max-depth pyramid map $H$ downsampled from the previous frame's depth buffer, where mip level $\ell$ represents a $2^\ell \times 2^\ell$ texel reduction [S1, unofficial].
4.  **Indirect Draw Buffer:** A buffer storing draw arguments, specifically an instance count at index 1 and a list of visible cluster indices [S1, unofficial].

**Algorithm Steps:**

1.  **Frustum Culling (Phase 1):**
    For each cluster $B_k$, evaluate the 6 frustum planes $\Pi_m = (n_m^T, d_m)^T$ in $\mathbb{R}^4$ (for $m \in \{1, ..., 6\}$) defined in world space [S1, unofficial].
    *   Calculate the positive vertex $v_{p, m}$ for plane $m$, which is the vertex of the AABB most aligned with the plane normal $n_m$:
        $$
        v_{p, m, j} = \begin{cases} 
        b_{max, k, j} & \text{if } n_{m, j} \ge 0 \\
        b_{min, k, j} & \text{if } n_{m, j} < 0 
        \end{cases}
        $$
        for $j \in \{x, y, z\}$ [S1, unofficial].
    *   The cluster is outside the frustum (disproved) if:
        $$
        \exists m \in \{1, ..., 6\} : n_m \cdot v_{p, m} + d_m < 0
        $$
        [S1, unofficial].

2.  **HZB Occlusion Culling (Phase 2):**
    For clusters passing Phase 1:
    *   Project the AABB vertices of $B_k$ to screen space to obtain the bounding rectangle $[u_{min}, v_{min}, u_{max}, v_{max}]$ and the minimum bounding depth $z_{min, k}$ [S1, unofficial].
    *   Compute the optimal HZB mip level $\ell_{opt}$:
        $$
        \ell_{opt} = \log_2 \left( \max \left( \frac{u_{max} - u_{min}}{W_{screen}}, \frac{v_{max} - v_{min}}{H_{screen}} \right) \right)
        $$
        where $W_{screen}$ and $H_{screen}$ are the screen width and height [S1, unofficial].
    *   Sample the 4 depth texels at mip level $\ell_{opt}$ covering the cluster's bounding box to retrieve the maximum occluder depth $z_{HZB, max}$:
        $$
        z_{HZB, max} = \max_{i, j \in \{0, 1\}} H(\text{texel}_{i,j}, \ell_{opt})
        $$
        [S1, unofficial].
    *   The cluster is occluded (disproved) if:
        $$
        z_{min, k} > z_{HZB, max}
        $$
        [S1, unofficial].

3.  **Indirect Buffer Generation:**
    Clusters surviving both phases append their instance IDs to a global visible index buffer using an atomic counter (`InterlockedAdd`) [S1, unofficial]. The compute shader writes directly to the IndirectDrawArgs buffer, incrementing the instance count at index 1 [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Global state
TotalClusters: int
ClusterBounds: list[AABB]
FrustumPlanes: list[Plane]  # 6 planes, each (normal: vec3, dist: float)
HZBMap: Texture2D           # Max-depth pyramid from previous frame
ScreenWidth: int
ScreenHeight: int
IndirectArgsBuffer: list[int]  # Index 1 stores instance count
VisibleClusterIndices: list[int]

def atomic_add(array: list[int], index: int, value: int) -> int:
    """Simulates GPU InterlockedAdd: returns old value, then adds value."""
    old_val = array[index]
    array[index] += value
    return old_val

def project_aabb_to_screen(bounds: AABB) -> tuple[float, float, float, float, float]:
    """Projects AABB vertices to screen space. Returns (u_min, v_min, u_max, v_max, z_min)."""
    # Standard perspective projection logic [G]
    # Implementation details omitted for brevity; assumes valid screen-space bounds
    return 0.0, 0.0, 0.0, 0.0, 0.0

def CS_CullGaussians(thread_id: int) -> None:
    if thread_id >= TotalClusters:
        return

    bounds = ClusterBounds[thread_id]
    b_min = bounds.b_min
    b_max = bounds.b_max

    # Phase 1: Frustum Culling
    frustum_culled = False
    for m in range(6):
        n = FrustumPlanes[m].normal
        d = FrustumPlanes[m].dist
        # Calculate positive vertex v_p for plane m
        v_p = vec3(
            b_max.x if n.x >= 0 else b_min.x,
            b_max.y if n.y >= 0 else b_min.y,
            b_max.z if n.z >= 0 else b_min.z
        )
        # Test if outside frustum
        if dot(n, v_p) + d < 0:
            frustum_culled = True
            break
    if frustum_culled:
        return

    # Phase 2: HZB Occlusion Culling
    u_min, v_min, u_max, v_max, z_min_k = project_aabb_to_screen(bounds)
    # Compute optimal mip level
    width_ratio = (u_max - u_min) / ScreenWidth
    height_ratio = (v_max - v_min) / ScreenHeight
    l_opt = int(log2(max(width_ratio, height_ratio)))

    # Sample 4 texels at l_opt covering the bounding box
    z_hzb_max = max(
        HZBMap.sample(u_min, v_min, l_opt),
        HZBMap.sample(u_min + 1, v_min, l_opt),
        HZBMap.sample(u_min, v_min + 1, l_opt),
        HZBMap.sample(u_min + 1, v_min + 1, l_opt)
    )

    if z_min_k > z_hzb_max:
        return

    # Append to Draw Buffer
    append_index = atomic_add(IndirectArgsBuffer, 1, 1)
    VisibleClusterIndices[append_index] = thread_id
```

**Parameters:**
*   $M$ (cluster size): 256 to 1024 Gaussians [S1, unofficial].
*   Frustum planes: 6 planes in world space [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** Screen space projection and depth comparisons require careful handling of floating-point precision to avoid false positives/negatives in occlusion testing [G].
*   **HZB Staleness:** HZB relies on the previous frame's depth buffer [S1, unofficial]. In high-motion scenarios, occlusion culling may be less accurate or cause popping if the depth buffer is not updated correctly between frames [G].
*   **Boundary Conditions:** If a cluster's screen-space bounding box is smaller than a single texel at $\ell_{opt}$, sampling logic must ensure valid texel coordinates are used [G].

## Operating characteristics
*   **Performance:** On Meta Quest 3 (Snapdragon XR2 Gen 2), this method reduced frame time from 9.2 ms to 5.06 ms per frame at a target of 90 FPS [S1, unofficial].
*   **Draw Calls:** Reduced from 2,450 (Baseline 3DGS) to 142 when combined with SRP Instancing Buffer [S1, unofficial].
*   **CPU Bandwidth:** Zero CPU bandwidth is consumed for submission due to indirect draw execution [S1, unofficial].
*   **Strengths:** Significant reduction in fragment workload and draw call overhead; efficient for mobile GPUs where bandwidth is limited [S1, unofficial].
*   **Limitations:** Requires a previous frame's depth buffer for HZB; adds compute shader overhead for culling [S1, unofficial].

## Background
This method is part of the Fast-Splat-Mobile pipeline, designed for real-time 3D Gaussian Splatting on mobile SoCs via hardware-aware render pipelines [S1, unofficial]. It addresses the severe degradation in bandwidth efficiency caused by rasterizing non-visible or heavily occluded Gaussian splats on mobile GPUs [S1, unofficial].

## Sources
[S1] Fast-Splat-Mobile: Real-Time 3D Gaussian Splatting on Mobile SoCs via Hardware-Aware Render Pipelines, https://doi.org/10.5281/zenodo.21600860, fetched 2026-11-04 (unofficial)
