# Gradient Computation with Caching and Bit Vectors
Also called: Cache-based Gradient, Optimized Gradient Computation

## Overview
This method optimizes the computation of intensity gradients for volume rendering by using view-dependent bit vectors and a spatial cache to avoid expensive distance comparisons for data points that cannot affect the current screen pixel [S1]. It sets itself apart from sibling methods by explicitly managing screen-space locality via bitmasks and cache lists, reducing the search cost from a full $O(n)$ scan to a filtered subset, achieving speedups of more than an order of magnitude in tested scenarios [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A screen point $q$ (pixel coordinate), a global list of data points, and a precomputed cache structure [S1].
*   **Output:** The intensity gradient vector $\mathbf{g}$ at screen point $q$ [S1].

**Data Structures**
1.  **Cache List:** A list of pointers to data points $p$ that affect a $3 \times 3$ block of screen cells centered on a given ray [S1].
2.  **Cache Mask:** A bit vector indicating which cells within the $3 \times 3$ block are currently covered by the cache [S1].
3.  **Point Mask ($p.\text{Mask}$):** A precomputed bit vector associated with each data sample $p$, indicating which screen-space cells are affected by that specific sample [S1].
4.  **Screen Division:** The screen is divided into $16 \times 16$ rectangular regions to manage cache updates [S1].

**Parameters**
*   **Filter Radius:** The radius of the reconstruction filter centered on data point $p$. Distance comparisons are only performed if the distance $s$ is less than this radius [S1].
*   **Screen Region Size:** $16 \times 16$ cells [S1].

**Algorithm Steps**
1.  **Initialize:** Set the gradient $\mathbf{g} = (0, 0, 0)$ [S1].
2.  **Determine Mask:** Compute $m$, the bit mask encoding the screen position of the query point $q$ [S1].
3.  **Cache Check:** If $m$ is not present in `Cache.Mask` (i.e., the current ray has left the $3 \times 3$ block covered by the current cache), update the cache by re-centering it on the current ray and resetting the cache mask to indicate the newly covered cells [S1].
4.  **Iterate Cache:** For each data point $p$ in `Cache.List`:
    a.  **Mask Check:** If $m$ is in $p.\text{Mask}$ (the point potentially affects the current pixel):
        i.  Compute $s$, the distance from $p$ to the ray passing through $q$ [S1].
        ii. If $s$ is less than the radius of the filter about $p$:
            1.  Compute the filter value $P(s)$ [S1].
            2.  Compute the gradient contribution $\mathbf{V}_s$ [S1].
            3.  Update the gradient: $\mathbf{g} \leftarrow \mathbf{g} + p.\text{Weight} \cdot P(s) \cdot \mathbf{V}_s$ [S1].
5.  **Return:** Return $\mathbf{g}$ [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ComputeObjectSpaceGradient(q):
    # m is the bit mask encoding the screen position of q
    m = get_screen_bit_mask(q)  # [G] Computes screen bit mask for point q
    
    # If the current screen mask is not in the cache mask, update the cache
    if m not in cache_mask:
        cache_update(m)  # [G] Re-centers cache on current ray and resets cache mask
        
    g = (0.0, 0.0, 0.0)
    
    # Iterate over cached data points
    for p in cache_list:
        # Check if the point's precomputed mask includes the current screen position
        if m in p.mask:
            # Compute distance from data point p to the ray through q
            s = distance_point_to_ray(p, q)  # [G] Euclidean distance from point to ray
            
            # Only compute if within the filter radius
            if s < p.filter_radius:
                # Compute filter value P(s)
                P_s = compute_filter_value(s, p.filter_radius)  # [G] Evaluates reconstruction kernel at s
                
                # Compute gradient contribution Vs
                Vs = compute_gradient_contribution(p, q, s)  # [G] Analytic gradient of kernel at s
                
                # Update total gradient
                g = (g[0] + p.weight * P_s * Vs[0],
                     g[1] + p.weight * P_s * Vs[1],
                     g[2] + p.weight * P_s * Vs[2])
                    
    return g
```

**Edge Cases and Pitfalls**
*   **Cache Update Frequency:** The cache must be updated when the ray leaves the $3 \times 3$ block to maintain correctness [S1].
*   **Mask Initialization:** The cache mask must be reset when the cache is re-centered [S1].
*   **Worst Case Complexity:** If all points pass the mask check, the algorithm still requires an $O(n)$ search for distance comparisons [S1].

## Operating characteristics
*   **Time Complexity:** Worst case remains $O(n)$, but average case is significantly reduced because distance comparisons are avoided for points whose masks do not indicate a potential hit [S1].
*   **Memory Complexity:** Requires storing a bit vector for each data point and a cache list per screen region [S1].
*   **Performance:** On a 55 MIPS HP-720 workstation, the combination of masking and caching resulted in a speedup of more than an order of magnitude for three test cases [S1].
    *   **Loop A (Perimeter contour):** Unoptimized: 15.5s; Mask: 2.2s; Mask+Cache: 1.15s [S1].
    *   **Loop B (Short, oval interior contour):** Unoptimized: 13.2s; Mask: 3.6s; Mask+Cache: 1.32s [S1].
    *   **Loop C (Long, convoluted interior contour):** Unoptimized: 36.0s; Mask: 7.6s; Mask+Cache: 11.3s [S1].
*   **Strengths:** Significantly reduces the number of expensive distance computations by filtering candidates via bit vectors [S1].
*   **Limitations:** Requires precomputing view-dependent bit vectors for each data sample [S1].

## Background
This method was presented in the context of computing screen-space curves of constant intensity (iso-curves) for emission-only projections of volume data [S1]. It was designed to support a predictor-corrector method for tracing arbitrarily long iso-contours with given tolerance [S1]. The work was published in 1994 [S1].

## Sources
[S1] Iso-Contour Volume Rendering, https://doi.org/10.1145/197938.197977, fetched 2026-11-05
