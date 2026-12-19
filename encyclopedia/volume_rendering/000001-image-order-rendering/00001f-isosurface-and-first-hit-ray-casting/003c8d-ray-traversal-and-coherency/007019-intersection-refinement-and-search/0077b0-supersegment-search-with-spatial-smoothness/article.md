# Supersegment Search with Spatial Smoothness

Also called: Adjacency Search, Finding the first supersegment on a ray, Optimized supersegment search

## Overview
Supersegment Search with Spatial Smoothness is an algorithm designed to efficiently locate the first supersegment intersected by a ray within a sorted list of supersegments $\mathbb{L}_i$ [S1]. It solves the problem of minimizing memory latency and thread divergence in GPU-based volume rendering by leveraging the spatial coherence of volume data, where neighboring ray lists typically contain supersegments of similar sizes [S1]. Unlike standard binary search which seeds from the middle of the list, this method uses the index of the last intersected supersegment from the previous ray list as an initial guess, reducing the search space and improving frame rates by up to 40% compared to baselines [S1].

## How it works
The method operates on a list $\mathbb{L}_i$ of supersegments $\mathbb{S}$, which are sorted by their position along the ray [S1]. The core assumption is that for adjacent ray lists $\mathbb{L}_h$ and $\mathbb{L}_i$, the indices of intersected supersegments are spatially correlated [S1].

### Inputs and Outputs
**Inputs:**
*   $d_{entry}$: The entry intercept of the ray in the current list $\mathbb{L}_i$ (in NDC) [S1].
*   $d_{exit}$: The exit intercept of the ray in the current list $\mathbb{L}_i$ [S1].
*   $p$: The index of the last supersegment intersected in the previous list $\mathbb{L}_h$ [S1]. If no supersegment was intersected in $\mathbb{L}_h$, $p$ is the index of the closest supersegment from the previous exit point [S1].
*   $maxSupersegments$: The total number of supersegments in the current list $\mathbb{L}_i$ [S1].
*   $b(\mathbb{S}_k)$: A function returning the back-depth (boundary) of supersegment $\mathbb{S}_k$ [S1].
*   $f(\mathbb{S}_k)$: A function returning the front-depth (entry boundary) of supersegment $\mathbb{S}_k$ [S1].

**Outputs:**
*   $index$: The index $j$ of the first supersegment $\mathbb{S}_j^i$ intersected in $\mathbb{L}_i$. Returns $-1$ if no supersegment is intersected [S1].
*   $supseg\_found$: A boolean flag indicating if a valid intersection was found [S1].

### Data Structures
The supersegments in $\mathbb{L}_i$ are stored in an array or list sorted by depth [S1]. Each supersegment $\mathbb{S}_k$ provides access to its front depth $f(\mathbb{S}_k)$ and back depth $b(\mathbb{S}_k)$ [S1].

### Algorithm Steps
The algorithm determines the first intersected supersegment using a hybrid approach of direct checking and binary search, optimized for GPU execution to minimize thread divergence [S1].

1.  **Initialization:** Initialize `bin_search_end` and `bin_search_start` to $-1$ [S1].
2.  **First List Check:** If $\mathbb{L}_i$ is the first list intersected by the ray (i.e., no previous list $\mathbb{L}_h$ exists or $p$ is invalid/negative), set the binary search range to the full list: `bin_search_end` = $maxSupersegments - 1$ and `bin_search_start` = $0$ [S1].
3.  **Initial Guess Evaluation:** If $p$ is valid (non-negative):
    *   Pre-fetch $b_1 = b(\mathbb{S}_p^i)$ if $\mathbb{S}_p^i$ exists, else $b_1 = \infty$ [S1].
    *   Pre-fetch $b_0 = b(\mathbb{S}_{p-1}^i)$ if $\mathbb{S}_{p-1}^i$ exists, else $b_0 = -\infty$ [S1].
    *   Calculate the interval indicator: $interval = (b_1 \ge d_{entry}) + (b_0 \ge d_{entry})$ [S1].
4.  **Interval Analysis:**
    *   **Case 0 ($interval = 0$):** This implies $b_1 < d_{entry}$ and $b_0 < d_{entry}$ [S1]. The ray entry point is ahead of both the candidate supersegment $\mathbb{S}_p^i$ and its predecessor [S1]. Set `bin_search_end` = $maxSupersegments - 1$, `bin_search_start` = $p + 1$ [S1].
    *   **Case 2 ($interval = 2$):** This implies $b_1 \ge d_{entry}$ and $b_0 \ge d_{entry}$ [S1]. The ray entry point is behind both the candidate and its predecessor [S1]. Set `bin_search_end` = $p - 1$, `bin_search_start` = $0$ [S1].
    *   **Case 1 ($interval = 1$):** This implies $b_0 < d_{entry} \le b_1$ [S1]. The ray entry point lies between the back depths of the predecessor and the candidate [S1].
        *   If $b_1 < \infty$ (meaning $\mathbb{S}_p^i$ exists and covers the entry point), set $supseg\_found = true$, $index = p$, and $depthEnd = b_1$ [S1].
        *   If $b_1 = \infty$ (meaning $\mathbb{S}_p^i$ does not exist), set `bin_search_end` = $p - 1$, `bin_search_start` = $0$ [S1].
5.  **Binary Search Execution:** If `bin_search_end` is not $-1$, call the binary search function $BinS(d_{entry}, bin\_search\_start, bin\_search\_end)$ to find the index $j$ such that $b(\mathbb{S}_{j-1}) < d_{entry} < b(\mathbb{S}_j)$ [S1]. Update $index$ with the result [S1].
6.  **Validation:** Calculate $depthStart = f(\mathbb{S}_{index})$ [S1]. If $depthStart > d_{exit}$, the ray passes between supersegments without intersecting any [S1]. Set $supseg\_found = false$ and $index = -1$ [S1].
7.  **Adjacency Search:** Once the first supersegment is found, subsequent supersegments in the list are found by checking adjacent indices (next or preceding) based on the ray direction, defined by the sign of the scalar product between the ray and the original ray vector in world space [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def find_first_supersegment(d_entry, d_exit, p, max_supersegments, get_back_depth, get_front_depth, exists_supersegment):
    """
    Finds the first supersegment intersected in list L_i.
    
    Args:
        d_entry: Entry intercept of the ray in L_i.
        d_exit: Exit intercept of the ray in L_i.
        p: Index of the last supersegment intersected in the previous list L_h.
        max_supersegments: Total number of supersegments in L_i.
        get_back_depth(k): Returns b(S_k).
        get_front_depth(k): Returns f(S_k).
        exists_supersegment(k): Returns True if S_k exists.
        
    Returns:
        index: Index of the first intersected supersegment, or -1 if none.
        supseg_found: Boolean indicating if an intersection was found.
    """
    bin_search_end = -1
    bin_search_start = -1
    supseg_found = False
    index = -1
    depthEnd = 0.0

    # Case 1: First list or invalid previous index
    if p < 0:
        bin_search_end = max_supersegments - 1
        bin_search_start = 0
    else:
        # Pre-fetch boundary depths
        b1 = get_back_depth(p) if exists_supersegment(p) else float('inf')
        b0 = get_back_depth(p - 1) if exists_supersegment(p - 1) else float('-inf')
        
        # Calculate interval indicator
        interval = (1 if b1 >= d_entry else 0) + (1 if b0 >= d_entry else 0)
        
        if interval == 0:
            # Ray is ahead of S_p^i and S_{p-1}^i
            bin_search_end = max_supersegments - 1
            bin_search_start = p + 1
        elif interval == 2:
            # Ray is behind S_p^i and S_{p-1}^i
            bin_search_end = p - 1
            bin_search_start = 0
        else:
            # interval == 1: d_entry is between b0 and b1
            if b1 < float('inf'):
                # S_p^i exists and covers the entry point
                supseg_found = True
                index = p
                depthEnd = b1
            else:
                # S_p^i does not exist, search to the left
                bin_search_end = p - 1
                bin_search_start = 0

    # Perform binary search if range was determined
    if bin_search_end != -1:
        # Standard binary search implementation [G]
        index = binary_search(d_entry, bin_search_start, bin_search_end, get_back_depth)
        
    # Validate intersection
    if index != -1:
        depth_start = get_front_depth(index)
        if depth_start > d_exit:
            supseg_found = False
            index = -1
        else:
            supseg_found = True
    else:
        supseg_found = False

    return index, supseg_found

def binary_search(d, start, stop, get_back_depth):
    """
    Binary search for the first supersegment S_j such that b(S_{j-1}) < d < b(S_j).
    Limited to start <= j <= stop.
    """
    low = start
    high = stop
    result = -1
    
    while low <= high:
        mid = (low + high) // 2
        b_mid = get_back_depth(mid)
        
        # We need the first mid where b(S_mid) > d
        if b_mid <= d:
            low = mid + 1
        else:
            # Check lower bound: b(S_{mid-1}) < d
            if mid == 0:
                # b(S_{-1}) is effectively -infinity, so condition holds
                result = mid
                break
            else:
                b_prev = get_back_depth(mid - 1)
                if b_prev < d:
                    result = mid
                    break
                else:
                    high = mid - 1
                    
    return result
```

### Parameters
*   $d_{entry}$: Entry intercept in NDC [S1].
*   $d_{exit}$: Exit intercept in NDC [S1].
*   $maxSupersegments$: Total count of supersegments in the list [S1].
*   Typical values: Not given in the sources [S1].

### Edge Cases and Pitfalls
*   **Invalid Previous Index:** If $p$ is negative (no previous intersection), the algorithm defaults to a full binary search from $0$ to $maxSupersegments - 1$ [S1].
*   **Non-existent Supersegments:** If $\mathbb{S}_p^i$ or $\mathbb{S}_{p-1}^i$ do not exist, their back-depths are treated as $\infty$ or $-\infty$ respectively to maintain the interval logic [S1].
*   **Ray Passing Between Supersegments:** If the front-depth of the determined supersegment ($depthStart$) is greater than the ray's exit distance ($d_{exit}$), the ray passes between supersegments without intersecting any [S1]. In this case, $index$ is set to $-1$ and $supseg\_found$ is set to false [S1].
*   **Ray Direction:** The algorithm assumes the angle between the intersecting ray and the original ray is less than $90^\circ$ for the adjacency search direction, but the core search logic is applicable in both cases [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Access:** The method reduces memory accesses compared to a simple binary search seeded at the middle element by leveraging spatial smoothness [S1].
*   **Performance:** Yields up to 40% better frame rates compared to the best-performing baseline (linear or binary search) for finding the first supersegment [S1].
*   **Strengths:** Minimizes memory latency and thread divergence on GPUs by reducing the search space and using pre-fetching [S1].
*   **Limitations:** Relies on the assumption of spatial smoothness; performance may degrade if the volume data lacks coherence between adjacent ray lists [S1].

## Background
The method was introduced in the context of efficient raycasting of Volumetric Depth Images (VDI) for remote visualization of large volumes [S1]. It builds upon the fast voxel traversal algorithm by Amanatides and Woo to determine intersected lists $\mathbb{L}$ and their entry/exit points [S1]. The specific algorithm (Algorithm 2 in the source) was designed to optimize the search for supersegments within these lists, addressing the bottleneck of finding the first intersection in sorted lists [S1].

## Sources
[S1] Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates, https://doi.org/10.1109/pacificvis56936.2023.00014, fetched 2026-10-24
