# Supersegment Search with Spatial Smoothness

Also called: Adjacency Search, Finding the first supersegment on a ray, Optimized supersegment search

## Overview
Supersegment Search with Spatial Smoothness is an algorithm for locating the first supersegment intersected by a ray within a sorted list $\mathbb{L}_i$, leveraging spatial coherence in volume data to minimize memory accesses [S1]. It differs from siblings like [Volumetric Isosurface Rendering with Intersection Refinement](958-volumetric-isosurface-rendering-with-intersection-refinement.md) by operating on pre-computed supersegment lists rather than raw voxel grids, using the index of the last intersected supersegment from the previous ray list as a seed for a pruned binary search [S1]. This approach reduces memory latency and thread divergence compared to standard binary search or linear search baselines [S1].

## How it works
The method assumes the volume is traversed using a fast voxel traversal algorithm (e.g., Amanatides and Woo) to determine intersected lists $\mathbb{L}_i$ and their entry/exit intercepts [S1]. Within each list, supersegments $\mathbb{S}$ are sorted by position [S1]. Once the first supersegment is found, subsequent ones are located via adjacency search (checking the next or preceding index based on ray direction) [S1].

### Inputs and Outputs
**Inputs:**
*   $d_{entry}$: Entry intercept of the ray in the current list $\mathbb{L}_i$ (in NDC) [S1].
*   $d_{exit}$: Exit intercept of the ray in the current list $\mathbb{L}_i$ [S1].
*   $p$: The index of the last supersegment intersected in the previous list $\mathbb{L}_h$ [S1]. If no supersegment was intersected in $\mathbb{L}_h$, $p$ is the index of the closest supersegment from the previous exit point [S1].
*   $maxSupersegments$: Total number of supersegments in the current list $\mathbb{L}_i$ [S1].
*   $b(\mathbb{S}_k)$: A function returning the back-depth (boundary) of supersegment $\mathbb{S}_k$ [S1].
*   $f(\mathbb{S}_k)$: A function returning the front-depth (start position) of supersegment $\mathbb{S}_k$ [S1].

**Outputs:**
*   $index$: The index $j$ of the first supersegment $\mathbb{S}_j$ intersected in $\mathbb{L}_i$ [S1]. Returns -1 if no such supersegment exists (ray passes between supersegments) [S1].
*   $supseg\_found$: Boolean flag indicating if a valid supersegment was found [S1].
*   $depthEnd$: The back-depth of the found supersegment, used for opacity accumulation [S1].

### Data Structures
*   **Supersegment List $\mathbb{L}_i$**: An array of supersegment objects [S1]. Each object $\mathbb{S}_k$ must provide access to its front-depth $f(\mathbb{S}_k)$ and back-depth $b(\mathbb{S}_k)$ [S1]. The list is sorted by position [S1].
*   **Previous Index $p$**: An integer index carried over from the traversal of the previous list $\mathbb{L}_h$ [S1].

### Algorithm Steps
The algorithm determines the first intersected supersegment by pruning the binary search space using the spatial smoothness assumption (neighboring lists have similar supersegment sizes) [S1].

1.  **Initialization**: Set `bin_search_end = -1` and `bin_search_start = -1` [S1].
2.  **First List Check**: If $\mathbb{L}_i$ is the first list intersected by the ray, perform a standard binary search from index 0 to $maxSupersegments - 1$ to find the first intersected supersegment and return [S1].
3.  **Seed Retrieval**: Retrieve $p$, the index of the last supersegment intersected in the previous list $\mathbb{L}_h$ [S1].
4.  **Direct Check**: Test if supersegment $\mathbb{S}_p^i$ (the supersegment at index $p$ in the current list) is the first intersected supersegment in $\mathbb{L}_i$ [S1]. This is true if $b(\mathbb{S}_p^i) \ge d_{entry}$ and $f(\mathbb{S}_p^i) \le d_{entry}$ (implied by the interval logic below) [S1]. If yes, return $p$ [S1].
5.  **Pruning via Interval Calculation**:
    *   Pre-fetch $b_1 = b(\mathbb{S}_p^i)$ if $\mathbb{S}_p^i$ exists, else $b_1 = \infty$ [S1].
    *   Pre-fetch $b_0 = b(\mathbb{S}_{p-1}^i)$ if $\mathbb{S}_{p-1}^i$ exists, else $b_0 = -\infty$ [S1].
    *   Calculate `interval` = $(b_1 \ge d_{entry}) + (b_0 \ge d_{entry})$ [S1].
    *   **Case Interval 0**: Both $b_1 < d_{entry}$ and $b_0 < d_{entry}$ [S1]. The entry point is behind both the current and previous supersegments [S1]. Set `bin_search_end = maxSupersegments - 1` and `bin_search_start = p + 1` [S1].
    *   **Case Interval 2**: Both $b_1 \ge d_{entry}$ and $b_0 \ge d_{entry}$ [S1]. The entry point is in front of both [S1]. Set `bin_search_end = p - 1` and `bin_search_start = 0` [S1].
    *   **Case Interval 1**: One condition is true, one is false [S1].
        *   If $b_1 < \infty$ (meaning $\mathbb{S}_p^i$ exists and $b_1 \ge d_{entry}$ while $b_0 < d_{entry}$), then $\mathbb{S}_p^i$ contains the entry point [S1]. Set `supseg_found = true`, `index = p`, and `depthEnd = b_1` [S1].
        *   If $b_1 = \infty$ (meaning $\mathbb{S}_p^i$ does not exist), set `bin_search_end = p - 1` and `bin_search_start = 0` [S1].
6.  **Binary Search Execution**: If `bin_search_end != -1`, call `BinS(d_entry, bin_search_start, bin_search_end)` to get the `index` [S1]. `BinS` returns an index $j$ such that $b(\mathbb{S}_{j-1}) < d_{entry} < b(\mathbb{S}_j)$, limited to the range $[bin\_search\_start, bin\_search\_end]$ [S1].
7.  **Validation**:
    *   Get `depthStart = f(S_index)` [S1].
    *   If `depthStart > d_exit`, the ray passes between supersegments without intersecting any [S1]. Set `supseg_found = false` and `index = -1` [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def supersegment_search(d_entry, d_exit, p, max_supersegments, get_back_depth, get_front_depth, supersegment_exists):
    """
    Finds the first supersegment intersected in list L_i.
    
    Args:
        d_entry: Entry intercept of the ray in L_i.
        d_exit: Exit intercept of the ray in L_i.
        p: Index of the last supersegment intersected in the previous list L_h.
        max_supersegments: Total number of supersegments in L_i.
        get_back_depth(k): Returns b(S_k). Returns infinity if k is invalid.
        get_front_depth(k): Returns f(S_k).
        supersegment_exists(k): Returns True if supersegment at index k exists.
        
    Returns:
        index: Index of the first intersected supersegment, or -1 if none.
        supseg_found: Boolean indicating if a valid supersegment was found.
        depth_end: Back-depth of the found supersegment.
    """
    bin_search_end = -1
    bin_search_start = -1
    supseg_found = False
    index = -1
    depth_end = 0

    # If p is invalid (negative), search the full list
    if p < 0:
        bin_search_end = max_supersegments - 1
        bin_search_start = 0
    else:
        # Pre-fetch boundary values
        b1 = get_back_depth(p) if supersegment_exists(p) else float('inf')
        b0 = get_back_depth(p - 1) if supersegment_exists(p - 1) else float('-inf')
        
        # Calculate interval: 0, 1, or 2
        interval = (b1 >= d_entry) + (b0 >= d_entry)
        
        if interval == 0:
            # Entry is behind both S_p and S_{p-1}
            bin_search_end = max_supersegments - 1
            bin_search_start = p + 1
        elif interval == 2:
            # Entry is in front of both S_p and S_{p-1}
            bin_search_end = p - 1
            bin_search_start = 0
        else:
            # Interval is 1. Check if S_p actually exists and covers the entry
            if b1 < float('inf'):
                supseg_found = True
                index = p
                depth_end = b1
            else:
                # S_p does not exist, search backwards from p-1
                bin_search_end = p - 1
                bin_search_start = 0

    # Perform binary search if needed
    if bin_search_end != -1:
        index = binary_search(d_entry, bin_search_start, bin_search_end, get_back_depth)
        
    # Validate the result
    if index != -1:
        depth_start = get_front_depth(index)
        if depth_start > d_exit:
            supseg_found = False
            index = -1
    else:
        supseg_found = False
        
    return index, supseg_found, depth_end

def binary_search(d_entry, start, stop, get_back_depth):
    """
    Binary search for the first supersegment S_j such that b(S_{j-1}) < d_entry < b(S_j).
    Limited to indices in [start, stop].
    """
    low = start
    high = stop
    result = -1
    
    while low <= high:
        mid = (low + high) // 2
        b_mid = get_back_depth(mid)
        
        if b_mid <= d_entry:
            low = mid + 1
        else:
            if mid == 0:
                result = mid
                break
            else:
                b_prev = get_back_depth(mid - 1)
                if b_prev < d_entry:
                    result = mid
                    break
                else:
                    high = mid - 1
                    
    return result
```

### Parameters
*   $d_{entry}$, $d_{exit}$: Ray intercepts in NDC [S1].
*   $maxSupersegments$: Count of supersegments in the list [S1].

### Edge Cases and Pitfalls
*   **Invalid $p$**: If $p$ is negative, the search defaults to the full list range $[0, maxSupersegments - 1]$ [S1].
*   **Non-existent Supersegments**: If $\mathbb{S}_p^i$ or $\mathbb{S}_{p-1}^i$ do not exist, their boundary values are set to $\infty$ or $-\infty$ respectively to ensure correct interval calculation [S1].
*   **Ray Passing Between Supersegments**: If the front-depth of the determined supersegment is greater than the ray's exit distance ($d_{exit}$), the ray passes between supersegments without intersecting any [S1]. In this case, `index` is set to -1 and `supseg_found` is false [S1].
*   **Ray Direction**: The algorithm assumes the angle between the intersecting ray and the original ray is less than $90^\circ$, but is equally applicable in both cases [S1].

## Operating characteristics
*   **Performance**: Yields up to 40% better frame rates compared to the best-performing baseline (linear or binary search) for finding the first supersegment [S1].
*   **Memory Access**: Reduces memory accesses compared to a simple binary search seeded at the middle element of the list [S1].
*   **Strengths**: Minimizes memory latency and thread divergence on GPUs by leveraging spatial smoothness and pruning the binary search space [S1].
*   **Limitations**: Relies on the assumption of spatial smoothness (neighboring lists have similar supersegment sizes) [S1].

## Background
The method is presented in [S1] for efficient raycasting of Volumetric Depth Images (VDI) for remote visualization of large volumes at high frame rates. It builds upon the fast voxel traversal algorithm by Amanatides and Woo for list intersection [S1]. The approach was developed to address the performance bottlenecks of finding the first supersegment in a list, which is a critical step in VDI rendering [S1]. The authors demonstrated the method's effectiveness through frame rate comparisons and memory access analysis [S1].

## Sources
[S1] Efficient Raycasting of Volumetric Depth Images for Remote Visualization of Large Volumes at High Frame Rates, https://doi.org/10.1109/pacificvis56936.2023.00014, fetched 2026-10-24
