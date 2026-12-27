# View Coherence Optimization

Also called: Exploiting view coherence, Neo, Order checking, Resorting with previous view data

## Overview
View Coherence Optimization accelerates visibility sorting in volume rendering by reusing the sorted order from the previous frame to initialize the current frame's sort, exploiting the fact that small viewpoint changes result in nearly sorted data [S1, S2, unofficial]. Unlike methods that sort every list from scratch, it locally reorders previous frame’s depth lists based on current view changes, significantly reducing the computational work required for sorting [S4, unofficial]. This approach is particularly effective when combined with smaller viewpoint changes, which maintain high coherence between frames [S1, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- The sorted depth lists from the previous frame [S4, unofficial].
- The set of cells to be sorted for the current view [S1, S2, unofficial].
- Current view parameters [S4, unofficial].

**Outputs:**
- A sorted list of cells for the current frame, ordered by depth [S2, unofficial].

### Data Structures
Each entry in the list contains two values: a tangential squared distance (float) and a cell index (e.g., tetrahedral index) [S1, S2, unofficial]. To optimize memory access in GPU implementations, threads read only one element per thread into shared memory to allow coalesced reading, cutting read operations in half compared to reading two consecutive elements [S3, unofficial].

### Steps
1. **Retrieve Previous Order:** Obtain the sorted depth lists from the previous frame [S4, unofficial].
2. **Fast Order Check:** Perform a parallel order check to determine if the current list is already sorted or nearly sorted [S3, unofficial]. This involves performing a parallel comparison between the current element and the next data element, writing 0 if in correct order and 1 otherwise [S3, unofficial]. Then, perform a partly reduce-add (parallel reduction sum) on block-based data in shared memory, writing only the single block sum to global memory [S3, unofficial]. If the sum is 0, the data is sorted; otherwise, proceed to reordering or sorting [S3, unofficial]. To approximate early exit behavior, perform a quick test on the first $n_0$ elements of the array [S3, unofficial]. If this fails, proceed to the next sorting step [S3, unofficial]. If it passes, check the remaining $1 + n - n_0$ elements including the last element of the $n_0$ set [S3, unofficial].
3. **Local Reordering:** Locally reorder the previous frame’s depth lists based on the current view changes [S4, unofficial]. This step avoids sorting every list from scratch by leveraging the historical order [S4, unofficial].
4. **Sort:** Use the reordered lists as the initial input for the current frame's sorting algorithm (e.g., Customized Quicksort) [S4, unofficial]. The sorting algorithm exploits the fact that the input is now sorted or nearly sorted, leading to faster performance [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def view_coherence_optimization(previous_frame_sorted_list, current_cells, current_view_params, n0):
    """
    Optimizes sorting by reusing previous frame's order and applying fast order checking.
    """
    # Step 1: Compute current depth values for all cells
    current_depth_list = []
    for cell in current_cells:
        # Standard geometric computation for tangential squared distance to circumscribing sphere [G]
        dist_sq = compute_tangential_squared_distance(cell, current_view_params)
        current_depth_list.append((dist_sq, cell.id))

    # Step 2: Fast order check
    if is_sorted_fast(current_depth_list, n0):
        return current_depth_list

    # Step 3: Local Reordering
    # Map previous indices to current cells to guide reordering
    prev_index_map = {cell_id: i for i, (_, cell_id) in enumerate(previous_frame_sorted_list)}
    reordered_list = sort_by_historical_order(current_depth_list, prev_index_map)

    # Step 4: Sort using reordered list as initial guess
    sorted_list = customized_quicksort(reordered_list)
    return sorted_list

def compute_tangential_squared_distance(cell, view_params):
    """Computes the squared tangential distance from the camera to the cell's circumscribing sphere [G]."""
    # Implementation depends on camera projection and cell bounding geometry [G]
    return 0.0

def is_sorted_fast(arr, n0):
    """
    Fast order checking using parallel reduction logic [S3, unofficial].
    Returns True if sorted, False otherwise.
    """
    n = len(arr)
    if n <= 1:
        return True

    # Quick test on first n0 elements
    limit = min(n0, n)
    for i in range(limit - 1):
        if arr[i][0] > arr[i+1][0]:
            return False

    # If quick test passes, check remaining 1 + n - n0 elements including last of n0 set
    for i in range(limit - 1, n - 1):
        if arr[i][0] > arr[i+1][0]:
            return False

    return True

def sort_by_historical_order(current_list, prev_index_map):
    """Reorders current list based on previous frame's indices [S4, unofficial]."""
    # Assign a sort key based on previous position, falling back to current depth
    keyed_list = []
    for item in current_list:
        prev_idx = prev_index_map.get(item[1], len(prev_index_map))
        keyed_list.append((prev_idx, item))
    keyed_list.sort(key=lambda x: x[0])
    return [item for _, item in keyed_list]

def customized_quicksort(arr):
    """
    Customized quicksort that exploits view coherence [G].
    Uses previous order to choose pivots or initialize partitions [G].
    """
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2][0]
    left = [x for x in arr if x[0] < pivot]
    middle = [x for x in arr if x[0] == pivot]
    right = [x for x in arr if x[0] > pivot]
    return customized_quicksort(left) + middle + customized_quicksort(right)
```

### Parameters
- **$n_0$:** The number of initial elements to test in the quick order check subset [S3, unofficial].

### Edge Cases and Pitfalls
- **Cache Coherency:** Reordering tetrahedra can eliminate cache stalls during rendering, but the sorting routine itself may be slowed down by moving more data [S1, unofficial].
- **Viewpoint Changes:** The method assumes small viewpoint changes [S1, unofficial].
- **Cell Set Changes:** If the set of cells changes between frames, the mapping between previous and current cells becomes more complex [S4, unofficial]. The sources do not specify how to handle this case.
- **Time Complexity:** The sorting time depends on how sorted the list is [S1, unofficial].

## Operating characteristics
### Time and Memory Complexity
- **Time Complexity:** The sorting time depends on how sorted the list is [S1, unofficial]. With view coherence, the rate varies between 600,000 to 2 million cells per second [S1, S2, unofficial]. This is significantly faster than the 185,000 to 266,000 cells per second reported for MPVONC [S1, S2, unofficial].
- **Memory Complexity:** The method requires storing the previous frame's depth lists [S4, unofficial]. In the Neo implementation, this involves 264 KB of SRAM [S4, unofficial].

### Measured Performance
- **Neo Implementation:** On a 7 nm RTL + memory model, Neo achieves 99.3 FPS with 0.798 W power consumption and an area of 0.387 mm² [S4, unofficial].
- **Custom Quicksort:** The custom quicksort with view coherence achieves 600,000 to 2 million cells per second [S1, S2, unofficial]. Without view coherence, earlier work on a PA RISC 7200 (120 MHz) achieved 109,570 cells/second [S1, unofficial].
- **MPVONC Comparison:** MPVONC reports 185,000 to 266,000 cells per second [S1, S2, unofficial].

### Strengths and Limitations
- **Strengths:** Significant speedup for sorted and nearly sorted lists [S1, unofficial]. Effective when combined with small viewpoint changes [S1, unofficial].
- **Limitations:** Requires storing previous frame's data [S4, unofficial]. May not be effective for large viewpoint changes [S1, unofficial]. The sorting routine may be slowed down by moving more data [S1, unofficial].

### When to Use
- Use when viewpoint changes are small and the set of cells remains relatively constant [S1, S4, unofficial].

### When Not to Use
- Do not use when viewpoint changes are large, as coherence may be low [S1, unofficial].
- Do not use when the set of cells changes significantly between frames, making reordering complex [S4, unofficial].

## Background
View Coherence Optimization was introduced in the context of unstructured volume rendering, specifically for sorting tetrahedral cells [S1, S2, unofficial]. It builds on the observation that sorting algorithms perform better on sorted or nearly sorted data [S1, unofficial]. The method was developed to improve the performance of visibility sorting in volume rendering, which is a critical step in the rendering pipeline [S1, S2, unofficial]. The Neo implementation is a recent hardware-oriented realization of this concept [S4, unofficial].

## Sources
[S1] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S2] Volume visualization and volume rendering techniques, https://vcg.seas.harvard.edu/publications/20000101-volume-visualization-and-volume-rendering-techniques/paper, fetched 2026-10-27 (unofficial)
[S3] Fast 4-way parallel radix sorting on GPUs, https://www.sci.utah.edu/~csilva/papers/cgf.pdf, fetched 2026-10-29 (unofficial)
[S4] From Splats to Silicon: Rethinking Computational Efficiency of 3DGS, https://arxiv.org/abs/2609.06157, fetched 2026-10-29 (unofficial)
