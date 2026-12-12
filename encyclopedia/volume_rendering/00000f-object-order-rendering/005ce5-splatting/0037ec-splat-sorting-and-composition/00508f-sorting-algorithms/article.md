# Sorting Algorithms


## Overview
Sorting Algorithms in volume rendering reorder volumetric primitives by depth to ensure correct alpha compositing [S2, unofficial]. Splatting projects primitives to screen space and requires a specific draw order (typically back-to-front) to blend transparency correctly [S2, unofficial]. Sorting algorithms solve the ordering problem efficiently, either by reordering data values (Record Sorting) or by producing a permutation of indices (Index Sorting) to preserve associated metadata [S3, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** A set of $N$ splats. For Index Sorting, the input is an array of keys (e.g., depth) and an associated index array [S3, unofficial]. For Record Sorting, the input includes full data records [S3, unofficial].
*   **Output:** A sorted sequence of splats or a permutation array $P$ such that $z_{P[0]} \ge z_{P[1]} \ge \dots \ge z_{P[N-1]}$ (back-to-front) [G].

### Data Structures
*   **Index Sorting:** Two parallel arrays of size $N$: `keys` (floats) and `indices` (integers) [S3, unofficial].
*   **Record Sorting:** A Structure of Arrays (SoA) where each field is an array of size $N$ [S3, unofficial]. Record sizes tested are 32, 64, and 128 bits [S3, unofficial].
*   **Unique Sorted Merge:** Concatenated array of pre-sorted key arrays [S4, unofficial].

### Algorithm Steps
1.  **Depth Calculation:** Compute the depth of each splat relative to the camera viewpoint [G].
2.  **Sorting Execution:**
    *   **Index Sorting:** Perform a stable sort on the `keys` array [S3, unofficial]. Apply the resulting permutation to the `indices` array [S3, unofficial].
    *   **Record Sorting:** Generate a spatial index for each input value [S3, unofficial]. Perform index sorting on the key-index pair array [S3, unofficial]. Shuffle the full records according to the sorted indices [S3, unofficial].
    *   **Unique Sorted Merge:** Concatenate input sorted key arrays into one array [S4, unofficial]. If multiple arrays, sort using a stable sort to merge pre-sorted runs [S4, unofficial]. If array length < 2, return as is. Deduplicate by keeping elements where `out[1:] != out[:-1]` (prepended with True) [S4, unofficial].
3.  **Rendering:** Use the sorted order to rasterize splats back-to-front [S2, unofficial].

### Parameters
*   **Camera Position Provider:** An optional function returning the camera's world position. If null, the scene camera is used for sorting [S2, unofficial].
*   **Record Size:** 32, 64, or 128 bits [S3, unofficial].

### Edge Cases and Pitfalls
*   **Camera Movement:** Without sorting (or a `cameraPositionProvider`), compositing order remains as loaded, causing visual popping artifacts when orbiting the camera [S2, unofficial].
*   **Non-Coalesced Reads:** In Record Sorting, the final shuffle step involves accessing data in arbitrary-like order, leading to non-coalesced reading which is a major bottleneck [S3, unofficial].
*   **Pre-sorted Assumption:** Unique Sorted Merge is only correct if every input array is already sorted [S4, unofficial].
*   **Precision:** Index sorting preserves full precision and index range (up to 4 billion pairs on 32-bit hardware) by keeping key counting independent from index values [S3, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def index_sort(keys, indices):
    """
    Sorts keys and permutes indices accordingly.
    keys: List[float], N elements
    indices: List[int], N elements
    Returns: sorted_keys, sorted_indices
    """
    pairs = [(keys[i], i) for i in range(len(keys))]
    pairs.sort(key=lambda x: x[0], reverse=True)
    sorted_keys = [p[0] for p in pairs]
    sorted_indices = [p[1] for p in pairs]
    return sorted_keys, sorted_indices

def record_sort(records, keys):
    """
    Sorts full records based on keys using index sorting + shuffle.
    records: List of arrays (SoA), each of size N
    keys: List[float], N elements
    Returns: sorted_records
    """
    N = len(keys)
    indices = list(range(N))
    _, sorted_indices = index_sort(keys, indices)
    sorted_records = []
    for record_array in records:
        sorted_array = [record_array[sorted_indices[i]] for i in range(N)]
        sorted_records.append(sorted_array)
    return sorted_records

def unique_sorted_merge(*sorted_arrays):
    """
    Merges pre-sorted arrays and deduplicates.
    sorted_arrays: Variable number of sorted lists of keys
    Returns: Unique sorted list of keys
    """
    if not sorted_arrays:
        return []
    combined = []
    for arr in sorted_arrays:
        combined.extend(arr)
    if len(combined) < 2:
        return combined
    if len(sorted_arrays) > 1:
        combined.sort()
    unique_mask = [True] + [combined[i] != combined[i-1] for i in range(1, len(combined))]
    return [combined[i] for i, keep in enumerate(unique_mask) if keep]
```

## Subtopics

### [CPU-Based Splat Sorting](2097-cpu-based-splat-sorting.md)
Executes sorting on the CPU to avoid GPU sorting overhead, using asynchronous workers to keep the GPU focused on rasterization. Chosen for cross-platform compatibility, especially in web environments.

### [Cascaded 2-way Merge for Global Splat Sorting](7689-cascaded-2-way-merge-for-global-splat-sorting.md)
Merges pre-sorted splat lists from multiple independent renderers into a single globally depth-sorted order buffer using a cascaded binary merge tree. Chosen when multiple Gaussian Splat renderers operate in the same scene.

### [Half-Angle Slicing with Odd-Even Merge Sort](14210-half-angle-slicing-with-odd-even-merge-sort.md)
Sorts particles along a view-dependent axis (half-angle between light and view) using odd-even merge sort. Chosen for efficient accumulation of opacity from the light's perspective to compute volumetric shadows in a single pass.

### [Bitonic Sort](14217-bitonic-sort.md)
A network sorting algorithm implemented on the GPU. Chosen when strict per-frame ordering is required for correct alpha blending or occlusion culling, as it provides exact ordering unlike partial ordering methods.

### [Index Sorting](15067-index-sorting.md)
Produces a permutation of indices rather than reordering data values. Chosen when related information must be traced back to the original array, preserving full precision and index range.

### Back-to-front Splat Sorting
A compositing technique for splats that sorts them back-to-front relative to a camera viewpoint to ensure correct translucent blending [S2, unofficial]. It automatically sorts splats for the scene camera's current position if no `cameraPositionProvider` is given, or for a custom viewpoint if provided [S2, unofficial]. The sorting is performed on a background thread whenever the camera moves [S2, unofficial]. Without this sorting, compositing order remains as loaded, causing visual popping artifacts when orbiting the camera [S2, unofficial].

### Record Sorting
A sorting method that shuffles full records (data) rather than just indices, used to increase cache coherency with frequently-accessed sorted data [S3, unofficial]. It involves generating a spatial index, performing index sorting, and then shuffling the full records [S3, unofficial]. Record sizes tested are 32, 64, and 128 bits [S3, unofficial]. Using texture fetching provides a factor of three improvement in shuffling performance over typical mapping using global memory for uniformly distributed inputs [S3, unofficial]. The final shuffle step involves accessing data in arbitrary-like order, leading to non-coalesced reading which is a major bottleneck [S3, unofficial].

### Unique Sorted Merge
A method to merge pre-sorted key arrays by concatenating them and applying a stable sort, followed by deduplication [S4, unofficial]. It is 12x faster than `unique` for two 4M-key arrays and 150x for a single one, because it merges existing runs instead of re-sorting [S4, unofficial]. It is only correct if every input array is already sorted [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Index Sorting requires $O(N)$ for keys and indices. [G]
*   **Performance:** Record Sorting with texture fetching offers a 3x improvement in shuffling performance over global memory mapping [S3, unofficial]. Unique Sorted Merge is 12x faster than `unique` for two 4M-key arrays and 150x for a single one [S4, unofficial].
*   **Strengths:** Index Sorting preserves data integrity and precision. Record Sorting improves cache coherency. Unique Sorted Merge is highly efficient for merging existing runs. [S4, unofficial]
*   **Limitations:** Record Sorting suffers from non-coalesced reads during the shuffle step. Unique Sorted Merge requires pre-sorted inputs. [S4, unofficial] CPU-based sorting introduces latency and reduces GPU utilization. [G]

## Background
Sorting approaches in parallel volume rendering include sort-first (sorting early in the graphics flow), sort-middle (between rasterizing and transforming), and sort-last (after both) [S1]. GPU-based sorting algorithms were developed to avoid CPU-GPU data exchange bottlenecks, as transferring data is a performance bottleneck [S3, unofficial]. Index and Record Sorting techniques were refined to handle large datasets on GPUs, leveraging texture memory for improved performance [S3, unofficial].

## Sources
[S1] More on Volume Rendering, https://www.heavy.ai/technical-glossary/volume-rendering, fetched 2026-10-28
[S2] feat(sceneview): sort splats for the scene camera by default and add …, https://github.com/sceneview/sceneview/commit/5f2a4dd1f683ddb444669be54b78ce7913b55b70, fetched 2026-10-30 (unofficial)
[S3] Fast 4-way parallel radix sorting on GPUs, https://www.sci.utah.edu/~csilva/papers/cgf.pdf, fetched 2026-10-29 (unofficial)
[S4] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
