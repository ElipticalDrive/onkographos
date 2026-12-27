# Sorting Algorithms


## Overview
Sort-first approaches place the sorting phase early in the graphics flow, before rasterizing and transforming primitives [S1]. Correct ordering ensures proper alpha blending [Parent](8126-splat-sorting-and-composition.md). Without correct ordering, visual popping artifacts occur when the camera orbits [S2, unofficial]. This article covers computational methods for performing the sort efficiently, ranging from CPU-based background threads to GPU-native parallel sorts [S1][S2, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** A set of $N$ splats or records, each containing a depth key and associated attributes (color, opacity, covariance) [S3, unofficial].
*   **Output:** A sorted list of indices or full records ordered by depth $d_i$ from back to front (largest distance to smallest) [S3, unofficial].

### Data Structures
1.  **Index Sorting:** Stores pairs $(d_i, i)$, where $i$ is the original index, preserving the link to the original data without moving large memory blocks [S3, unofficial].
2.  **Record Sorting:** Shuffles full records (data) rather than just indices. Records are broken into a Structure of Arrays (SoA) with typical lengths of 32, 64, or 128 bits [S3, unofficial].
3.  **Concatenated Runs:** For merging pre-sorted lists (e.g., from multiple renderers), inputs are concatenated into a single array before merging [S4, unofficial].

### Algorithm Steps
1.  **Compute Depth:** For each splat $i$, calculate $d_i = \| \mathbf{p}_i - \mathbf{c} \|$, where $\mathbf{p}_i$ is the splat's mean position and $\mathbf{c}$ is the camera position [S1].
2.  **Sort:**
    *   *CPU:* Offload to a background thread (e.g., WebWorker) to decouple sorting from the main rendering loop [S2, unofficial].
    *   *GPU (Index):* Perform parallel radix sort or bitonic sort on the key-index pairs [S3, unofficial][S1].
    *   *GPU (Record):* Perform index sort on keys, then shuffle full records using texture memory to mitigate non-coalesced reads [S3, unofficial].
    *   *GPU (Merge):* Concatenate pre-sorted arrays and apply a stable sort or cascaded merge [S4, unofficial][S1].
3.  **Retrieve Order:** Use the sorted indices to fetch splat data in depth order [S3, unofficial].
4.  **Composite:** Render splats in the sorted order using the compositing equation defined in [Parent](8126-splat-sorting-and-composition.md).

### Parameters
*   `cameraPositionProvider`: An optional lambda returning the camera's world position. If null, the scene camera is used for sorting [S2, unofficial].

### Edge Cases and Pitfalls
*   **Camera Movement:** Without sorting (or with incorrect sorting), the compositing order remains as loaded, causing visual popping artifacts when orbiting the camera [S2, unofficial].
*   **Non-Coalesced Reads:** In record sorting, the final shuffle step involves accessing data in arbitrary-like order from the original array while outputting sorted data sequentially, leading to non-coalesced reading which is a major bottleneck [S3, unofficial].
*   **Pre-sorted Assumption:** Unique Sorted Merge is only correct if every input array is already sorted. Use `unique` if unsure [S4, unofficial].
*   **Precision:** Index sorting keeps key counting independent, preserving full precision and index range, whereas combining value and index into the same sorting register may lose precision [S4, unofficial].

## Subtopics

### [CPU-Based Splat Sorting](2097-cpu-based-splat-sorting.md)
CPU-Based Splat Sorting is a method for reordering 3D Gaussian splats by depth to enable correct front-to-back alpha blending, typically offloaded to a background thread (such as a WebWorker) to decouple sorting from the main rendering loop. It solves the non-commutative nature of alpha-compositing by ensuring splats are drawn in the correct visibility order, addressing the performance bottleneck of sorting millions of splats on the main thread. Unlike GPU-based alternatives like Bitonic Sort, it avoids the overhead of complex parallel sorting algorithms on the GPU, allowing the GPU to focus exclusively on rasterization.

### [Cascaded 2-way Merge for Global Splat Sorting](7689-cascaded-2-way-merge-for-global-splat-sorting.md)
This method merges depth-sorted splat lists from multiple independent Gaussian Splat renderers into a single globally sorted order buffer using a cascaded binary merge tree. It solves the problem of incorrect depth ordering when rendering multiple active splat scenes simultaneously by delegating sorting execution to a global sorter and rendering to a global renderer. Unlike per-renderer rendering, where each renderer handles its own depth sorting and draw calls independently, this approach ensures a unified depth buffer across all active renderers. It differs from [CPU-Based Splat Sorting](2097-cpu-based-splat-sorting.md), [Half-Angle Slicing with Odd-Even Merge Sort](14210-half-angle-slicing-with-odd-even-merge-sort.md), [Bitonic Sort](14217-bitonic-sort.md), and [Index Sorting](15067-index-sorting.md) by operating on pre-sorted lists from multiple renderers in a single GPU pass.

### [Half-Angle Slicing with Odd-Even Merge Sort](14210-half-angle-slicing-with-odd-even-merge-sort.md)
Half-angle slicing with odd-even merge sort is a GPU-based volume rendering technique for particle systems that sorts particles along a view-dependent axis (the half-angle between light and view) to correctly handle transparency and shadows. It differs from standard front-to-back or back-to-front splatting by dynamically aligning the sorting axis with the light direction, enabling efficient single-pass opacity accumulation in a light-space texture for shadow casting.

### [Bitonic Sort](14217-bitonic-sort.md)
Bitonic Sort is a data-independent network sorting algorithm implemented on the GPU to sort particles or voxels by depth, ensuring correct rendering order for splatting without CPU-GPU data exchange bottlenecks. Unlike Odd-Even Merge Sort, which provides only partial ordering suitable for spread-out frame processing, Bitonic Sort guarantees exact ordering at each frame, making it necessary for applications requiring strict depth coherence. It is chosen over Adaptive Bitonic Sort (ABisort) in some implementations due to library accessibility and ease of adaptation, despite ABisort having potentially better complexity.

### [Index Sorting](15067-index-sorting.md)
Index sorting sorts indices (or data pointers) alongside keys, allowing related information to be traced back from the original array using the sorted index. It differs from value sorting by requiring an additional shuffle step of the indices, which increases memory bandwidth requirements and exacerbates cache misses. Unlike methods that combine value and index into the same sorting register, index sorting keeps key counting independent, preserving full precision and index range.

### Back-to-front Splat Sorting
A compositing technique for splats (oriented ellipses) that sorts them back-to-front relative to a camera viewpoint to ensure correct translucent blending [S2, unofficial]. When `cameraPositionProvider` is null, the `SplatNode` automatically sorts its splats for the scene camera's current position [S2, unofficial]. If `cameraPositionProvider` is provided, the node sorts splats for the viewpoint returned by that provider instead of the scene camera [S2, unofficial]. The sorting is performed on a background thread whenever the camera moves [S2, unofficial]. Without a `cameraPositionProvider` (and thus without sorting), the compositing order remains as loaded, causing visual popping artifacts when orbiting the camera [S2, unofficial].

### Record Sorting
A sorting method that shuffles full records (data) rather than just indices, used to increase cache coherency with frequently-accessed sorted data [S3, unofficial]. The process involves: 1) Generating a simple spatial index for each input value. 2) Performing index sorting on the key-index pair array. 3) Performing the full shuffling step for record sorting if needed. 4) Using texture memory to fetch data during the shuffle step to improve performance over typical mapping using global memory [S3, unofficial]. Record sizes tested are 32, 64, and 128 bits [S3, unofficial]. The structure breaks a regular array of records into a structure of arrays with typical length types [S3, unofficial]. The final shuffle step involves accessing data in arbitrary-like order from the original array while outputting sorted data sequentially, leading to non-coalesced reading which is a major bottleneck [S3, unofficial]. Using texture fetching provides a factor of three improvement in shuffling performance over typical mapping using global memory for uniformly distributed inputs [S3, unofficial].

### Unique Sorted Merge
Concatenates input sorted key arrays into one array [S4, unofficial]. If multiple arrays, sorts using a stable sort to merge pre-sorted runs [S4, unofficial]. If array length < 2, returns as is [S4, unofficial]. Deduplicates by keeping elements where `out[1:] != out[:-1]` (prepended with True) [S4, unofficial]. Only correct if every input array is already sorted [S4, unofficial]. It is 12x faster than `unique` for two 4M-key arrays and 150x for a single one, because it merges existing runs instead of re-sorting [S4, unofficial].

## Operating characteristics
*   **Memory Complexity:** Index sorting requires $O(N)$ for keys and indices. Record sorting requires $O(N)$ for the full records [S3, unofficial].
*   **Performance:** GPU sorting avoids CPU-GPU data transfer bottlenecks if data is already in graphic memory [S3, unofficial]. Texture memory can improve record shuffling performance by a factor of three compared to global memory mapping [S3, unofficial]. Unique Sorted Merge is 12x faster than `unique` for two 4M-key arrays and 150x for a single one [S4, unofficial].
*   **Strengths:** Correct alpha blending, no popping artifacts [Parent](8126-splat-sorting-and-composition.md)[S2, unofficial].
*   **Limitations:** Sorting is expensive for large $N$. Non-coalesced reads in record sorting can be a bottleneck [S3, unofficial].

## Background
Parallel volume rendering enables the high-quality, interactive visualization of large datasets across a cluster of machines [S1]. There are three basic parallel volume rendering techniques: sort-first approaches place the sorting phase early in the graphics flow, before rasterizing and transforming the primitives. If sorting takes place between those steps, it's a sort-middle technique, while sorting following both other steps is a sort-last approach [S1].

## Sources
[S1] More on Volume Rendering, https://www.heavy.ai/technical-glossary/volume-rendering, fetched 2026-10-28
[S2] feat(sceneview): sort splats for the scene camera by default and add …, https://github.com/sceneview/sceneview/commit/5f2a4dd1f683ddb444669be54b78ce7913b55b70, fetched 2026-10-30 (unofficial)
[S3] Fast 4-way parallel radix sorting on GPUs, https://www.sci.utah.edu/~csilva/papers/cgf.pdf, fetched 2026-10-29 (unofficial)
[S4] navis-org/sparse-cubes, https://github.com/navis-org/sparse-cubes, fetched 2026-10-26 (unofficial)
