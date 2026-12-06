# Compact Grid Method

Also called: Static Grid Representation

## Overview
The Compact Grid Method is a static data structure for representing a uniform grid acceleration structure that minimizes memory requirements by storing object indices in compacted lists within a single array, using a cell offset array to manage list boundaries without null pointers or extra tracking arrays [S1]. It solves the problem of excessive memory overhead in traditional grid implementations (which use linked lists or dynamic arrays with unused entries) by ensuring exactly one machine word per grid cell and one machine word per object reference [S1]. It sets itself apart from its sibling [Regular Grid Decomposition](7659-regular-grid-decomposition.md) and [MAP Grid Sampling and Filtering](15864-map-grid-sampling-and-filtering.md) by using a dense, linearized cell offset array rather than spatial hashing or multi-resolution decomposition, and from [Hashed Grid Method](9908-hashed-grid-method.md) by prioritizing shorter build times and simpler traversal logic over further memory compression [S1].

## How it works
**Inputs:** A set of $N$ objects (e.g., triangles) with known bounding boxes.
**Outputs:** Two static arrays:
1.  **L**: A 1D array of 32-bit unsigned integers containing the concatenated object indices for all non-empty cells.
2.  **C**: A 1D array of 32-bit unsigned integers of size $M+1$, representing the linearized 3D grid of cell offsets.

**Data Structures:**
*   **Array L**: Stores object indices. Size equals the total number of object-cell overlaps. Uses 32-bit unsigned integers, allowing indexing of over 4 billion objects [S1].
*   **Array C**: Stores offsets. Size $M+1$, where $M = M_x \times M_y \times M_z$ is the total number of cells. $C[i]$ stores the starting index in $L$ for the object list of cell with 1D index $i+1$ (i.e., $C[i]$ points to one past the end of cell $i$'s list). The extra position $C[M]$ handles the boundary for the last cell [S1].

**Parameters:**
*   **Grid Density ($\rho$)**: The ratio of cells to objects ($M = \rho N$). Typical value is 4, determined by minimizing time to image [S1]. Other literature suggests 5–10 [Hai01, Shi02, WIK*06] or 8 [ISP07], but 4 is used here for optimal performance in the cited context [S1].
*   **Grid Resolution ($M_i$)**: Determined by the bounding box size $S_i$ and volume $V$ of the scene:
    $$M_i = S_i \sqrt{\frac{\rho N}{V}} \quad (i \in \{x, y, z\})$$
    Cells are assumed cubical [S1].

**Algorithm Steps:**
1.  **Compute Bounding Box and Resolution**: Calculate the bounding box of all objects. Determine grid dimensions $M_x, M_y, M_z$ using the formula above with $\rho=4$ [S1].
2.  **Initialize Cell Array**: Allocate array $C$ of size $M+1$ and initialize all entries to 0 [S1].
3.  **Count Object Overlaps**: Iterate over all objects $i$ from $0$ to $N-1$. For each object, determine all cells $j$ it overlaps (using bounding box or precise overlap test). For each overlapping cell $j$, increment $C[j]$ [S1]. After this pass, $C[j]$ holds the size of the object list for cell $j$.
4.  **Compute Cumulative Sums**: Compute prefix sums in $C$ to determine offsets:
    ```python
    for i from 1 to M:
        C[i] += C[i-1]
    ```
    After this, $C[i]$ points to one past the end of the object list for cell $i$. The total size of array $L$ is $C[M-1]$ (or $C[M]$ if the extension is used consistently, but the text specifies $C[M-1]$ as joint size before extension logic clarification, however, the extension ensures $C[M]$ exists for the last cell check) [S1]. *Note: The text states "The joint size of the object lists is now given by C[N-1]" which appears to be a typo for C[M-1] or C[M] depending on indexing; given C is size M+1 and indices 0..M-1 are cells, C[M-1] is the end of the last cell's list. The extension C[M] is added to handle the boundary check C[i+1] for the last cell i=M-1.* [S1].
5.  **Allocate Object List Array**: Allocate array $L$ of size equal to the total number of object references (sum of all cell list sizes) [S1].
6.  **Insert Objects (Reverse Order)**: Iterate over objects $i$ from $N-1$ down to $0$. For each object, iterate over all cells $j$ it overlaps. Decrement $C[j]$ and store the object index $i$ at $L[C[j]]$:
    ```python
    for i from N-1 down to 0:
        for each cell j overlapped by object i:
            C[j] = C[j] - 1
            L[C[j]] = i
    ```
    This reverse iteration ensures that object indices in each list are sorted by object index [S1].

**Traversal:**
To intersect objects in cell $(x, y, z)$:
1.  Compute 1D index $i = ((M_y z + y) M_x) + x$.
2.  Iterate $j$ from $C[i]$ to $C[i+1] - 1$.
3.  Intersect object $L[j]$ [S1].

**Edge Cases and Pitfalls:**
*   **Last Cell Boundary**: The size of the object list for cell $i$ is $C[i+1] - C[i]$. This is invalid for the last cell ($i=M-1$) because $C[M]$ would be out of bounds in a size-$M$ array. The solution is to extend $C$ to size $M+1$ [S1].
*   **Precision**: Using 32-bit unsigned integers for indices saves memory on 64-bit platforms compared to pointers [S1].
*   **Overlap Test**: Using bounding boxes for overlap determination results in shorter build times but longer render times (objects added to cells overlapping the box but not the object). Precise overlap tests increase build time but decrease render time [S1].

## Subtopics

### Small Grid Size Strategy
A strategy to avoid implementing mailboxing (an optimization for coherent grid traversal where objects in multiple cells are intersected only once) by using smaller grid sizes [S2, unofficial]. It reduces the likelihood of objects spanning multiple cells and reduces the number of cells to traverse [S2, unofficial]. Choose this when memory is extremely constrained (e.g., SPU local store) and branching costs for mailboxing are high [S2, unofficial]. Pitfall: Smaller grids mean more objects per cell, making frustum culling more important to avoid redundant intersection tests [S2, unofficial]. Parameter: Grid cell storage is 32 bytes per cell; maximum grid dimensions are limited to 16x16x16 to fit within 256KB local store [S2, unofficial].

## Operating characteristics
**Time Complexity:** Linear in the number of objects $N$ for both build and traversal (assuming constant average objects per cell) [S1].
**Memory Complexity:** Linear in the number of objects. Exactly one machine word per cell and one machine word per object reference [S1].
**Performance:**
*   On the 'Ulm' scene: Cell memory 8.58 KB, triangle list memory 14.30 KB, build time 0.00 s, render time 0.48 s, total memory 22.88 KB [S1].
*   On the 'Atrium' scene: Cell memory 8.51 MB, triangle list memory 6.64 MB, build time 0.08 s, render time 1.93 s, total memory 15.14 MB [S1].
*   Memory footprint is roughly three-quarters of the scene memory size [S1].
**Strengths:** Minimal memory overhead compared to linked lists (2-3 words per object reference) or dynamic arrays (3 words per cell + unused entries) [S1]. No NULL pointers or separate free-list arrays required [S1].
**Limitations:** Larger memory footprint than the Hashed Grid Method [S1]. Static structure; objects cannot be inserted or removed without rebuilding [S1].

## Background
The idea of two passes over triangles is traced to Eric Haines [Hai99]. The specific compact implementation is attributed to the authors of the source paper, though similar concepts exist in [WIK*06] and [ISP07] tracing back to Steven Parker [S1]. The method is algorithmically similar to counting sort [S1].

## Sources
[S1] Compact, Fast and Robust Grids for Ray Tracing, https://doi.org/10.1111/j.1467-8659.2008.01262.x, fetched 2026-10-24
[S2] High Definition Interactive Animated Ray Tracing on CELL Processor using Coherent Grid Traversal, https://userpages.cs.umbc.edu/olano/class/635-07-2/dchapm2.pdf, fetched 2026-10-25 (unofficial)
