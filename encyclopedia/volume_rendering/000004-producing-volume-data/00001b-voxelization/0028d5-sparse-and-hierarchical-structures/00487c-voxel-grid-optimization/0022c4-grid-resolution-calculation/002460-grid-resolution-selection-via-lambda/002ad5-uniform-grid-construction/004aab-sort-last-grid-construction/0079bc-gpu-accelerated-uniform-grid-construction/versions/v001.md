# GPU-Accelerated Uniform Grid Construction

Also called: PUC, Parallel Uniform Grid Construction

## Overview
A data-parallel algorithm for rapidly rebuilding Uniform Grids on GPUs for dynamic scenes [S1, unofficial]. It solves the problem of concurrent memory writes and buffer overlaps by computing buffer sizes beforehand, avoiding serialization [S1, unofficial]. It trades off ray-traversal performance for faster structure rebuild times compared to hierarchical structures like BVH or kd-trees [S1, unofficial].

## How it works
**Inputs:** Scene primitives, scene bounding box, grid resolution parameters.
**Outputs:** Grid data (contiguous primitive lists) and an index array mapping cell IDs to list start positions.

**Data Structures:**
1.  **Grid Data:** A contiguous array of `(cell ID, primitive ID)` pairs.
2.  **Index Array:** An array where `Index[cell_id]` stores the starting offset in the Grid Data array for that cell's primitive list.

**Steps:**
1.  **Pass 1 (Compute Overlaps):** Each thread, assigned to a single primitive, computes all grid cells that the primitive overlaps. The thread writes these overlaps as contiguous `(cell ID, primitive ID)` pairs into a temporary buffer. This results in pairs sorted by primitive ID, avoiding concurrent writes to the same memory location [S1, unofficial].
2.  **Pass 2 (Sort):** Perform a key-value sort on the temporary buffer. The key is the `cell ID`, and the value is the `primitive ID`. This reorders the pairs so that all pairs with the same `cell ID` are contiguous [S1, unofficial].
3.  **Pass 3 (Count Buffer Sizes):** Each thread (primitive) counts the number of cells it overlaps. This count represents the size of the buffer (number of entries) for each cell.
4.  **Pass 4 (Compute Indices):** Perform a parallel-prefix-sum (scan) operation on the buffer sizes computed in Pass 3. The result generates the start indices for each cell's buffer in the final Grid Data array. `Index[cell_id]` is the sum of sizes of all preceding cells [S1, unofficial].
5.  **Pass 5 (Write Final Data):** Using the computed indices, write the sorted `(cell ID, primitive ID)` pairs from Pass 2 into the final Grid Data array at the correct offsets. This step may require a second sort or a scatter operation depending on implementation details, but the core logic relies on the pre-computed indices to avoid overlap [S1, unofficial].

**Grid Resolution Formula:**
The grid resolution is determined by [S1, unofficial]:

$$N_x = d_x \sqrt[3]{\frac{kP}{V}}$$
$$N_y = d_y \sqrt[3]{\frac{kP}{V}}$$
$$N_z = d_z \sqrt[3]{\frac{kP}{V}}$$

Where:
*   $N_x, N_y, N_z$: Number of grid cells in each dimension.
*   $P$: Total number of primitives in the scene.
*   $V$: Total volume of the grid.
*   $d_x, d_y, d_z$: Components of the diagonal of the grid bounding box.
*   $k$: User-defined constant to determine grid density (sparse or dense) [S1, unofficial].

**Parameters:**
*   $k$: User-defined constant. Typical values are not specified in the sources [S1, unofficial].

**Pitfalls:**
*   **Concurrent Writes:** If multiple threads write to the same memory position, performance degrades due to serialization. Avoided by writing to separate positions initially (sorted by primitive ID) [S1, unofficial].
*   **Buffer Overlap:** Consecutive buffers must not overlap. Avoided by computing all buffer sizes beforehand via a scan operation, reserving sufficient memory space for each buffer [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Dominated by the sorting and scan operations, which are $O(N \log N)$ or $O(N)$ depending on the specific GPU primitives used, where $N$ is the number of cell-primitive pairs.
*   **Memory Complexity:** Requires storage for the grid data (proportional to the number of overlaps) and the index array (proportional to the number of cells) [S1, unofficial].
*   **Strengths:** Scalable with scene size; achieves faster rebuild times than state-of-the-art CPU implementations and hierarchical structures for dynamic scenes [S1, unofficial].
*   **Limitations:** Ray-traversal performance is lower than hierarchical structures like BVH or kd-trees due to the simpler uniform grid structure [S1, unofficial].
*   **When to use:** Dynamic scenes requiring frequent grid rebuilds; interactive visualization with shadows and reflections [S1, unofficial].
*   **When not to use:** Static scenes where complex construction overhead of hierarchical structures is amortized; scenes where ray-traversal speed is more critical than rebuild speed [S1, unofficial].

## Background
Originated by Paulo Ivson, Leonardo Duarte, and Waldemar Celes from PUC-Rio [S1, unofficial]. The paper "GPU-Accelerated Uniform Grid Construction for Ray Tracing Dynamic Scenes" was published as a technical report in 2009 [S1, unofficial]. It addresses the need for efficient acceleration structure rebuilding in dynamic scenes on GPUs, contrasting with hierarchical approaches that are efficient for traversal but complex to construct [S1, unofficial].

## Sources
[S1] GPU-Accelerated Uniform Grid Construction for Ray ..., https://bib-di.inf.puc-rio.br/ftp/pub/docs/techreports/09_14_ivson.pdf, fetched 2026-10-25 (unofficial)
