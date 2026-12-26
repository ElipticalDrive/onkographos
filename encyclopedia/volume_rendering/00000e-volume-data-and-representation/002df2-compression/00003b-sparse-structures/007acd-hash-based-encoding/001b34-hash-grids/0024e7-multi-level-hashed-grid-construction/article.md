# Multi-Level Hashed Grid Construction

Also called: Grid Encoding (Hash Grid), Hashed Grid with Macrocells, Multi-Level Hashed Grid, Multi-level Hash Tables, Multi-level hashed grid implementation, Row Displacement Compressed Grid, SAH Grid Building

## Overview
Multi-Level Hashed Grid Construction is an acceleration structure for volume rendering and ray tracing that combines the memory efficiency of row displacement compressed hash grids with the traversal speed of multi-level macrocells [S1, S2, unofficial]. It solves the problem of high memory consumption in classic multi-level array grids and the poor render performance of one-level hashed grids on large, sparse scanned scenes [S1, S2, unofficial]. It sets itself apart from [Hash Grids](936-hash-grids.md) by adding a macrocell hierarchy to skip empty regions [S1, S2, unofficial], and from [Multi-Grid Merging](7905-multi-grid-merging.md) by focusing on single-grid construction rather than combining multiple grids [G].

## How it works
**Inputs:** A set of $N_I$ scene primitives (e.g., triangles) with bounding boxes; a grid density parameter $\rho$; a macrocell downscaling factor $D_{macro}$ (empirically 6) [S1, S2, unofficial].
**Outputs:** A hash table $H$, an item list $L$, an offset array $O$, and a multi-level macrocell bit array $M$ [S1, S2, unofficial].

**Data Structures:**
*   **Offset Array $O$:** Stores the starting index in $H$ for each row $(y, z)$ [S1, unofficial]. Size depends on grid dimensions $M_x, M_y, M_z$ [S1, unofficial].
*   **Hash Table $H$:** Array of machine words (integers) [S1, unofficial]. Initially stores item counts per cell; after prefix sum, stores the starting index of the item list in $L$ for each cell [S1, unofficial]. Size $N_H$ [S1, unofficial].
*   **Item List $L$:** Linear array of primitive indices [S1, unofficial]. Size $H[N_H - 1]$ [S1, unofficial]. Items for each cell are stored contiguously [S1, unofficial].
*   **Macrocell Bit Array $M$:** A 3D bit array indicating if a coarse region is empty [S1, unofficial].

**Steps:**

1.  **Grid Dimensioning:** Determine grid dimensions $M_x, M_y, M_z$ using Heuristic 1 with a high density parameter $\rho$ (e.g., 32) to ensure small cell size and reduced ray-triangle intersections [S1, S2, unofficial].

2.  **Row Displacement Compression (Offset Calculation):**
    *   Initialize a temporary bit array $b_H$ with size double the number of non-empty cells, initialized to zero [S2, unofficial].
    *   For each grid row $(y, z)$, compute the base offset $o(y, z)$:
        $$o(y, z) = (M_y \times z) + y$$
        Store this in $O[o(y, z)]$ [S1, S2, unofficial].
    *   Find the smallest valid offset for each row starting from the last computed offset. If the bits in the current offset collide with bits in $b_H$, increment the offset and test again [S2, unofficial].
    *   Allocate $H$ with size $N_H$ equal to the position of the last non-empty bit in $b_H$ plus one. Initialize $H$ to zero [S1, S2, unofficial].

3.  **Item Counting:**
    *   For each item $i$ whose bounding box intersects a cell $j = (x, y, z)$, compute the hash index:
        $$h(x, y, z) = O[(M_y \times z) + y] + x$$
    *   Increment $H[h(x, y, z)]$ by one [S1, S2, unofficial]. Note: The hash function is valid because only non-empty cells (determined in step 2) are accessed [S2, unofficial].

4.  **Prefix Sum:**
    *   Compute prefix sums on $H$ to determine the starting index for each cell's item list in $L$:
        ```python
        for i in range(1, N_H + 1):
            H[i] += H[i-1]
        ```
    *   The total number of items is stored in $H[N_H - 1]$ [S1, S2, unofficial].

5.  **Item List Construction:**
    *   Allocate linear item list $L$ with size $H[N_H - 1]$ [S1, S2, unofficial].
    *   Insert items into $L$ in reverse order ($i$ from $N_I - 1$ down to 0) to maintain sorted indices:
        ```python
        for i in range(N_I - 1, -1, -1):
            # Iterate over cells j intersected by object i [G]
            for j in intersected_cells(i):
                H[j] -= 1
                L[H[j]] = i
        ```
    *   After this, $H[i]$ indexes into the first item of its item list in $L$ [S1, S2, unofficial].

6.  **Macrocell Construction:**
    *   Overlay a coarser grid over the finely divided grid to skip empty cells during traversal [S1, S2, unofficial].
    *   Create a 3D bitmap $D$ representing the occupancy of the fine grid [S2, unofficial].
    *   Downscale $D$ by a factor of $D_{macro}$ (empirically 6) on each extent using a 3D bitmap scaling operation to generate the macrocell bit arrays for each level [S1, S2, unofficial].
    *   There is no recursion during construction [S2, unofficial].

**Parameters:**
*   $\rho$ (Grid density): Empirically chosen as 32 for the Buddha scene to balance render time and build time [S1, S2, unofficial].
*   $D_{macro}$ (Macrocell downscaling factor): 6 per extent [S1, S2, unofficial].

**Edge Cases and Pitfalls:**
*   Non-compressed multi-level array grids may exhaust system memory for large scenes (e.g., Lucy scene), whereas hashed grids have roughly one order of magnitude lower memory footprint [S1, S2, unofficial].
*   For small non-uniform density scenes (e.g., Office, Conference), classic adaptive multi-level array grid schemes may perform better than multi-level hashed grids [S1, S2, unofficial].

## Subtopics

### Multigrid Volume Compression Header Generation
Algorithm to generate compression headers for a multigrid volume representation [S6, unofficial]. It determines the dominant label and constant subregion status for each node in the hierarchy by analyzing child elements [S6, unofficial]. It initializes a constant flag to true, iterates through 8 child elements (skipping those with label 0xFFFFFFFF), counts label occurrences to find the max_label, and updates the constant flag only if all children share the same label and are constant [S6, unofficial].

### Mixed 3D-2D Structured Binary Hash Grid
A hash grid structure combining 3D and 2D embeddings with varying resolutions and feature dimensions for efficient context modeling in 3DGS compression [S7]. The 3D grid has 12 levels (resolutions 16 to 512, max table size $2^{13}$, feature dimension $D_h=4$), and the 2D grid has 4 levels (resolutions 128 to 1024, max table size $2^{15}$, feature dimension $D_h=4$) [S7].

### Covering Grids
Three-dimensional arrays of data filling arbitrary rectangular prisms, created to address challenges with multi-resolution data (e.g., for Fast Fourier Transforms) [S8]. Standard creation involves selecting intersecting grids, iterating from coarsest to finest, and depositing cells into the covering grid [S8]. Smoothed creation adds trilinear interpolation between levels [S8]. Pitfall: Coarse cells are duplicated across all intersecting cells, leading to resolution artifacts [S8].

### Dynamic Tubular Grid
A compressed representation that generalizes compressed-row-storage and RLE to 3D [S9, unofficial]. Pitfall: Incurs significant re-structuring costs when topology is dynamic and requires frequent updates [S9, unofficial].

## Operating characteristics
**Time Complexity:** Linear in the number of scene items $N_I$, except for hash function computation which has a worst-case time complexity of $O(M^{4/3})$, where $M$ is the number of cells in the grid [S1, S2, unofficial].
**Memory Complexity:** Roughly one order of magnitude lower than regular, non-compressed grids [S1, S2, unofficial]. Slightly higher than one-level hashed grids due to macrocell storage [S1, S2, unofficial].
**Measured Performance:** On the Thai Statue scene (1024x1024), multi-level hashed grid render time is 0.94s vs 1.60s for one-level hashed grid, a 52% improvement over the Lagae and Dutre (2008) baseline [S2, unofficial]. Build time is 3.91s [S2, unofficial].
**Scaling:** Build time is short and roughly linear with the number of triangles [S1, unofficial].
**Strengths:** Good render time performance for large scanned scenes with many empty cells; low memory footprint; fast build time suitable for dynamic scenes [S1, S2, unofficial].
**Limitations:** For small non-uniform density scenes, classic adaptive multi-level array grid schemes perform better [S1, S2, unofficial]. Storage cost increases as video length increases in dynamic applications [S5].

## Background
Originated from the need for interactive ray tracing of large scanned models, combining row displacement compression (Lagae and Dutre, 2008) with multi-level macrocells (Wald et al., 2006) [S1, S2, unofficial]. It addresses the memory exhaustion of non-compressed multi-level grids and the slower render times of one-level hashed grids [S1, S2, unofficial].

## Sources
[S1] SCITEPRESS - SCIENCE AND TECHNOLOGY PUBLICATIONS, https://www.scitepress.org/PublishedPapers/2010/28153/, fetched 2026-10-24 (unofficial)
[S2] PDF Multi-level Grid Strategies for Ray Tracing, https://pdfs.semanticscholar.org/f922/40132d0d7340ff97ac4074b0a6906fb44c44.pdf, fetched 2026-10-25 (unofficial)
[S3] Grids in Ray Tracing: A Comprehensive Survey, https://www.scribd.com/document/349616186/GG-400, fetched 2026-10-25 (unofficial)
[S4] Linyou/taichi-ngp-renderer, https://github.com/Linyou/taichi-ngp-renderer, fetched 2026-10-27 (unofficial)
[S5] Representing Volumetric Videos as Dynamic MLP Maps, https://arxiv.org/abs/2304.06717, fetched 2026-10-29
[S6] max-pio/compressed-segmentation-volumes, https://github.com/max-pio/compressed-segmentation-volumes, fetched 2026-10-26 (unofficial)
[S7] HAC++: Towards 100X Compression of 3D Gaussian Splatting, https://doi.org/10.1109/tpami.2025.3594066, fetched 2026-10-28
[S8] YT: A Multi-Code Analysis Toolkit for Astrophysical Simulation Data, https://digital.library.unt.edu/ark:/67531/metadc834104/?q=fluid simulation volume rendering, fetched 2026-10-28
[S9] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
