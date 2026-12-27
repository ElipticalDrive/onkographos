# Span Space Tree

Also called: SST

## Overview
The Span Space Tree (SST) is a hierarchical data structure designed to manage scene complexity and accelerate isosurface extraction for large volume datasets [S1, unofficial]. It refines the interval tree concept to efficiently identify active cells intersecting a specific isovalue by mapping volume data into a 2D span-space representation [S2]. It is distinct from its siblings in the tree-based structures family by focusing on the value domain (minimum and maximum scalar values per cell) rather than purely spatial occupancy [S2].

## How it works
### Inputs and Outputs
*   **Input:** A volume dataset $V$ containing $N$ cells [S2]. Each cell $c_i$ has a scalar value range defined by its minimum $v_{\min}^i$ and maximum $v_{\max}^i$ [S2].
*   **Output:** A tree structure enabling efficient retrieval of the set of active cells $P$ that contain a target isovalue $h$ [S2].

### Data Structures
The SST is implemented using spatial data structures over the 2D span-space, primarily as an Interval Tree or a Quadtree [S2].

1.  **Interval Tree Implementation:**
    *   **Node Layout:** Each node stores:
        *   `median`: A scalar value representing the median of the endpoints of all intervals in the subtree [S2].
        *   `intervals`: A list of volume cells whose value ranges contain the `median` [S2].
        *   `left`: Pointer to the left child, containing intervals completely below the median [S2].
        *   `right`: Pointer to the right child, containing intervals completely above the median [S2].
    *   **Storage:** $O(N)$ space, where $N$ is the total number of cells [S2].

2.  **Quadtree Implementation:**
    *   **Span Space Definition:** A 2D region of size $2^l \times 2^l$, where $l$ is the number of bits used to store volume data values (values range from $0$ to $2^l - 1$) [S2].
    *   **Node Layout:**
        *   Every non-leaf node has exactly four children, partitioning the region into four equal quadrants [S2].
        *   Each node stores a point in the span-space and a pointer to a list of volume data cells mapped to that point [S2].
        *   Handles collisions where multiple cells map to the same span-space point by chaining them in the node's list [S2].

### Construction Steps
1.  **Map to Span Space:** For each volume cell $c_i$, determine its minimum value $v_{\min}^i$ and maximum value $v_{\max}^i$ [S2]. The endpoints are the minimum and maximum values of the cell, which stand for its coordinates in the span-space [S2].
2.  **Build Interval Tree:**
    *   Collect all intervals from all $N$ cells [S2].
    *   Compute the median of all endpoints (all $v_{\min}$ and $v_{\max}$ values) [S2].
    *   Assign intervals containing the median to the current node's list [S2].
    *   Recursively build the left subtree with intervals strictly below the median [S2].
    *   Recursively build the right subtree with intervals strictly above the median [S2].
    *   Construction time is $O(N \log N)$ and storage is $O(N)$ [S2].
3.  **Build Quadtree:**
    *   Define the span space grid size based on value bit-depth $l$ [S2].
    *   Map each cell's endpoints to points in the 2D grid [S2].
    *   Store a pointer to a list of volume data cells in each node for cells mapping to that point [S2].

### Query Algorithm
To find all active cells for an isovalue $h$:

1.  **Interval Tree Query:**
    *   Start at the root [S2].
    *   If $h$ equals the node's `median`, return all intervals in the node's list [S2].
    *   If $h <$ `median`, recursively search the left subtree [S2].
    *   If $h >$ `median`, recursively search the right subtree [S2].
    *   Query time is $O(\log n + p)$, where $p$ is the number of active cells [S2].

2.  **Quadtree Query:**
    *   Traverse the quadtree to the node corresponding to the span-space coordinates defined by $h$ [S2].
    *   Retrieve the list of cells stored in that node [S2].
    *   Query time depends on the density of collisions but efficiently traverses nodes corresponding to active cells [S2].

### Parameters and Edge Cases
*   **Bit Depth ($l$):** Determines the resolution of the span space in Quadtree implementations [S2].
*   **Degenerate Input:** If a cell has $v_{\min} = v_{\max}$, it represents a single point in span-space and is handled naturally by the interval tree as an interval of zero width [S2].
*   **Non-Regular Grids:** When volume dimensions are not a power of two, subregions in the octree variant have different sizes due to partitioning cell regions [S2].

## Subtopics

### [WTSP Tree](5371-wtsp-tree.md)
The WTSP (Wavelet-Based Time-Space Partitioning) tree is a hierarchical data structure for organizing multiresolution time-varying volume data, exploiting spatial and temporal locality to allow flexible spatio-temporal level-of-detail (LOD) selection. It builds on the [Span Space Tree](4379-span-space-tree.md) concept by decoupling spatial and temporal domains into a unified structure: a single octree skeleton where each node contains a binary time tree spanning the entire time sequence. Unlike 4D octrees that treat time as a fourth spatial dimension, the WTSP tree maintains visibility order and spatial locality during traversal, avoiding issues where high spatial variation masks temporal coherence. It distinguishes itself from its sibling [Time-Space Partitioning Tree](5382-time-space-partitioning-tree.md) by using wavelet compression and error-guided bucketization for distributed rendering.

### Interval Tree for Marching Cubes
An ordered tree used to store intervals of values in 1D, extending the binary search tree to efficiently search for intervals overlapping a given point or interval [S2]. It is constructed by recursively splitting intervals at their median endpoints, storing overlapping intervals at each node [S2]. Construction takes $O(n \log n)$ time with $O(n)$ storage [S2]. It maps volume cells to intervals in span-space where endpoints are the min/max values of the cell [S2]. Search takes $O(\log n + p)$ time, where $p$ is the number of active cells [S2]. It is more efficient than k-d tree for search ($O(\log n + p)$ vs $O(\sqrt{n} + p)$), but demands higher memory space [S2].

### K-D Tree for Span-Space
A k-d tree, a special case of the binary search tree, used to organize points in a k-dimensional space (specifically 2D span-space for marching cubes) to accelerate active cell queries [S2]. Volume data is mapped onto span-space before construction [S2]. Each non-leaf node represents a splitting hyperplane dividing the space [S2]. Every node stores a point in the span-space, instead of storing points only in the leaves [S2]. Construction takes $O(n \log n)$ time and $O(n)$ storage [S2]. Search for isovalue $h$ traverses only nodes corresponding to active cells, taking $O(\sqrt{n} + p)$ time [S2].

### Quadtree for Marching Cubes
A tree data structure where every non-leaf node has exactly four children, used to partition a 2D space (span-space) into four equal regions (quadrants) [S2]. Span-space size is defined as $2^l \times 2^l$, where $l$ is the number of bits used to store volume data values [S2]. Points correspond to mapped cells [S2]. Multiple cells mapping to the same span-space point are handled by storing a pointer to a list of volume data cells in each node [S2]. Queries traverse nodes corresponding to active cells [S2].

## Operating characteristics
*   **Time Complexity:** Construction is $O(N \log N)$ for both Interval Tree and K-D Tree variants [S2]. Query time is $O(\log N + P)$ for Interval Tree and $O(\sqrt{N} + P)$ for K-D Tree, where $N$ is total cells and $P$ is active cells [S2].
*   **Memory Complexity:** $O(N)$ for all variants [S2].
*   **Strengths:** Significantly reduces the number of cells visited during isosurface extraction compared to brute-force methods [S2]. The Interval Tree variant offers superior query performance ($O(\log N + P)$) compared to K-D Tree ($O(\sqrt{N} + P)$) [S2].
*   **Limitations:** Higher memory overhead compared to simple linear scans [S2]. The Interval Tree requires careful balancing during construction to maintain optimal query bounds [S2].
*   **When to Use:** Interactive visualization of large volume datasets where isosurface extraction is a bottleneck [S1, unofficial]. Particularly useful when the isovalue is known or constrained [S2].

## Background
The Span Space Tree was introduced by Livnat et al. as a refinement of the interval tree concept to manage scene complexity for larger volume data [S1, unofficial]. It builds upon the min-max hierarchy proposed by Wilhelms and Van Gelder, which used an octree to trivially ignore empty regions [S1, unofficial]. Livnat and Hansen extended this technique with view-dependent frustum culling using shearing transformations [S1, unofficial]. The SST is particularly relevant in the context of adaptive marching cubes and topologically-guided extraction techniques for data up to $512^3$ resolution and beyond [S1, unofficial].

## Sources
[S1] RAY TRACING IMPLICIT SURFACES FOR INTERACTIVE ..., https://www.sci.utah.edu/~knolla/thesis.pdf, fetched 2026-10-29 (unofficial)
[S2] Marching cubes technique for volumetric visualization accelerated with graphics processing units, https://doi.org/10.1007/s13173-012-0097-z, fetched 2026-10-26
