# Global Static Indexing for Regular Grids

Also called: Lebesgue curve indexing, 2^n tree decomposition indexing

## Overview
Global Static Indexing for Regular Grids is a storage layout and indexing scheme for rectilinear grids that minimizes disk I/O during progressive out-of-core traversal by reordering data based on a $2^n$ tree decomposition (Lebesgue curve) rather than a binary tree [S1][S2, unofficial]. It solves the problem that standard Z-order indexing groups data by geometric proximity only for a specific level of detail, whereas out-of-core visualization requires data to be grouped first by resolution level and then by geometric proximity within that level [S1][S2, unofficial]. It builds on [Morton Order Storage Layout](15686-morton-order-storage-layout.md) by transforming standard Z-order indices into a global index that prioritizes hierarchical resolution, enabling interactive slicing of very large grids (e.g., $8192^3$) with modest memory (60MB) [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A $d$-dimensional rectilinear grid of size $2^{n_1} \times \dots \times 2^{n_d}$, where each dimension size is a power of two [S2, unofficial]. The grid elements are identified by multi-dimensional coordinates $(i_1, \dots, i_d)$ [S1].
*   **Output:** A linear global index $I'(s) \in \{0, \dots, N-1\}$ for each element $s$, where $N$ is the total number of elements. This index determines the position of the element in the storage layout [S1][S2, unofficial].

**Data Structures:**
*   **Hierarchy $H$:** A sequence of $k$ levels of resolution $H = \{S_0, S_1, \dots, S_{k-1}\}$ such that $S_0 \subset S_1 \subset \dots \subset S_{k-1} = S$, where $S_i$ is coarser than $S_j$ if $i < j$ [S1][S2, unofficial].
*   **Derived Sets $H'$:** A partitioning of $S$ defined by $S'_i = S_i \setminus S_{i-1}$ for $i=0, \dots, k-1$, with $S_{-1} = \emptyset$ [S1][S2, unofficial].
*   **Constants $C_i$:** Precomputed start indices for each level. $C_i = \sum_{j=0}^{i-1} c_j$, where $c_j = |S'_j|$ is the number of elements in derived set $S'_j$ [S1][S2, unofficial]. In the $2^n$ tree implementation, $C_i = 2^{l(i-1)}$ for $i>0$ and $C_0=0$, where $l$ is the number of bits shifted per level (e.g., $l=d$) [S1].
*   **Block Size:** Typically 4KB or 64KB for disk I/O blocking [S1][S2, unofficial].

**Algorithm Steps:**
1.  **Preprocessing (Offline):** Compute the constants $C_i$ for all levels $i=0, \dots, k-1$ [S1][S2, unofficial].
2.  **Runtime Indexing for Element $s$:**
    *   **Step 1: Determine Level.** Given spatial coordinate $s$, determine its resolution level $i$ such that $s \in S'_i$ [S1].
    *   **Step 2: Compute Standard Z-Order Index.** Calculate the standard Z-order (Morton) index $j = I(s)$ for $s$ by interleaving the bits of its coordinates $(i_1, \dots, i_d)$ [S1]. If coordinate $i_m$ has bits $b^m_1 \dots b^m_h$, the index $j$ is the bit-string $b^1_1 b^2_1 \dots b^d_1 b^1_2 b^2_2 \dots b^d_2 \dots b^1_h b^2_h \dots b^d_h$ [S1].
    *   **Step 3: Compute Local Index.** Calculate the local cardinality $I''_i(s)$ for $s$ within level $i$ [S1]. For a shift of $l$ bits per level, the local index is computed as:
        $$ I''_i(j) = \frac{j}{2^{li}} - \frac{j}{2^{l(i+1)}} - 1 $$
        where $j$ is the standard Z-order index of $s$ [S1].
    *   **Step 4: Compute Global Index.** The final global index is:
        $$ I'(s) = C_i + I''_i(s) $$
        This can be optimized using bit manipulations. The term $C_i + I''_i(s)$ is computed by shifting $j$ right and adding the complement of its high bits, leveraging the relationship between $C_i$ and the bit structure of $j$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_global_index(coordinates, level_shift_bits):
    """
    Computes the global static index for a point in a regular grid.
    
    Args:
        coordinates: Tuple of integers (i_1, ..., i_d) representing the grid position.
        level_shift_bits: Number of bits per level in the hierarchy (e.g., d for full resolution levels).
        
    Returns:
        The global linear index I'(s).
    """
    d = len(coordinates)
    
    # Step 1: Compute standard Z-order index j by interleaving bits of coordinates
    max_bits = max(c.bit_length() for c in coordinates) if any(coordinates) else 1
    j = 0
    for bit in range(max_bits):
        for dim in range(d):
            if (coordinates[dim] >> bit) & 1:
                j |= (1 << (bit * d + dim))
                
    # Step 2: Determine the resolution level i.
    # In a 2^n tree, the level i corresponds to the depth where the element first appears.
    # For a uniform grid, this is determined by the most significant bits of the Z-order index.
    if j == 0:
        i = 0
    else:
        msb = j.bit_length() - 1
        i = (msb // level_shift_bits) + 1
        
    # Step 3: Compute precomputed constant C_i
    # C_i = 2^(level_shift_bits * (i - 1)) for i > 0, C_0 = 0
    if i == 0:
        C_i = 0
    else:
        C_i = 1 << (level_shift_bits * (i - 1))
        
    # Step 4: Compute local index I''_i(j)
    # I''_i(j) = j / 2^(l*i) - j / 2^(l*(i+1)) - 1
    shift1 = level_shift_bits * i
    shift2 = level_shift_bits * (i + 1)
    
    # Handle shifts larger than integer width by capping at bit_length
    if shift1 >= j.bit_length():
        term1 = 0
    else:
        term1 = j >> shift1
        
    if shift2 >= j.bit_length():
        term2 = 0
    else:
        term2 = j >> shift2
        
    I_double_prime = term1 - term2 - 1
    
    # Step 5: Global Index
    I_prime = C_i + I_double_prime
    
    return I_prime
```

**Edge Cases and Pitfalls:**
*   **Precision:** The index calculation involves bit shifts and subtractions. Ensure integer types are large enough to hold the global index (e.g., 64-bit for $8192^3$ grids) [G].
*   **Boundaries:** The grid size must be a power of two in each dimension for the standard bit-interleaving and level determination to work directly [S2, unofficial].
*   **Degenerate Input:** If the grid size is not a power of two, the hierarchy definition $S_i$ becomes complex [G].
*   **Memory Complexity:** The scheme requires minimal memory for the index structure itself, as the layout is static and computed on the fly [G].

## Subtopics

### [Z-order Index Remapping for Binary Tree Hierarchy](23690-z-order-index-remapping-for-binary-tree-hierarchy.md)
Z-order Index Remapping for Binary Tree Hierarchy is a static indexing scheme that transforms standard Z-order (Lebesgue) indices into a new global index to enable efficient hierarchical out-of-core traversal of $n$-dimensional regular grids. It solves the problem that standard Z-order indexing groups data by geometric proximity only for a specific level of detail, whereas out-of-core visualization requires data to be grouped first by resolution level and then by geometric proximity within that level.

### [Hierarchical Out-of-Core Indexing for Orthogonal Slicing](23692-hierarchical-out-of-core-indexing-for-orthogonal-slicing.md)
This method provides a theoretical analysis and storage layout strategy for minimizing disk I/O during orthogonal slicing of large 3D rectilinear grids in out-of-core environments. It addresses the performance degradation of standard block-wise decomposition at coarse resolutions by using a hierarchical Z-order (Morton) encoding. Unlike standard blocking, which degrades to $O(t)$ block loads at high subsampling, this scheme maintains a worst-case complexity of $O(\frac{t}{\sqrt[3]{b^2}})$ regardless of slicing direction or subsampling rate. It builds on [Global Static Indexing for Regular Grids](21466-global-static-indexing-for-regular-grids.md) by applying hierarchical decomposition principles to optimize progressive traversal.

## Operating characteristics
*   **Time Complexity:** Index computation is $O(1)$ per element after preprocessing, dominated by bit manipulations [S1][S2, unofficial].
*   **Memory Complexity:** The scheme requires minimal memory for the index structure itself, as the layout is static and computed on the fly. The memory usage is dominated by the cache size required for the slicing algorithm. 20MB for $2048^3$ and 60MB for $8192^3$ grids [S1].
*   **Measured Performance:** On a Linux laptop (500Mhz Pentium III, 20MB cache), progressive slicing of a $2048^3$ grid achieved real-time interaction rates [S1]. On an SGI Onyx2 (300Mhz R12000, 60MB RAM, 4 threads), progressive slicing of an $8192^3$ grid maintained real-time interaction rates [S1]. The 3-bit hierarchical Z-order scheme is twice as fast as the 1-bit hierarchical Z-order scheme and orders of magnitude faster than standard row-major array storage or brick decomposition schemes [S1].
*   **Scaling:** Performance scales well with input grid size but declines with output texture size due to cache trashing. For high-resolution outputs (e.g., $2048^2$), a larger memory cache or parallelization (tiling) is required [S1].
*   **Strengths:** Independent of out-of-core blocking factor; no data replication; simple bit-string manipulation for index conversion; good geometric locality within levels [S1][S2, unofficial].
*   **Limitations:** Performance degradation with high output resolution; requires power-of-two grid dimensions for optimal performance [S1][S2, unofficial].

## Background
The method was introduced by Valerio Pascucci and Randall J. Frank at Lawrence Livermore National Laboratory [S1]. It was developed to address the challenges of real-time processing of very large volumetric meshes that do not fit in main memory [S1]. The scheme improves upon previous approaches [25] by using a conceptual $2^n$ tree decomposition instead of a binary tree, allowing for better geometric locality and simpler bit-string manipulation [S1]. It is used for progressive visualization algorithms, specifically for the progressive computation of planar slices with general orientation [S1][S2, unofficial].

## Sources
[S1] Global Static Indexing for Real-Time Exploration of Very Large Regular Grids, https://digital.library.unt.edu/ark:/67531/metadc1413346/?q=ray-grid traversal, fetched 2026-10-28
[S2] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://digital.library.unt.edu/ark:/67531/metadc724429/?q=out-of-core volume rendering, fetched 2026-10-28 (unofficial)
