# Global Static Indexing for Regular Grids

Also called: Lebesgue curve indexing, 2^n tree decomposition indexing

## Overview
Global Static Indexing is a storage layout and indexing scheme for rectilinear grids that minimizes disk I/O during progressive traversal by reordering data based on a $2^n$ tree decomposition (Lebesgue curve) instead of a binary tree [S1]. It enables out-of-core visualization of very large grids (e.g., $8192^3$) with modest memory (60MB) by combining interleaved storage of hierarchy levels while maintaining geometric proximity within each resolution level [S1]. Unlike standard row-major or brick decomposition schemes, it is twice as fast as 1-bit hierarchical Z-ordering and orders of magnitude faster than standard arrays, with no data replication [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A $d$-dimensional rectilinear grid of size $N^d$ (typically $N=2^L$), where each element $s$ has spatial coordinates $(i_1, \dots, i_d)$ [S1].
*   **Output:** A 1D linear index $I'(s)$ mapping each element to a position in a flat array optimized for progressive coarse-to-fine traversal [S1].

**Data Structures:**
*   **Hierarchy Levels:** A hierarchy $H = \{S_0, S_1, \dots, S_{k-1}\}$ where $S_0 \subset S_1 \subset \dots \subset S_{k-1} = S$. $S_i$ represents the set of elements at resolution level $i$ [S1].
*   **Derived Sets:** The grid is partitioned into derived sets $S'_i = S_i \setminus S_{i-1}$ (with $S_{-1} = \emptyset$). $S'_i$ contains only the *new* elements introduced at level $i$ [S1].
*   **Constants:** Precomputed constants $C_i$ for each level $i$, representing the cumulative count of elements in all coarser levels ($0 \dots i-1$) [S1].
*   **Block Size:** Data is typically read in blocks of 64KB [S1].

**Formulas:**
1.  **Z-Order Index ($I(s)$):** For an element $s$ with coordinates $(i_1, \dots, i_d)$, let each coordinate $i_j$ have $h$ bits $b^j_1 \dots b^j_h$. The standard Z-order index $I(s)$ is formed by interleaving these bits:
    $$ I(s) = b^1_1 b^2_1 \dots b^d_1 b^1_2 b^2_2 \dots b^d_2 \dots b^1_h b^2_h \dots b^d_h $$
    [S1]
2.  **Level Constant ($C_i$):** For level $i > 0$, the starting index is:
    $$ C_i = 2^{l(i-1)} $$
    where $l$ is the number of bits per dimension per block. $C_0 = 0$ [S1].
3.  **Local Index ($I''_i(s)$):** For an element $s$ with standard Z-order index $j$ belonging to derived set $S'_i$:
    $$ I''_i(j) = \lfloor j / 2^{li} \rfloor - \lfloor j / 2^{l(i+1)} \rfloor - 1 $$
    [S1]
4.  **Global Index ($I'(s)$):**
    $$ I'(s) = C_i + I''_i(s) $$
    [S1]

**Parameters:**
*   **$l$ (bits per level):** The number of bits per dimension per block; the scheme supports variants like the 3-bit hierarchical Z-order [S1].
*   **$k$ (levels):** The total number of resolution levels in the hierarchy [S1].
*   **Compression:** Data is compressed using zlib before storage [S1].

**Numbered Steps:**

1.  **Preprocessing (Offline):**
    1.  Determine the hierarchy levels $S_i$ for the grid [S1].
    2.  Compute the derived sets $S'_i = S_i \setminus S_{i-1}$ [S1].
    3.  Calculate the number of elements $c_i = |S'_i|$ for each level [S1].
    4.  Compute the constants $C_i = \sum_{j=0}^{i-1} c_j$. For the specific $2^n$ tree decomposition with block size $2^l$, $C_i = 2^{l(i-1)}$ for $i>0$ and $C_0=0$ [S1].

2.  **Runtime Indexing (Per Element):**
    1.  **Determine Level:** Given spatial coordinate $s$, determine its resolution level $i$ such that $s \in S'_i$ [S1].
    2.  **Compute Standard Z-Index:** Calculate the standard Z-order index $j = I(s)$ by interleaving the bits of the coordinates of $s$ [S1].
    3.  **Compute Local Index:** Calculate $I''_i(j) = \lfloor j / 2^{li} \rfloor - \lfloor j / 2^{l(i+1)} \rfloor - 1$ [S1].
    4.  **Compute Global Index:** Return $I'(s) = C_i + I''_i(j)$ [S1].

**Optimization (Bit Manipulation):**
The final index $I'(s)$ can be computed directly from $j$ using bit shifts and additions to avoid explicit division:
$$ I'(s) = \text{shift\_right}(j, l \cdot i) + \text{complement\_bits}(\text{shift\_right}(j, l \cdot (i+1)), l \cdot (k - i - 1)) $$
This leverages the fact that $C_i - \lfloor j / 2^{l(i+1)} \rfloor - 1$ corresponds to complementing the rightmost $l(k - i - 1)$ bits of $\lfloor j / 2^{l(i+1)} \rfloor$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def z_order_index(coordinates):
    """Computes the standard Z-order (Morton) index by interleaving bits."""
    d = len(coordinates)
    max_val = max(coordinates) if coordinates else 0
    h = max_val.bit_length() if max_val > 0 else 1
    index = 0
    for bit_pos in range(h):
        for dim in range(d):
            bit = (coordinates[dim] >> bit_pos) & 1
            index |= (bit << (bit_pos * d))
    return index

def compute_global_index(coordinates, level_bits, level_i, total_levels):
    """
    Computes the global static index for a grid element.
    
    Args:
        coordinates: Tuple of integers (i1, i2, ..., id) representing the element's position.
        level_bits: Number of bits per dimension per hierarchy level (l).
        level_i: Resolution level i such that s ∈ S'_i (provided by traversal logic).
        total_levels: Total number of hierarchy levels (k), used for bit-complement optimization.
    
    Returns:
        The global linear index I'(s).
    """
    j = z_order_index(coordinates)
    
    # Compute C_i
    if level_i == 0:
        C_i = 0
    else:
        C_i = 1 << (level_bits * (level_i - 1))
        
    # Compute local index I''_i(j)
    term1 = j >> (level_bits * level_i)
    term2 = j >> (level_bits * (level_i + 1))
    I_double_prime = term1 - term2 - 1
    
    # Compute global index I'(s)
    return C_i + I_double_prime
```

**Edge Cases and Pitfalls:**
*   **Level Determination:** The algorithm requires knowing the resolution level $i$ for each element $s$, which is typically provided by the progressive traversal logic [S1].
*   **Precision:** The bit manipulation optimization relies on correct bit widths; ensure integer types are large enough to hold the index (e.g., 64-bit integers for $8192^3$ grids) [G].
*   **Boundary Conditions:** $C_0 = 0$, and the formula for $C_i$ applies for $i > 0$ [S1].
*   **Scaling with Output Texture:** Performance declines as output resolution increases (e.g., $512^2$ to $2048^2$) due to cache trashing, requiring a larger memory cache or parallelization strategies like tiling [S1].

## Subtopics

### [Z-order Index Remapping for Binary Tree Hierarchy](23690-z-order-index-remapping-for-binary-tree-hierarchy.md)
A method to map a Z-order (Lebesgue) 1D index to a hierarchical out-of-core binary tree index, allowing efficient traversal of rectilinear grids by determining the element's level and local index within that level. It builds on [Global Static Indexing for Regular Grids](21466-global-static-indexing-for-regular-grids.md) by providing the specific indexing logic required to traverse the binary tree hierarchy associated with the Z-order storage layout, enabling out-of-core visualization where data is accessed based on resolution levels.

### [Hierarchical Out-of-Core Indexing for Orthogonal Slicing](23692-hierarchical-out-of-core-indexing-for-orthogonal-slicing.md)
This method defines a data layout and indexing scheme for 3D rectilinear grids that minimizes disk I/O during orthogonal slicing, particularly at coarse resolutions or in progressive rendering scenarios. It solves the problem where standard blocking schemes suffer from severe performance degradation when subsampling, as entire large blocks must be loaded even if only a fraction is used. Unlike standard $h \times h \times h$ blocking, which degrades to $O(t)$ block transfers at coarse subsampling, this hierarchical scheme maintains a worst-case complexity of $O(\frac{t}{\sqrt[3]{b^2}})$ regardless of the subsampling rate or slicing direction. It builds on [Global Static Indexing for Regular Grids](21466-global-static-indexing-for-regular-grids.md) by applying a specific hierarchical decomposition (oct-tree or binary tree) to the storage layout to ensure that block coverage scales efficiently with resolution.

## Operating characteristics
*   **Time Complexity:** Index computation is $O(1)$ per element after preprocessing, dominated by bit operations. Preprocessing is $O(N)$ to compute constants [S1].
*   **Memory Complexity:** Minimal overhead. Only constants $C_i$ are stored. No data replication [S1].
*   **Performance:**
    *   On a Linux laptop (500Mhz Pentium III, 20MB cache), progressive slicing of a $2048 \times 2048 \times 1920$ grid achieved real-time interaction rates using only 20MB of cache memory [S1].
    *   On an SGI Onyx2 (300Mhz R12000, 60MB RAM, 4 threads), progressive slicing of an $8192^3$ grid (0.5 tera-nodes) maintained real-time interaction rates [S1].
    *   The 3-bit hierarchical Z-order scheme is twice as fast as the 1-bit hierarchical Z-order scheme and orders of magnitude faster than standard row-major array storage or brick decomposition schemes [S1].
*   **Strengths:**
    *   Minimizes disk I/O during progressive traversal [S1].
    *   Independent of the out-of-core blocking factor (e.g., 64KB blocks) [S1].
    *   Simple bit-string manipulation for index conversion, suitable for hardware implementation [S1].
    *   No data replication, avoiding performance degradation with dynamic modifications [S1].
*   **Limitations:**
    *   Performance degrades with high-resolution output textures due to cache trashing [S1].
    *   Requires preprocessing to compute constants [S1].

## Background
*   **Origin:** Introduced by Valerio Pascucci and Randall J. Frank at Lawrence Livermore National Laboratory [S1].
*   **Paper:** "Global Static Indexing for Real-Time Exploration of Very Large Regular Grids" [S1].
*   **History:** Improves upon the approach in [25] (1-bit hierarchical Z-order) by using a conceptual $2^n$ tree decomposition instead of a binary tree, allowing for better geometric locality and simpler bit-string manipulation [S1].
*   **Usage:** Used for progressive visualization algorithms, specifically progressive computation of planar slices with general orientation, supporting both parallel and rotated slice sequences [S1].

## Sources
[S1] Global Static Indexing for Real-Time Exploration of Very Large Regular Grids, https://digital.library.unt.edu/ark:/67531/metadc1413346/?q=ray-grid traversal, fetched 2026-10-28
[S2] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://digital.library.unt.edu/ark:/67531/metadc724429/?q=out-of-core volume rendering, fetched 2026-10-28 (unofficial)
