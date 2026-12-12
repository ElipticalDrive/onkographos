# Z-order Index Remapping for Binary Tree Hierarchy

Also called: 1-bit shift remapping, 2D/3D Z-order interleaving, Binary Tree Index Remapping (Z-order), Hierarchical Out-of-Core Indexing via Z-order Transformation, Hierarchical Z-order Indexing, Lebesgue space filling curve indexing, Multi-Resolution Indexing

## Overview
Z-order Index Remapping for Binary Tree Hierarchy is a static indexing scheme that transforms standard Z-order (Lebesgue) indices into a new global index to enable efficient hierarchical out-of-core traversal of $n$-dimensional regular grids [S1, S2, unofficial]. It solves the problem that standard Z-order indexing groups data by geometric proximity only for a specific level of detail, whereas out-of-core visualization requires data to be grouped first by resolution level and then by geometric proximity within that level [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A Z-order index $j$ (1D integer) representing an element in a $d$-dimensional grid, and the total number of hierarchy levels $k$ [S1, S2, unofficial].
- Output: A hierarchical global index $I'(s)$ that places the element in the correct position for level-by-level traversal [S1, S2, unofficial].

**Data Structures:**
- The hierarchy $\mathcal{H}$ is a sequence of sets $S_0, S_1, \dots, S_{k-1}$ such that $S_0 \subset S_1 \subset \dots \subset S_{k-1} = S$, where $S_i$ is coarser than $S_j$ if $i < j$ [S1, unofficial].
- Derived sets $S'_i = S_i \setminus S_{i-1}$ (with $S_{-1} = \emptyset$) form a partition of $S$ [S1, unofficial].
- Constants $C_i$ store the cumulative count of elements in levels coarser than $i$ [S1, unofficial].

**Formulas:**
1.  **Level Determination:** For an element with Z-order index $j$ in a binary hierarchy with $k$ levels, the resolution level $i$ is determined by the number of trailing zeros $h$ in the binary representation of $j$:
    $$ i = k - h $$
    [S1, S2, unofficial]

2.  **Level Constant ($C_i$):** The number of elements in levels coarser than $i$ is:
    $$ C_i = 2^{i-1} \quad \text{for } i > 0, \quad C_0 = 0 $$
    [S1, S2, unofficial]

3.  **Local Index ($I''_i$):** The local index of the element within level $i$ is calculated as:
    $$ I''_i(j) = \left\lfloor \frac{j}{2^{i+1}} \right\rfloor $$
    [S1, S2, unofficial]

4.  **Final Hierarchical Index ($I'$):**
    $$ I'(s) = C_i + I''_i(s) $$
    [S1, S2, unofficial]

**Parameters:**
- $n$: The dimensionality of the input grid (e.g., 2D, 3D) [S1, unofficial].
- Out-of-core blocking factor: The data order is independent of this factor, allowing use in different settings (local disk, network) without large data reorganization [S1, unofficial].

**Pitfalls:**
- The C++ implementation relies on two's complement arithmetic for the expression `i & -i`. For portability, replace `-i` with `(~i) + 1` [S1, S2, unofficial].
- The algorithm assumes a binary tree hierarchy [S1, unofficial].

**Pseudocode:**
The following Python-like pseudocode implements the remapping. It assumes `j` is the Z-order index and `k` is the total number of levels in the hierarchy [S1, S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def remap_z_order_to_hierarchical(j: int, k: int) -> int:
    """
    Remaps a Z-order index j to a hierarchical out-of-core index.
    Implements the shift-based logic and formulas from the source [S1, S2, unofficial].
    """
    # Handle j=0 explicitly as it has infinite trailing zeros and maps to hierarchical index 0 [S1, S2, unofficial]
    if j == 0:
        return 0
    
    # Step 1: Count trailing zeros (h) in binary representation of j [S1, S2, unofficial]
    h = 0
    temp_j = j
    while (temp_j & 1) == 0:
        h += 1
        temp_j >>= 1
    
    # Step 2: Determine resolution level i [S1, S2, unofficial]
    i = k - h
    
    # Step 3: Calculate level constant C_i [S1, S2, unofficial]
    C_i = 0 if i == 0 else 2**(i - 1)
        
    # Step 4: Calculate local index I''_i(j) using floor division / bit shift [S1, S2, unofficial]
    I_double_prime = j >> (i + 1)
    
    # Step 5: Compute final hierarchical index I'(s) [S1, S2, unofficial]
    I_prime = C_i + I_double_prime
    
    return I_prime
```

## Subtopics

### [Z-order Index Remapping for $2^l$ Tree Hierarchy](23705-z-order-index-remapping-for-2-l-tree-hierarchy.md)
This method generalizes the binary tree index remapping scheme to align data layout with $2^l$ tree structures (e.g., quad-trees for $l=2$, oct-trees for $l=3$) by shifting bit-strings in blocks of $l$ bits instead of one bit. It reduces the number of hierarchy levels compared to the binary tree scheme, which is advantageous when using large disk blocks. Unlike the binary tree scheme, this approach groups shifts into $l$-bit blocks to match coarser tree arities.

### [Progressive Slicing I/O System](23967-progressive-slicing-i-o-system.md)
An I/O access model for rendering arbitrary planar slices through a volume dataset, using a fixed-size memory cache, asynchronous I/O, and compressed disk storage to provide instant coarse resolution and progressive refinement. It differs from standard streaming by leveraging the hierarchical Z-order index remapping to map arbitrary 2D slice samples to specific disk blocks, allowing the system to resolve lower-resolution blocks first and progressively refine the image as higher-resolution data arrives.

### [Edge Bisection Refinement Indexing](24493-edge-bisection-refinement-indexing.md)
Edge Bisection Refinement Indexing is a method to map 3D spatial coordinates to a 1D global index for grids generated by edge bisection refinement. It solves the problem of efficiently traversing hierarchical out-of-core data structures where the grid resolution is non-power-of-two ($2^{n_i} + 1$) and the refinement order differs from standard binary tree subdivision. It sets itself apart from standard Z-order indexing by incorporating specific bit remapping tables and handling lower-dimensional boundary grids to align the linear index with the vertex insertion order of edge bisection.

## Operating characteristics
- **Time Complexity:** The conversion from standard Z-order to the new index can be implemented with a simple sequence of shift operations, making it efficient for repeated runtime execution [S1, S2, unofficial].
- **Memory Complexity:** No data replication is required, which avoids data consistency problems and is desirable for slow connections [S1, unofficial].
- **Performance:** At the finest resolution, the 1-bit shift scheme has an overhead factor of 2 for the number of blocks compared to optimal, requiring blocks of size 16K (half the size of the 3-bit shift blocks) [S1, unofficial]. The overhead in the number of blocks loaded is $1 + 1/4 + 1/16 + \dots < 4/3$ for the general case, but specifically 2 for the 1-bit shift case at finest resolution [S1, unofficial].
- **Strengths:** The order of data is independent of the out-of-core blocking factor, allowing use in different settings without large data reorganization [S1, unofficial]. It is suitable for out-of-core visualization algorithms, including orthogonal slicing, progressive computation of general slices, and 3D progressive isocontouring [S1, unofficial].
- **Limitations:** The 1-bit shift scheme requires smaller block sizes (16K) compared to higher-order shifts to cover equivalent regions, which may increase I/O overhead in terms of block count [S1, unofficial].

## Background
The method was introduced in the paper "Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids" [S1, S2, unofficial]. It is targeted for practical use in out-of-core visualization algorithms, specifically for orthogonal slicing of volumetric data, progressive computation of general slices, 3D progressive isocontouring, and out-of-core visualization of large terrains using edge bisection hierarchies [S1, unofficial]. The approach exploits the recursive construction of the Z-order space filling curve (Lebesgue curve) to transform standard indexing into an alternative index that groups data per level of resolution first [S1, unofficial].

## Sources
[S1] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://www.semanticscholar.org/paper/2a1faf7a6c05fc6a1059bfba086691226eae7757, fetched 2026-10-26 (unofficial)
[S2] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://digital.library.unt.edu/ark:/67531/metadc724429/?q=out-of-core volume rendering, fetched 2026-10-28 (unofficial)
