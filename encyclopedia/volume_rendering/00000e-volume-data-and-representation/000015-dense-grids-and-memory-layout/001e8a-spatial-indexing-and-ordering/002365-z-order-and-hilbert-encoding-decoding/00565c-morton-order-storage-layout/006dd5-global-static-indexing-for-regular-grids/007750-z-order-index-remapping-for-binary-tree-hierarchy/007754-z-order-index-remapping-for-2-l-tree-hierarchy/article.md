# Z-order Index Remapping for $2^l$ Tree Hierarchy

Also called: $2^n$ Tree Index Remapping (Block-based), Block-aligned Z-order remapping, Quad-tree/Oct-tree alignment, Quad-tree/Oct-tree blocking, l-bit shift remapping

## Overview
This method generalizes the binary tree index remapping scheme to align data layout with $2^l$ tree structures (e.g., quad-trees for $l=2$, oct-trees for $l=3$) by shifting bit-strings in blocks of $l$ bits instead of one bit [S1, unofficial]. It reduces the number of hierarchy levels compared to the binary tree scheme, which is advantageous when using large disk blocks [S1, S2, unofficial]. Unlike the binary tree scheme [Z-order Index Remapping for Binary Tree Hierarchy](23690-z-order-index-remapping-for-binary-tree-hierarchy.md), this approach groups shifts into $l$-bit blocks to match coarser tree arities [S2, unofficial].

## How it works
**Inputs:** A Z-order (Lebesgue) index $j$ of a data element, and the block size parameter $l$ (where $l \ge 1$) [S1, unofficial].
**Outputs:** A hierarchical index $I'(j)$ that maps the element to its position in the $2^l$ tree layout [S1, unofficial].

**Data Structures:**
The method operates on integer bit-strings and requires no complex data structures beyond standard integer types capable of holding the Z-order index [S1, unofficial].

**Parameters:**
- $l$: The number of bits per block, determining the tree arity ($2^l$). Typical values are $l=2$ (quad-tree) or $l=3$ (oct-tree) [S1, unofficial].
- $k$: Not given in the sources.

**Steps:**
1. **Determine the Level $i$:** Calculate $i$, the number of trailing sequences of $l$ zeros at the end of the Z-order index bit-string $j$ [S1, S2, unofficial]. This determines the resolution level in the $2^l$ tree [S1, S2, unofficial].
2. **Compute the Cumulative Count $C_i$:** Calculate the number of elements in all levels coarser than $i$ [S1, S2, unofficial].
   $$ C_i = (2^l)^{i-1} \quad \text{for } i > 0 $$
   $$ C_0 = 0 $$
   [S1, S2, unofficial]
3. **Compute the Local Index $I''_i(j)$:** Calculate the index of the element within level $i$ [S1, S2, unofficial].
   $$ I''_i(j) = \left\lfloor \frac{j}{2^{l \cdot i}} \right\rfloor - \left\lfloor \frac{j}{2^{l(i+1)}} \right\rfloor - 1 $$
   [S1, S2, unofficial]
4. **Compute the Final Index $I'(j)$:** Combine the cumulative count and the local index [S1, S2, unofficial].
   $$ I'(j) = C_i + I''_i(j) $$
   [S1, S2, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def z_order_remapping_2l_tree(j: int, l: int) -> int:
    """
    Remap a Z-order index j to a 2^l tree hierarchical index.
    
    Args:
        j: The Z-order index of the element.
        l: The block size in bits (e.g., 2 for quad-tree, 3 for oct-tree).
        
    Returns:
        The hierarchical index I'(j).
    """
    # Step 1: Determine the level i
    # Count trailing sequences of l zeros in j
    i = 0
    temp_j = j
    while temp_j > 0 and (temp_j & ((1 << l) - 1)) == 0:
        i += 1
        temp_j >>= l
        
    # Step 2: Compute C_i
    C_i = 0 if i == 0 else (2 ** l) ** (i - 1)
        
    # Step 3: Compute local index I''_i(j)
    # Using integer division for floor
    I_double_prime = (j // (2 ** (l * i))) - (j // (2 ** (l * (i + 1)))) - 1
    
    # Step 4: Compute final index
    return C_i + I_double_prime
```

**Edge Cases and Pitfalls:**
- **Precision:** Ensure integer types are large enough to hold the Z-order index $j$ and intermediate calculations [S1, unofficial].
- **Boundary Conditions:** The formula for $C_i$ is defined for $i > 0$, with $C_0 = 0$ [S1, S2, unofficial].
- **Valid Indices:** The local index formula assumes $j$ is a valid Z-order index for the given hierarchy depth [S1, unofficial].
- **Zero Index:** If $j=0$, the loop terminates immediately with $i=0$, yielding $I'(0) = -1$ per the formula; practical implementations typically use 1-based indexing or clamp $i$ to a valid range [G].

## Subtopics

### Quad-tree Alignment ($l=2$)
Aligns data layout to a quad-tree structure. Suitable for 2D slices or when disk blocks are aligned to 2D structures [S1, unofficial].

### Oct-tree Alignment ($l=3$)
Aligns data layout to an oct-tree structure. Suitable for 3D volumes and large disk blocks [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
The algorithm involves bitwise operations and arithmetic calculations that depend on the number of bits in the index, not the total data size [S1, unofficial]. The memory overhead is minimal as it only requires integer storage for indices [S1, unofficial].

**Measured Performance:**
For an 8GB dataset with 10KB disk pages, a 3-bit shift scheme ($l=3$, oct-tree) loads 128MB for a 4MB slice at finest resolution, which is 32 times larger than the output [S1, unofficial]. This matches standard blocking, which also loads 128MB but fails to reduce load with subsampling [S1, unofficial]. The 3-bit shift scheme has an overhead factor in the number of blocks of $1 + 1/4 + 1/16 + 1/64 + \dots < 4/3$, resulting in an overhead of about 16.3% at finest resolution [S1, unofficial]. As subsampling increases, the amount of data loaded from external memory is reduced by a factor of four each time the subsampling rate is doubled [S1, unofficial].

**Strengths and Limitations:**
- **Strengths:** Reduces the number of hierarchy levels compared to the binary tree scheme, which is beneficial for large disk blocks [S1, S2, unofficial]. Allows coarse resolution outputs at interactive rates independent of total dataset size [S1, unofficial].
- **Limitations:** The overhead at finest resolution is non-negligible (16.3% for $l=3$) [S1, unofficial]. Standard blocking may be simpler to implement but lacks the subsampling efficiency of this method [S1, unofficial].

**When to Use:**
Use this method when working with large disk blocks and when the underlying data structure naturally aligns with quad-trees or oct-trees [S1, unofficial]. It is particularly effective for out-of-core traversal where subsampling is common [S1, unofficial].

## Background
This method is a generalization of the binary tree index remapping scheme, designed to better align with quad-tree and oct-tree structures [S1, unofficial]. It was introduced in the context of multi-resolution indexing for hierarchical out-of-core traversal of rectilinear grids [S1, S2, unofficial]. The approach addresses the inefficiency of binary tree schemes when large disk blocks are used, by reducing the number of hierarchy levels [S1, unofficial].

## Sources
[S1] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://www.semanticscholar.org/paper/2a1faf7a6c05fc6a1059bfba086691226eae7757, fetched 2026-10-26 (unofficial)
[S2] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://digital.library.unt.edu/ark:/67531/metadc724429/?q=out-of-core volume rendering, fetched 2026-10-28 (unofficial)
