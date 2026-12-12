# Hierarchical Out-of-Core Indexing for Orthogonal Slicing

Also called: 3-bit/1-bit shift hierarchical indexing, Disk I/O complexity for grid slicing, Hierarchical Z-order Indexing for Slicing, Out-of-Core Complexity Analysis for Orthogonal Slicing, Out-of-Core Complexity Analysis for Rectilinear Grids

## Overview
This method provides a theoretical analysis and storage layout strategy for minimizing disk I/O during orthogonal slicing of large 3D rectilinear grids in out-of-core environments [S1, S2, unofficial]. It addresses the performance degradation of standard block-wise decomposition at coarse resolutions by using a hierarchical Z-order (Morton) encoding [S1, S2, unofficial]. Unlike standard blocking, which degrades to $O(t)$ block loads at high subsampling, this scheme maintains a worst-case complexity of $O(\frac{t}{\sqrt[3]{b^2}})$ regardless of slicing direction or subsampling rate [S1, S2, unofficial]. It builds on [Global Static Indexing for Regular Grids](21466-global-static-indexing-for-regular-grids.md) by applying hierarchical decomposition principles to optimize progressive traversal [S1, S2, unofficial].

## How it works
The method proposes a hierarchical Z-order storage layout for 3D rectilinear grids to minimize disk I/O during orthogonal slicing [S1, S2, unofficial]. It replaces standard row-major or fixed $h \times h \times h$ blocking with a shift-based hierarchy that preserves data locality across subsampling rates [S1, S2, unofficial].

### Inputs and Outputs
*   **Input:** A 3D rectilinear grid of size $g$ (total number of voxels), a block size $b$ (in bytes or voxels), a slicing plane defined by an axis and position, and a subsampling rate $k$ [S1, S2, unofficial].
*   **Output:** A sequence of data blocks transferred from disk to memory, sufficient to reconstruct the slice at the requested resolution [S1, S2, unofficial].

### Data Structures
The data is stored in a hierarchical structure based on Z-order encoding [S1, S2, unofficial]. Two primary variants are analyzed:
1.  **3-bit shift (Oct-tree):** Maps 3D blocks to a 2D quadtree hierarchy on the slice [S2, unofficial].
2.  **1-bit shift (Binary tree):** Maps 3D blocks to a 2D binary tree hierarchy on the slice [S2, unofficial].

The exact bit-packing or pointer structure is not detailed in the sources, but the logical organization follows the Z-order curve decomposition described in [Global Static Indexing for Regular Grids](21466-global-static-indexing-for-regular-grids.md) [G].

### Algorithm Steps
1.  **Decomposition:** Decompose the 3D grid into a hierarchy of blocks using Z-order encoding [S2, unofficial].
2.  **Mapping:** Map the 3D hierarchical structure to a 2D hierarchy corresponding to the slicing plane [S2, unofficial].
3.  **Block Selection:** For a given slice and subsampling rate $k$, identify the blocks that intersect the slice [S1, S2, unofficial].
4.  **I/O Optimization:** Load the identified blocks from disk [S1, S2, unofficial].

### Formulas and Parameters
Let $g$ be the total grid size, $t$ be the output size (number of voxels in the slice), and $b$ be the block size [S1, S2, unofficial].

**Standard Row-Major:**
*   Best case block load: $O(t/b)$ [S1, S2, unofficial].
*   Worst case block load: $O(t)$ for $b = \Omega(\sqrt[3]{g})$ [S1, S2, unofficial].

**Standard $h \times h \times h$ Blocking ($h = \sqrt[3]{b}$):**
*   Fine resolution block load: $O(\frac{t}{\sqrt[3]{b^2}})$ [S1, S2, unofficial].
*   Coarse resolution block load (subsampling rate $k < \sqrt[3]{b}$): $O(\frac{tk^2}{\sqrt[3]{b^2}})$, degrading to $O(t)$ at coarse subsampling [S1, S2, unofficial].

**Hierarchical Z-Order Scheme (Proposed):**
*   Worst-case block load: $O(\frac{t}{\sqrt[3]{b^2}})$ regardless of subsampling rate or slicing direction [S1, S2, unofficial].
*   This is because each block covers a portion of $\sqrt[3]{b^2}$ on the slice [S1, S2, unofficial].

**3-bit Shift Scheme (Oct-tree):**
*   Overhead factor in number of blocks: $1 + \frac{1}{4} + \frac{1}{16} + \dots < \frac{4}{3}$ [S2, unofficial].
*   Block size: 28KB (in experimental context) [S2, unofficial].
*   Overhead at finest resolution: ~16.3% [S2, unofficial].
*   Data loaded reduces by a factor of 4 when subsampling rate doubles [S2, unofficial].

**1-bit Shift Scheme (Binary tree):**
*   Overhead factor in number of blocks: 2 at finest resolution [S2, unofficial].
*   Block size: 16KB (in experimental context) [S2, unofficial].
*   Data loaded reduces by a factor of 4 when subsampling rate doubles [S2, unofficial].

### Pseudocode
The sources do not provide explicit pseudocode for the indexing or I/O scheduling [S1, S2, unofficial]. The following pseudocode illustrates the logical selection of blocks based on the complexity analysis, using standard geometric and file I/O operations.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_out_of_core_slice(grid_hierarchy, slice_axis, slice_pos, subsampling_rate, block_size):
    """
    Selects and loads blocks for orthogonal slicing using hierarchical Z-order indexing.
    """
    # Compute output size t (voxels in the slice) based on grid dimensions and k
    t = compute_output_size(grid_hierarchy.dimensions, subsampling_rate)
    
    # Identify blocks intersecting the slice
    # The hierarchical Z-order layout ensures block count stays O(t / b^(2/3))
    # regardless of subsampling rate or slicing direction [S1, S2, unofficial].
    blocks_to_load = []
    for block in grid_hierarchy:
        if block_intersects_plane(block, slice_axis, slice_pos):
            blocks_to_load.append(block)
            
    # Load identified blocks from disk
    loaded_data = []
    for block in blocks_to_load:
        with open(block.file_path, 'rb') as f:
            loaded_data.append(f.read())
            
    return loaded_data

def compute_output_size(dimensions, k):
    """Calculate the number of voxels in the output slice given subsampling rate k."""
    # Standard calculation projecting 3D grid bounds onto the 2D slicing plane
    return dimensions[0] * dimensions[1] // k

def block_intersects_plane(block, axis, pos):
    """Check if a block's spatial extent intersects the slicing plane."""
    # Implementation depends on the specific Z-order encoding and tree structure.
    # The sources do not provide explicit geometric intersection logic [S1, S2, unofficial].
    # Standard axis-aligned bounding box test against the plane equation.
    return True  # Logical placeholder for standard AABB-plane intersection
```

### Edge Cases and Pitfalls
*   **Coarse Subsampling:** Standard blocking degrades to $O(t)$ block loads, while the hierarchical scheme maintains $O(\frac{t}{\sqrt[3]{b^2}})$ [S1, S2, unofficial].
*   **Slicing Direction:** The hierarchical scheme is robust to slicing direction, whereas standard row-major storage is highly direction-dependent [S1, S2, unofficial].
*   **Block Size:** The block size $b$ must be chosen appropriately [S2, unofficial]. In the experimental context, $b$ was 28KB for the 3-bit shift scheme and 16KB for the 1-bit shift scheme [S2, unofficial].

## Subtopics

### 3-bit Shift (Oct-tree) Scheme
A hierarchical indexing method that maps 3D data to a 2D quadtree hierarchy on the slice [S2, unofficial]. It offers an overhead factor of $< 4/3$ and reduces data loaded by a factor of 4 when subsampling doubles [S2, unofficial]. It is preferred when consistent I/O performance across all subsampling rates is required [S1, S2, unofficial].

### 1-bit Shift (Binary Tree) Scheme
A hierarchical indexing method that maps 3D data to a 2D binary tree hierarchy [S2, unofficial]. It has an overhead factor of 2 but uses smaller blocks (16KB) [S2, unofficial]. It is preferred when tighter block size constraints are necessary [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The number of blocks transferred is $O(\frac{t}{\sqrt[3]{b^2}})$ in the worst case, independent of subsampling rate [S1, S2, unofficial].
*   **Memory Complexity:** The memory required is proportional to the number of blocks loaded, which is bounded by the I/O complexity [S1, S2, unofficial].
*   **Measured Performance:** In an 8GB dataset with 10KB disk pages and 4MB slice size, standard blocking loaded 128MB (32x output) with no reduction at coarse subsampling [S2, unofficial]. The 3-bit shift scheme loaded data with a 16.3% overhead at finest resolution and reduced data loaded by a factor of 4 when subsampling doubled [S2, unofficial].
*   **Strengths:** Consistent performance across all subsampling rates and slicing directions; significant speedup at coarse resolutions [S1, S2, unofficial].
*   **Limitations:** Slightly higher overhead at finest resolution compared to standard blocking (16.3% for 3-bit shift) [S2, unofficial].
*   **When to Use:** Out-of-core visualization of very large grids with progressive traversal or coarse resolution requirements [S1, S2, unofficial].
*   **When Not to Use:** When only fine-resolution rendering is needed and minimal overhead is critical [S1, S2, unofficial].

## Background
This method was introduced in the paper "Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids" [S1, S2, unofficial]. It addresses the limitations of standard row-major and block-wise storage layouts for out-of-core volume rendering [S1, S2, unofficial]. The work builds on the principles of Z-order encoding and hierarchical decomposition to optimize I/O performance for orthogonal slicing [S1, S2, unofficial].

## Sources
[S1] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://www.semanticscholar.org/paper/2a1faf7a6c05fc6a1059bfba086691226eae7757, fetched 2026-10-26 (unofficial)
[S2] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://digital.library.unt.edu/ark:/67531/metadc724429/?q=out-of-core volume rendering, fetched 2026-10-28 (unofficial)
