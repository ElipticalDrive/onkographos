# Hierarchical Out-of-Core Indexing for Orthogonal Slicing

Also called: 3-bit/1-bit shift hierarchical indexing, Disk I/O complexity for grid slicing, Hierarchical Z-order Indexing for Slicing, Out-of-Core Complexity Analysis for Orthogonal Slicing

## Overview
This method defines a data layout and indexing scheme for 3D rectilinear grids that minimizes disk I/O during orthogonal slicing, particularly at coarse resolutions or in progressive rendering scenarios [S1, unofficial]. It solves the problem where standard blocking schemes suffer from severe performance degradation when subsampling, as entire large blocks must be loaded even if only a fraction is used [S1, unofficial]. Unlike standard $h \times h \times h$ blocking, which degrades to $O(t)$ block transfers at coarse subsampling, this hierarchical scheme maintains a worst-case complexity of $O(\frac{t}{\sqrt[3]{b^2}})$ regardless of the subsampling rate or slicing direction [S1, unofficial]. It builds on [Global Static Indexing for Regular Grids](21466-global-static-indexing-for-regular-grids.md) by applying a specific hierarchical decomposition (oct-tree or binary tree) to the storage layout to ensure that block coverage scales efficiently with resolution [G].

## How it works
### Inputs and Outputs
*   **Input:** A 3D rectilinear grid of size $g$ (total number of voxels), a slicing direction, a subsampling rate $k$, and a disk block size $b$ [S1, unofficial].
*   **Output:** A sequence of sliced data values at the specified resolution.
*   **Disk Block Size:** $b$ bytes [S1, unofficial].

### Data Structures
The data is stored on disk in blocks of size $b$ [S1, unofficial]. The indexing scheme determines which blocks are accessed [G].
1.  **3-bit Shift Scheme (Oct-tree):**
    *   The grid is decomposed hierarchically [G]. On a 2D slice, this maps to a quadtree structure [S1, unofficial].
    *   Block size: 28KB [S1, unofficial].
    *   Overhead factor in number of blocks: $1 + \frac{1}{4} + \frac{1}{16} + \frac{1}{64} + \dots < \frac{4}{3}$ [S1, unofficial].
    *   At finest resolution, overhead is ~16.3% [S1, unofficial].
2.  **1-bit Shift Scheme (Binary Tree):**
    *   The grid is decomposed hierarchically [G].
    *   Block size: 16KB (half the size of the 3-bit scheme to cover equivalent mesh regions) [S1, unofficial].
    *   Overhead factor in number of blocks at finest resolution: 2 [S1, unofficial].

### Numbered Steps
1.  **Decompose Grid:** Partition the 3D grid into a hierarchical structure (oct-tree for 3-bit shift, binary tree for 1-bit shift) [G].
2.  **Map to Disk:** Store the decomposed data in blocks of size $b$ [S1, unofficial]. The hierarchical structure ensures that blocks at coarser levels cover larger spatial regions [G].
3.  **Determine Slicing Plane:** Identify the orthogonal plane (e.g., XY, YZ, or XZ) and the subsampling rate $k$ [G].
4.  **Identify Blocks:** For the target slice at subsampling rate $k$, identify the set of blocks that intersect the slice [G].
    *   In the 3-bit shift scheme, the number of blocks loaded is bounded by the geometric series sum $< \frac{4}{3}$ times the optimal number at fine resolution [S1, unofficial].
    *   In the 1-bit shift scheme, the number of blocks is bounded by a factor of 2 at fine resolution [S1, unofficial].
5.  **Transfer Data:** Load the identified blocks from disk [G].
6.  **Extract Samples:** Extract the required samples from the loaded blocks based on the subsampling rate $k$ [G].

### Formulas
*   **Standard Row-Major Storage:**
    *   Best case: $O(t/b)$ blocks.
    *   Worst case: $O(t)$ blocks (for $b = \Omega(\sqrt[3]{g})$) [S1, unofficial].
*   **Standard $h \times h \times h$ Blocking ($h = \sqrt[3]{b}$):**
    *   Fine resolution: $O(\frac{t}{\sqrt[3]{b^2}})$ blocks.
    *   Coarse subsampling ($k < \sqrt[3]{b}$): $O(\frac{tk^2}{\sqrt[3]{b^2}})$ blocks, degrading to $O(t)$ [S1, unofficial].
*   **Hierarchical Scheme (Proposed):**
    *   Worst case (any subsampling rate, any direction): $O(\frac{t}{\sqrt[3]{b^2}})$ blocks.
    *   This is because each block covers a portion of $\sqrt[3]{b^2}$ [S1, unofficial].
*   **Subsampling Benefit:**
    *   In the hierarchical scheme, doubling the subsampling rate $k$ reduces the amount of data loaded from external memory by a factor of four [S1, unofficial].

### Parameters
*   **Block Size ($b$):** Determined by disk page size (e.g., 10KB pages yield 28KB or 16KB blocks in experiments) [S1, unofficial].
*   **Subsampling Rate ($k$):** The ratio of input samples to output samples [G].

### Edge Cases and Pitfalls
*   **Coarse Subsampling with Standard Blocking:** Standard $h \times h \times h$ blocking performs poorly at coarse subsampling because entire blocks are loaded regardless of how little data is used, degrading to $O(t)$ [S1, unofficial]. The hierarchical scheme avoids this [S1, unofficial].
*   **Precision:** Not given in the sources.
*   **Boundaries:** Not given in the sources.

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hierarchical_slice(grid, slice_plane, subsampling_rate, block_size):
    # grid: 3D rectilinear grid data stored hierarchically in blocks of size b [S1, unofficial]
    # slice_plane: 'XY', 'YZ', or 'XZ'
    # subsampling_rate: integer k
    # block_size: size of disk blocks in bytes
    # Returns: list of sliced values

    # Step 1: Identify blocks intersecting the slice plane at subsampling rate k [G]
    # The hierarchical decomposition (oct-tree for 3-bit shift, binary tree for 1-bit shift)
    # ensures block count is O(t / b^(2/3)) regardless of k [S1, unofficial]
    # Sources do not specify the exact bit-shift indexing arithmetic [G]
    blocks_to_load = compute_intersecting_blocks(grid, slice_plane, subsampling_rate, block_size)

    loaded_data = []
    for block in blocks_to_load:
        # Step 2: Transfer block from disk [G]
        block_data = read_block_from_disk(block, block_size)
        # Step 3: Extract samples based on subsampling rate k [G]
        samples = extract_samples(block_data, slice_plane, subsampling_rate)
        loaded_data.extend(samples)
    return loaded_data

def compute_intersecting_blocks(grid, slice_plane, subsampling_rate, block_size):
    # Calculate spatial bounds of the slice in grid coordinates
    # Map bounds to hierarchical block indices using oct-tree (3-bit) or binary tree (1-bit) decomposition [G]
    # Return list of block identifiers covering the slice region [G]
    pass

def read_block_from_disk(block_id, block_size):
    # Standard disk I/O to read block_size bytes for block_id [G]
    pass

def extract_samples(block_data, slice_plane, subsampling_rate):
    # Parse block_data according to grid layout
    # Sample every k-th voxel along the slice plane [G]
    pass
```

## Operating characteristics
*   **Time Complexity:** The number of disk blocks transferred is $O(\frac{t}{\sqrt[3]{b^2}})$ in the worst case, independent of subsampling rate and slicing direction [S1, unofficial].
*   **Memory Complexity:** Depends on the number of blocks loaded simultaneously [G]. At fine resolution, it is comparable to standard blocking [S1, unofficial]. At coarse resolution, it is significantly lower than standard blocking because fewer blocks are needed [S1, unofficial].
*   **Measured Performance:** In an 8GB dataset with 10KB disk pages and 4MB slice size [S1, unofficial]:
    *   Standard blocking ($32 \times 32 \times 32$ blocks): Loads 128MB (32x output) at fine resolution. Performance does not improve with subsampling up to rate 32 [S1, unofficial].
    *   3-bit shift scheme: Overhead of ~16.3% at fine resolution. Data loaded reduces by factor of 4 when subsampling rate doubles [S1, unofficial].
    *   1-bit shift scheme: Overhead of 2 at fine resolution. Data loaded reduces by factor of 4 when subsampling rate doubles [S1, unofficial].
*   **Strengths:** Consistent performance across all subsampling rates and slicing directions. Significant I/O reduction at coarse resolutions [S1, unofficial].
*   **Limitations:** Slightly higher overhead at finest resolution compared to optimal standard blocking (16.3% for 3-bit shift, 100% for 1-bit shift) [S1, unofficial].
*   **When to use:** Progressive rendering, interactive visualization of large datasets, scenarios with varying subsampling rates [G].
*   **When not to use:** When only finest resolution rendering is needed and standard blocking is already optimal [G].

## Background
This method was proposed in the context of out-of-core volume rendering of large rectilinear grids [S1, unofficial]. It addresses the limitations of standard row-major and block-wise storage layouts [S1, unofficial]. The work is based on the analysis of I/O complexity for orthogonal slicing [S1, unofficial].

## Sources
[S1] Multi-Resolution Indexing for Hierarchical Out-of-Core Traversal of Rectilinear Grids, https://digital.library.unt.edu/ark:/67531/metadc724429/?q=out-of-core volume rendering, fetched 2026-10-28 (unofficial)
