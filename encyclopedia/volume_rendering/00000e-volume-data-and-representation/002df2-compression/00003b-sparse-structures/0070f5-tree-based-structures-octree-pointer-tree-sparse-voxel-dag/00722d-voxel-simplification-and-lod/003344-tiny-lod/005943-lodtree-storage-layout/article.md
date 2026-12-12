# LODTree Storage Layout
Also called: LODTree

## Overview
LODTree Storage Layout is a sparse, multi-resolution data structure designed to store voxel-based simulation data with minimal storage overhead while supporting efficient level-of-detail traversal [S1, unofficial]. It solves the problem of managing large volumetric datasets by organizing cells into a hierarchy where coarser levels represent aggregated regions of finer levels [S1, unofficial]. It is distinct from its sibling [Trilinear Evaluation on Compressed Trees](7074-trilinear-evaluation-on-compressed-trees.md) by explicitly structuring the storage around a fixed expansion series to bound the overhead, rather than relying on general compression codecs [S1, unofficial].

## How it works
### Inputs and Outputs
*   **Input:** A structured grid volume dataset with $k$ original voxels (cells) [S1, unofficial].
*   **Output:** An LODTree file containing $V$ nodes, where each node stores an index and key data [S1, unofficial].

### Data Structures
Each node in the LODTree file has a fixed size of 6 bytes [S1, unofficial]. This consists of a 4-byte index (unique identifier or pointer) and a 2-byte combined bit-mapped field storing the minimum value, maximum value, and Level-of-Detail (LOD) key for the cell [S1, unofficial]. Heavy use of bit-mapped cell data representation is required to achieve this compactness [S1, unofficial].

### Steps
1.  Partition the structured grid into $k$ original voxels [S1, unofficial].
2.  For each level of detail $i$ from 1 to $n$, generate additional cells by expanding the original grid according to the level scaling factor [S1, unofficial].
3.  Pack the minimum value, maximum value, and LOD key for each cell into a 2-byte bit-mapped field [S1, unofficial].
4.  Store each cell as a 6-byte node containing the 4-byte index and the 2-byte key field [S1, unofficial].
5.  Aggregate nodes across all $n$ levels to form the final LODTree file [S1, unofficial].

### Formulas
The total number of nodes $V$ in the LODTree file is given by $V = k \times F(n)$, where $n$ is the number of levels of detail and $k$ is the number of original voxels [S1, unofficial]. Each level of detail creates additional cells equal to the original number of cells divided by the cube of the scaling factor [S1, unofficial]. For an infinite number of levels of detail, the expansion factor converges to the Riemann zeta function $\zeta(3) \approx 1.20206$, which serves as an upper bound for the fractional number of LODTree cells required per original voxel [S1, unofficial]. For a finite number of levels $n$, the expansion factor is calculated using the partial sum of the series [S1, unofficial]. The storage overhead per original cell is $F(n) \times 6$ bytes [S1, unofficial]. For $n=10$, the overhead is 6.72 bytes per cell [S1, unofficial]. Assuming a base voxel storage of 4 bytes, the approximate byte overhead factor is $6.72 / 4 = 1.7$ [S1, unofficial].

### Parameters
*   $n$: Number of levels of detail (typical values range from 1 to 10+) [S1, unofficial].
*   $k$: Number of original voxels in the structured grid [S1, unofficial].
*   Bytes per node: 6 (4-byte index + 2-byte keys) [S1, unofficial].
*   Bytes per base voxel: 4 (approximate) [S1, unofficial].

### Edge Cases and Pitfalls
*   **Bit-mapped Representation:** Implementers must ensure sufficient bit depth for the specific data range and LOD granularity within the 2-byte key field to avoid overflow or precision loss [S1, unofficial].
*   **Infinite Levels Bound:** The theoretical upper bound of 1.20206 applies only as $n \to \infty$; for practical implementations with small $n$, the overhead factor is lower but still requires careful memory budgeting [S1, unofficial].
*   **Scaling:** The expansion factor assumes a consistent cubic subdivision per level; non-uniform scaling requires adjusting the series terms accordingly [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_lodtree_overhead(num_levels: int, original_voxels: int, bytes_per_voxel: float = 4.0) -> float:
    """Calculates the storage overhead for an LODTree structure based on source specifications [S1, unofficial]."""
    bytes_per_node = 6  # 4 bytes index + 2 bytes keys
    # The expansion factor is the partial sum of the Riemann zeta function ζ(3) series: Σ(1/i³)
    expansion_factor = sum(1.0 / (i ** 3) for i in range(1, num_levels + 1))
    overhead_per_cell = expansion_factor * bytes_per_node
    return overhead_per_cell * original_voxels
```

## Subtopics

### External Data Structures for LOD Hierarchy
This variant, described in [S2], focuses on the on-disk representation of a multiresolution hierarchy $H$ for surface meshes rather than volumetric voxels. It stores vertex information, triangle lists, and child pointers for internal nodes, and only position/normal for leaf nodes [S2]. Triangles are stored as triplets of octcodes corresponding to leaf nodes [S2]. The hierarchy is stored from coarse to fine resolution (breadth-first layout) to ensure cache coherence and benefit progressive transmission [S2]. The linking process involves scanning triangle files and appending nodes to temporary files $V_l$ for each level, then linking them into a single file $H$ using offsets [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory/Storage Complexity:** The storage overhead is bounded by a factor of approximately 1.7 relative to the base voxel data size for 10 levels of detail [S1, unofficial]. The theoretical upper bound for the node count per voxel is 1.20206 [S1, unofficial].
*   **Measured Performance:** For a structured grid dataset with 10 levels of detail, the overhead is 6.72 bytes per cell [S1, unofficial].
*   **Strengths:** Compact storage due to bit-mapped keys and fixed-size nodes. Efficient for dynamic isosurface extraction where multiple thresholds and LODs are needed, avoiding the need for separate static geometry representations for each threshold [S1, unofficial].
*   **Limitations:** The overhead factor of 1.7 is significant compared to the base data. The structure is specific to voxel spaces and may not be directly applicable to unstructured meshes without adaptation [S1, unofficial].
*   **When to use:** When working with large voxel-based simulation data requiring dynamic isosurface extraction at multiple thresholds and LODs [S1, unofficial].
*   **When not to use:** When static geometry representations are sufficient and the overhead of the hierarchy is unacceptable, or when the data does not fit the structured grid model [S1, unofficial].

## Background
The LODTree Storage Layout was introduced in the context of dynamic isosurface extraction and level-of-detail techniques in voxel space [S1, unofficial]. It addresses the storage overhead concerns associated with large simulation datasets [S1, unofficial]. The method leverages the properties of the Riemann zeta function to bound the expansion of virtual voxels across levels of detail [S1, unofficial].

## Sources
[S1] Dynamic Isosurface Extraction and Level-of-Detail in Voxel Space, https://digital.library.unt.edu/ark:/67531/metadc694729/?q=marching cubes, fetched 2026-10-28 (unofficial)
[S2] Out-of-Core Construction and Visualization of Multiresolution Surfaces, https://digital.library.unt.edu/ark:/67531/metadc1406579/?q=multiresolution volume rendering, fetched 2026-10-28
