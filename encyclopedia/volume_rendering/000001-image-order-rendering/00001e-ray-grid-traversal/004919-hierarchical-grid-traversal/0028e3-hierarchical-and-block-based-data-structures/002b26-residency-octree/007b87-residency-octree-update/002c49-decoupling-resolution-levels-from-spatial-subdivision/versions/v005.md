# Decoupling Resolution Levels from Spatial Subdivision
## Overview
This method decouples the spatial subdivision granularity (leaf-node size) of the residency octree from the resolution levels of the bricked volume hierarchy [S1, unofficial]. It solves the limitation where empty-space skipping efficiency is constrained by the coarse bricking granularity, allowing for finer traversal granularity to achieve higher frame rates [S1, unofficial]. Unlike coupled approaches where tree depth and data resolution are linked, this technique allows independent optimization of rendering quality and memory scalability [S1, unofficial].
## How it works
**Inputs:**
- Bricked volume dataset with a fixed brick size (e.g., $32^3$ voxels) [S1, unofficial].
- Residency octree structure constructed by the parent method [Parent](5181-residency-octree-update.md) [G].
- Target approximate leaf-node size for the octree, which differs from the brick size [S1, unofficial].
**Outputs:**
- A residency octree where leaf nodes represent spatial regions smaller than the underlying data bricks [S1, unofficial].
- Traversal results that skip empty space at a granularity finer than the brick level [S1, unofficial].
**Data Structures:**
- **Brick:** A cube of voxels with fixed dimensions $B_x \times B_y \times B_z$. In the cited implementation, $B_x=B_y=B_z=32$ [S1, unofficial].
- **Octree Leaf Node:** A spatial region defined by dimensions $L_x \times L_y \times L_z$ [G]. The method supports arbitrary dimensions, including non-cubic and anisotropic shapes [S1, unofficial].
**Steps:**
1. **Construct Residency Octree:** Build the multi-channel residency octree using the parent method [Parent](5181-residency-octree-update.md) [G].
2. **Define Leaf Granularity:** Select an approximate leaf-node size $(L_x, L_y, L_z)$ that is independent of the brick size $(B_x, B_y, B_z)$ [S1, unofficial].
   - Typical values tested: $32^3$, $16^3$, $8^3$, and anisotropic $8 \times 8 \times 4$ [S1, unofficial].
3. **Map Bricks to Octree Nodes:** During traversal or node evaluation, map the spatial extent of each octree leaf node to the underlying brick grid [G].
   - Since $L < B$ (typically), a single leaf node may reside within a single brick, or span multiple bricks if $L > B$ (though the goal is usually $L < B$ for finer skipping) [G].
   - The occupancy status of the leaf node is determined by the occupancy of the contained voxels or bricks [G].
4. **Traverse:** Perform ray-grid traversal using the decoupled octree. Empty-space skipping occurs at the leaf-node granularity $L$, not the brick granularity $B$ [S1, unofficial].
**Parameters:**
- **Brick Size:** Fixed at $32^3$ voxels in the evaluation [S1, unofficial].
- **Leaf-Node Sizes:** Cubic: $32^3$, $16^3$, $8^3$ [S1, unofficial]. Anisotropic: $8 \times 8 \times 4$ [S1, unofficial].
- **Visible Channels:** The method scales with the number of visible channels $m$. Evaluated with $m \in [1, 16]$ for CyCIF Small and $m \in [1, 15]$ for CyCIF Medium [S1, unofficial].
**Edge Cases and Pitfalls:**
- **Anisotropy:** Using non-cubic leaf nodes (e.g., $8 \times 8 \times 4$) is beneficial for anisotropic volumes but requires careful handling of ray intersection tests with non-uniform leaf bounds [S1, unofficial].
- **Precision:** The decoupling allows arbitrary subdivision, but the implementation must correctly handle the mapping between the octree's spatial coordinates and the brick grid indices [G].
## Subtopics

### [Multi-level, multi-resolution page table hierarchy](20614-multi-level-multi-resolution-page-table-hierarchy.md)
This method decouples the down-sampling ratio of volume data from the hierarchy level count for address translation scalability. Unlike single-level page tables or tree structures where traversal depth and data resolution are coupled, it employs a separate page table hierarchy for each resolution level, allowing independent optimization of rendering quality and memory scalability.

## Operating characteristics
**Time and Memory Complexity:**
- Not given in the sources.
**Measured Performance:**
- Evaluated on CyCIF Small and CyCIF Medium datasets [S1, unofficial].
- Decoupling allows efficient empty-space skipping with finer granularity than bricking, potentially achieving higher frame rates [S1, unofficial].
- The method scales with the number of visible channels [S1, unofficial].
**Strengths and Limitations:**
- **Strengths:** Enables finer empty-space skipping than the bricking granularity, improving performance for sparse data [S1, unofficial]. Supports arbitrary spatial subdivision, which is beneficial for anisotropic volumes [S1, unofficial].
- **Limitations:** Requires additional logic to map octree nodes to bricks. The benefit depends on the sparsity of the data; if data is dense, finer granularity may increase traversal overhead without significant skipping benefits [G].
**When to Use:**
- When the bricking granularity is too coarse for efficient empty-space skipping [S1, unofficial].
- When rendering anisotropic volumes where non-cubic leaf nodes provide better fit [S1, unofficial].
**When Not to Use:**
- When the data is dense and empty-space skipping is not the primary bottleneck [S1, unofficial].
- When the overhead of managing decoupled structures outweighs the skipping benefits [G].
## Background
This technique was introduced in the context of scalable web-based volume rendering of large biomedical datasets [S1, unofficial]. It addresses the observation that efficient empty-space skipping typically requires a finer granularity than bricking, as shown by Faludi et al. [FZZ+ 22] [S1, unofficial]. The approach leverages the conceptual decoupling of spatial subdivision and data resolution levels in residency octrees [S1, unofficial].
## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
