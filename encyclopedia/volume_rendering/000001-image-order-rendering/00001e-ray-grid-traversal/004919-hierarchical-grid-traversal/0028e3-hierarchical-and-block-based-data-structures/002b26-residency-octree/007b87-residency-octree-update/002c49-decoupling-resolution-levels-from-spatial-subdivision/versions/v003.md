# Decoupling Resolution Levels from Spatial Subdivision
## Overview
This method decouples the spatial subdivision granularity (leaf-node size) of the residency octree from the resolution levels of the bricked volume hierarchy [S1, unofficial]. It solves the limitation where empty-space skipping efficiency is constrained by the coarse bricking granularity, allowing for finer traversal precision than coupled approaches like [Residency Octree Update](5181-residency-octree-update.md) [S1, unofficial].
## How it works
**Inputs:**
- Bricked volume dataset with fixed brick size $B = 32^3$ voxels [S1, unofficial].
- Residency octree structure.
- Target approximate leaf-node size $L$ for the octree [S1, unofficial].

**Outputs:**
- Updated residency octree with leaf nodes sized independently of brick dimensions [S1, unofficial].

**Data Structures:**
- **Brick:** Fixed size $B = 32^3$ voxels [S1, unofficial].
- **Octree Leaf Node:** Variable approximate size $L$, tested as $32^3$, $16^3$, $8^3$, or anisotropic $8 \times 8 \times 4$ [S1, unofficial].

**Steps:**
1. Initialize the bricked volume hierarchy with a fixed brick size of $B = 32^3$ voxels [S1, unofficial].
2. Configure the residency octree with an approximate leaf-node size $L$ independent of $B$ [S1, unofficial].
3. During ray traversal, use the octree's leaf-node size $L$ for empty-space skipping decisions, while accessing data via the brick size $B$ [S1, unofficial].
4. If a leaf node is empty, skip the entire region defined by $L$, even if it spans multiple bricks of size $B$ [G].
5. Handle anisotropic leaf nodes (e.g., $8 \times 8 \times 4$) by adjusting traversal step sizes along axes to match leaf dimensions [G].

**Parameters:**
- Brick size $B$: $32^3$ voxels [S1, unofficial].
- Leaf-node size $L$: $32^3$, $16^3$, $8^3$, or $8 \times 8 \times 4$ [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Precision:** The leaf-node size is "approximate" [S1, unofficial]. Implementation must handle boundary mismatches between brick grids and octree leaf boundaries [G].
- **Anisotropy:** Non-cubic leaf nodes require careful ray intersection tests to avoid artifacts in anisotropic volumes [G].

## Subtopics

### [Multi-level, multi-resolution page table hierarchy](20614-multi-level-multi-resolution-page-table-hierarchy.md)
Decouples spatial subdivision from resolution levels using separate page table hierarchies for each resolution level, enabling scalable address translation for extreme-scale data. Choose when rendering quality and memory scalability need independent optimization [G].

## Operating characteristics
- **Time Complexity:** Traversal depth is determined by leaf-node size $L$. Finer $L$ improves empty-space skipping [S1, unofficial].
- **Memory Complexity:** Octree size depends on $L$. Finer $L$ increases node count but reduces wasted space in empty regions [G].
- **Performance:** Achieves higher frame rates than coupled methods by enabling efficient empty-space skipping with finer granularity than bricking [S1, unofficial].
- **Strengths:** Arbitrary spatial subdivision benefits anisotropic volumes [S1, unofficial].
- **Limitations:** Not given in the sources.
- **When to Use:** When empty-space skipping efficiency is critical and data has anisotropic structures or varying resolution needs [S1, unofficial].
- **When Not to Use:** Not given in the sources [S1, unofficial].

## Background
Originated in research on scalable web-based volume rendering of large biomedical datasets [S1, unofficial]. The technique builds on the observation that efficient empty-space skipping typically requires finer granularity than bricking [S1, unofficial]. It extends the residency octree update mechanism by allowing independent configuration of traversal and data access granularities [S1, unofficial].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
