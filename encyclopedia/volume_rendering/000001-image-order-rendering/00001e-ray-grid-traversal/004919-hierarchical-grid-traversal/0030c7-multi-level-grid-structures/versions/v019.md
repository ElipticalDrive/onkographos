# Multi-level Grid Structures
## Overview
Multi-level Grid Structures are a family of hierarchical acceleration structures that organize space into uniform grids of varying resolutions [G]. They solve the problem of efficient spatial traversal in sparse or non-uniform scenes by allowing rays to skip empty regions or coarse cells, thereby reducing the number of intersection tests or voxel samples required [G]. They differ from sibling methods such as [Multi-Grid Ray Traversal](4142-multi-grid-ray-traversal.md) (which manages multiple independent overlapping grids) and [Macrocell Grid Traversal](5207-macrocell-grid-traversal.md) (which uses a fixed two-level downsampling) by typically employing recursive, density-driven subdivision or specific multi-scale deposition strategies [G]. Builds on [Hierarchical Grid Traversal](2560-hierarchical-grid-traversal.md).
## Shared principles
- **Hierarchical Subdivision:** Space is partitioned into a hierarchy of levels, with Level 0 typically being a coarse uniform grid covering the scene bounding box [G].
- **Uniform Voxelization:** Each level maintains axis-aligned, uniform voxel structures, allowing for fast arithmetic-based traversal (e.g., DDA) within sub-grids [G].
- **Empty Space Skipping:** Empty cells are represented by null pointers or flags, allowing traversal to bypass entire branches [G].
- **Top-Down Traversal:** Ray traversal starts at the root; empty cells halt traversal for that branch, while occupied cells map to the next level [G].
- **Disjoint Volumes:** In recursive multi-resolution grids, sub-grids are disjoint, so a ray intersects each level exactly once, avoiding mailbox checks [G].
## Subtopics

### [Multi-Level Array Grid](3329-multi-level-array-grid.md)
A recursive hierarchical grid that subdivides based on item density. It uses a heuristic to determine grid dimensions $M_i$ for each axis based on the bounding box size and primitive count, allowing variable resolution per node. It stores item counts in the leaf nodes and uses null pointers for empty cells [3329-multi-level-array-grid.md].

### [Multi-Grid Ray Traversal](4142-multi-grid-ray-traversal.md)
Traverses rays through multiple independent or overlapping binary occupancy grids (mipmaps) to generate ray intervals. It explicitly manages multiple grid levels by pre-computing and sorting ray-AABB intersection events, prioritizing the first grid's occupancy status in overlapping regions [4142-multi-grid-ray-traversal.md].

### [Two-Level Grids for Ray Tracing on GPUs](4245-two-level-grids-for-ray-tracing-on-gpus.md)
A fixed-depth (two-level) structure designed for GPU parallel construction. It uses a sparse top-level grid where each occupied cell points to a leaf grid of arbitrary resolution. It avoids complex pointer chasing by using a flat, sorted reference array for leaf primitives, solving the "teapot in a stadium" problem for non-uniform distributions [4245-two-level-grids-for-ray-tracing-on-gpus.md].

### [Macrocell Grid Traversal](5207-macrocell-grid-traversal.md)
Superimposes a coarse macrocell grid over a fine uniform grid with a fixed downsampling factor (e.g., $M=6$). It skips entire $M \times M \times M$ blocks of fine voxels in a single step if the macrocell is empty, maintaining the simplicity of linear grid traversal without recursive overhead [5207-macrocell-grid-traversal.md].

### [Multi-resolution grids](12782-multi-resolution-grids.md)
Recursively subdivides uniform grids based on object density, ensuring nested grids are disjoint. It uses a hash table for indexing at deep levels to manage memory overhead. It efficiently handles scenes with both large regular objects and small dense clusters by adapting resolution locally [12782-multi-resolution-grids.md].

### [Sparse Multi-Scale Grid](21086-sparse-multi-scale-grid.md)
A volume rendering algorithm for SPH data that assigns particles to grid levels based on their smoothing length. It deposits contributions onto coarser grids and collapses the hierarchy coarse-to-fine via upsampling, bounding per-particle cost and providing speedups for simulations with wide ranges of smoothing lengths [21086-sparse-multi-scale-grid.md].

### [Hypertree Grid Construction](21914-hypertree-grid-construction.md)
Converts unstructured or structured mesh data into a native hypertree grid format. It targets memory footprint reduction for massive AMR datasets by leveraging a hierarchical tree structure where fixed memory costs are diluted as depth increases [21914-hypertree-grid-construction.md].

### Hierarchical Grid (hgridf) Renderer
#### definition
- [S1, unofficial] A renderer for hierarchical grids (hgridf) that combines primitive generation and rendering in a single pass, updating only 'dirty' cells to support interactive editing.
#### step
- [S1, unofficial] Traverse the top-level grid and visit each grid-cell unless it is empty.
- [S1, unofficial] Check if the current grid-cell is 'dirty' (voxels have changed since the last visit).
- [S1, unofficial] If dirty, use the associated point or polygon engine to regenerate the local isosurface representation for that cell.
- [S1, unofficial] Mark the cell as 'clean' after regeneration.
#### parameter
- [S1, unofficial] The hierarchical grid uses a top-level N×N×N grid and sub-grids of size M×M×M, where M=16.

## Background
The concept of hierarchical grids for volume rendering originated in the early 1990s to address the memory and performance limitations of uniform grids for sparse data [G]. The "hgrid" (hierarchical grid) was introduced as a simple two-level structure where a top-level grid points to sub-grids, offering constant-time access compared to the logarithmic time of octrees [S1, unofficial]. The "hgridf" renderer variant was developed to support interactive editing by combining generation and rendering, updating only modified ("dirty") cells [S1, unofficial].

## Sources
[S1] Hardware Accelerated Point Rendering of Isosurfaces, http://wscg.zcu.cz/wscg2003/Papers_2003/J61.pdf, fetched 2026-10-26 (unofficial)
