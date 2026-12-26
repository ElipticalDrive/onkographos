# Hybrid kd-tree/Uniform Grid

Also called: Hybrid kd-tree/uniform grid structure (Zellmann et al.), Zellmann et al. Hybrid Structure

## Overview
This method accelerates sparse volume rendering by combining a kd-tree at the root level with a uniform grid at the leaf-node level for empty-space skipping [S1, unofficial]. It builds on [Empty Space Skipping via Data Structures](5619-empty-space-skipping-via-data-structures.md) by using a hierarchical structure to skip large empty regions before fine-grained traversal. Unlike pure deep kd-trees or shallow trees, this hybrid approach balances construction cost and skipping granularity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Sparse volume dataset [S1, unofficial].
*   **Output:** Rendered image with empty space skipped [S1, unofficial].

**Data Structures:**
The structure consists of two levels:
1.  **Root Level:** A kd-tree structure [S1, unofficial].
2.  **Leaf Level:** A uniform grid of macro cells [S1, unofficial].

**Steps:**
1.  **Construction:** Build the hybrid data structure [S1, unofficial]. Zellmann et al. [ZML19] present the structure, and Zellmann et al. [ZSL21] adapt the construction to GPU-based architectures, building on previous CPU-based summed-volume table approaches [S1, unofficial].
2.  **CPU Traversal:** During rendering, traverse the kd-tree on the CPU [S1, unofficial].
3.  **List Generation:** Generate a sorted list of non-empty leaf nodes from the kd-tree traversal [S1, unofficial].
4.  **GPU Iteration:** Iterate over the sorted list of non-empty leaf nodes on the GPU to perform the actual ray casting and empty space skipping using the uniform grid within the active leaves [S1, unofficial].

**Formulas:** Not given in the sources.

**Parameters:** Not given in the sources.

**Pitfalls:**
*   The exact bit-packing or memory layout of the uniform grid cells within the leaf nodes is not given in the sources [S1, unofficial].
*   The criteria for determining "non-empty" leaf nodes during the CPU traversal is not given in the sources [S1, unofficial].

## Subtopics

### [Hybrid Grids](11219-hybrid-grids.md)
Hybrid Grids is a ray-traversal acceleration strategy for sparse volume rendering that combines a shallow k-d tree for coarse traversal with a global uniform grid of macro cells for fine-grained empty space skipping. It solves the trade-off between the high construction cost of deep k-d trees and the limited empty-space skipping granularity of shallow trees. Unlike the standard outer-loop approach (which renders blocks via separate shader calls) or pure deep k-d trees, Hybrid Grids performs full ray traversal to a leaf node and then uses the global grid to skip empty regions within that leaf, offering better rendering performance for large datasets or volumes with internal empty holes.

### Uniform Buffer
A combination of hierarchical and regular grid advantages where uniformity information decoded by an octree is stored in the empty space of a regular 3D raster to skip empty space without tree search overhead [S2, unofficial]. When a ray encounters a voxel containing 'uniformity information', instruct the ray to perform a leap forward to the first voxel beyond the uniform region [S2, unofficial]. Voxels in the uniform buffer contain either a data value or information indicating to which size empty octant they belong [S2, unofficial]. Traversing a hierarchical data structure is inefficient compared to regular grids; the uniform buffer avoids the time-consuming tree search for appropriate neighbors [S2, unofficial]. The approach saves the need to perform a tree search for the appropriate neighbor, which is the most time-consuming operation and major disadvantage of hierarchical structures [S2, unofficial].

### GrUG (Grouped Uniform Grid)
GrUG Groupings: Composed of unique uniform grid cells that neither overlap nor leave gaps [S3]. Setup Tree: Create user-defined tree data structure first [S3]. Create GrUG Groupings: Use traditional kd-tree creation algorithm on leaf nodes with two exceptions: 1) Split locations must align with uniform grid bounds until leaf node identified. 2) Only leaf nodes are preserved in memory [S3]. Store Bounding Box: Store bounding box for each GrUG grouping in memory [S3]. Populate Hash Table: Map all uniform cells contained in the GrUG grouping to the hash table [S3]. Subdivision: GrUG groupings can be subdivided using a custom acceleration structure creation algorithm with no restrictions [S3].

## Operating characteristics
Time and memory complexity, hardware performance data, and scaling characteristics are not given in the sources [S1, unofficial].

## Background
Zellmann et al. [ZML19] presented the hybrid data structure combining a kd-tree structure at the root level and a uniform grid at the leaf-node level [S1, unofficial]. Zellmann et al. [ZSL21] adapted their previous approach to a GPU-based construction [S1, unofficial]. The work builds on a construction scheme for reconstructing a kd-tree structure based on summed-volume tables, originally designed for multi-core CPU architectures [S1, unofficial].

## Sources
[S1] Skalierbares Webbasiertes Volume Rendering großer biomedizinischer Datensätze, https://doi.org/10.34726/hss.2023.106203, fetched 2026-10-26 (unofficial)
[S2] Volume Visualization and Volume Rendering Techniques, https://www.cs.unh.edu/~cs880/visualization/Meissner-VolRenderingEGTutorial-rdb.pdf, fetched 2026-10-27 (unofficial)
[S3] A Hardware Pipeline for Accelerating Ray Traversal ..., https://rcl.ece.iastate.edu/papers/SteZam10A.pdf, fetched 2026-10-25
