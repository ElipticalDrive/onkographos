# Octree Data Structure

Also called: CGAL::Octree, CGAL::Orthtree, RFVoxelOctree, RFVoxelOctreeNode, Voxel Octree Data Structure

## Overview
The Octree Data Structure partitions 3D space into a hierarchical grid of voxels [S1, unofficial][S2]. Internal nodes branch into eight children, while leaf nodes represent either occupied voxels or empty space [S1, unofficial]. It is distinguished from sibling methods by its specific memory layout for spatial traversal and its support for isosurfacing algorithms like Marching Cubes [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 3D points or a bounding volume definition.
*   **Output:** A tree structure where nodes contain spatial metadata and pointers to children.

**Data Structures:**
The structure is implemented in two primary variants: the RFVoxelOctree (custom implementation) and CGAL::Orthtree (CGAL library implementation) [S1, unofficial][S2].

1.  **RFVoxelOctreeNode Layout [S1, unofficial]:**
    *   `m_pkChildren[8]`: Array of 8 pointers to child nodes.
    *   `m_kBuildAabb`: Axis-Aligned Bounding Box (RFAABB3i) for construction bounds.
    *   `m_kWorldAabb`: Axis-Aligned Bounding Box (RFAABB3d) in world coordinates.
    *   `m_eNodeType`: Enum indicating node type: `NT_INTERNAL`, `NT_EMPTY_LEAF`, or `NT_LEAF`.
    *   `m_fDistanceToSurface`: Double-precision distance metric to the nearest surface (used for empty leaves).

2.  **RFVoxelOctree Container Layout [S1, unofficial]:**
    *   `m_pkRoot`: Pointer to the root node.
    *   `m_kDataDimension`: 3D integer vector (RFVector3i) defining the grid dimensions.
    *   `m_kOctreeOrigin`: 3D double vector (RFVector3d) defining the origin.
    *   `m_fVoxelSize`: Physical size of a single voxel unit (default 1.0f) [S1, unofficial].
    *   `m_uiOctreeDim`: Total dimension of the voxel grid (assumed cubic) [S1, unofficial].
    *   `m_uiOctreeDepth`: Derived as $\log_2(m\_uiOctreeDim)$ [S1, unofficial].
    *   `m_uiNumberOfNodes`: Total count of nodes.
    *   `m_uiNumberOfLeafs`: Count of leaf nodes.
    *   `m_uiNumberOfEmptyLeafs`: Count of empty leaf nodes.
    *   `m_uiNumberOfInternalNodes`: Count of internal nodes.

3.  **CGAL::Orthtree Definition [S2]:**
    *   Defined as `CGAL::Orthtree< Orthtree_traits_point< GeomTraits, PointRange, PointMap, cubic_nodes, 3 > >` [S2].

**Algorithm Steps:**
1.  **Initialization:** Define the bounding box and voxel size. Set `m_fVoxelSize` (default 1.0f) and `m_uiOctreeDim` [S1, unofficial].
2.  **Construction:** Recursively subdivide the bounding volume into eight octants [G]. Leaf nodes represent occupied voxels, while empty leaf nodes retain a surface distance metric [S1, unofficial].
3.  **Traversal:** Support iteration over leaf nodes using `CGAL::Orthtrees::Leaves_traversal` [S2].
4.  **Export:** Dump the structure to polylines via `octree.dump_to_polylines(oo)` for visualization or further processing [S2].

**Parameters:**
*   `m_fVoxelSize`: Physical size of a voxel. Default: 1.0f [S1, unofficial].
*   `m_uiOctreeDim`: Total grid dimension. Depth is $\log_2(m\_uiOctreeDim)$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Cracks:** If nodes are split with uniform size around the surface but varying depths exist near the isosurface, the resulting mesh exhibits cracks at boundaries where octree levels are discontinuous [S2].
*   **Empty Leaves:** Empty leaf nodes must retain a surface distance metric to support potential surface extraction [S1, unofficial].

## Subtopics

### [Structured Point Cloud Octree](13087-structured-point-cloud-octree.md)
An acceleration structure for neural fields using a compact, batch-friendly tensor format optimized for GPU execution, differing from standard implementations by storing topology for high-throughput ray tracing.

### [Octree Based Voxel Model](20791-octree-based-voxel-model.md)
A method discretizing 3D product assemblies into voxels using leaf nodes as subdivision conditions to achieve user-defined resolution, preferred when the modeled space ratio is up to 30 percent.

### [LiDAR-Gaussian Initialization](21286-lidar-gaussian-initialization.md)
Initializes 3D Gaussian splats from LiDAR data using size-adaptive voxel subdivision based on surface thickness indicators and deriving covariances from local point distribution eigenstructure.

### Octree-based Preprocessing for Indexed Points
A preprocessing method to compute indexed points volumes using an octree to reduce computation time for datasets with large homogeneous regions [S3]. It uses a subdivision threshold `ts` (typical 0.02 or 0.03) and an eigenvector interpolation threshold `te` (typical 0.01) [S3]. The neighborhood size for local fitting defaults to 7x7x7 voxels [S3]. It is not ideal for very noisy data because hierarchical construction takes longer than per-voxel implementation [S3].

### Octree Construction and Update Strategy
A strategy where the octree is constructed once after structure from motion using dense point cloud locations $p_m$, as locations do not update during inverse rendering [S4]. Moment attributes $\widehat{b}_t$ are updated twice per iteration: once at the start (after gradient steps) and once at the end (during backpropagation) [S4]. This avoids the overhead of updating the tree after each gradient operation [S4].

## Operating characteristics
*   **Time Complexity:** Primal queries have logarithmic complexity $O(\log n)$ [S4]. However, naive adjoint queries using automatic differentiation result in linear complexity $O(n)$ because differentiated attributes depend on all successor leaf nodes [S4]. A two-stage backpropagation scheme maintains logarithmic complexity for adjoint queries [S4].
*   **Memory Complexity:** Depends on the sparsity of the point cloud [G].
*   **Performance:** For the Isabel dataset ($500^2 \times 100 \times 5$), octree preprocessing took 4605.2s ($ts=0.03$) versus 16844.9s for per-voxel [S3]. For the BraTS dataset ($240^2 \times 155 \times 4$), octree preprocessing took 3583.2s ($ts=0.03$) versus 6876.3s for per-voxel [S3].
*   **Strengths:** Effective for datasets with large homogeneous regions [S3].
*   **Limitations:** Not ideal for very noisy data due to longer hierarchical construction times compared to per-voxel methods [S3].

## Background
The development of the CGAL::Orthtree package started during the 2022 Google Summer of Code, with contributions from Julian Stahl, mentored by Daniel Zint and Pierre Alliez, providing implementations of Marching Cubes, Topologically Correct Marching Cubes, and Dual Contouring [S2].

## Sources
[S1] itsyouyi/Voxelizer, https://github.com/itsyouyi/Voxelizer, fetched 2026-10-27 (unofficial)
[S2] 3D Isosurfacing, https://doc.cgal.org/latest/Isosurfacing_3/index.html, fetched 2026-10-29
[S3] Continuous Indexed Points for Multivariate Volume Visualization, https://doi.org/10.26599/cvm.2025.9450496, fetched 2026-10-26
[S4] 3D Reconstruction with Fast Dipole Sums, https://doi.org/10.1145/3687914, fetched 2026-10-28
