# Traversal Acceleration
## Overview
Traversal acceleration refers to techniques that optimize the navigation of hierarchical volume data structures (such as octrees) to skip empty or homogeneous regions, thereby reducing the computational cost of ray casting, surface extraction, and shadow ray calculations [S2, book][S3, unofficial]. It sets itself apart from sibling articles by focusing specifically on the query and navigation logic (e.g., space leaping, bounding box tests) rather than the storage format (e.g., implicit storage, vector-based storage) or the construction algorithm (e.g., JITTree construction) [G].
## Shared principles
All children in this family share the following core mechanisms:
1. **Hierarchical Subdivision:** The 3D domain is recursively divided into sub-volumes (typically octants for octrees, or other branching factors like 64 for Tree64) [G]. Each internal node represents a bounding box, and its children represent the sub-regions [G].
2. **Sparsity via Null Nodes:** Empty or homogeneous regions are represented by null pointers or absence of child nodes, rather than storing zero-value data [G].
3. **Adaptive Resolution:** The depth of the tree is determined by the local detail of the data [G]. Fine details are stored in deep leaves, while large empty areas are represented by shallow internal nodes [G].
4. **Coordinate Mapping:** Spatial positions are mapped to tree paths using coordinate encoding (e.g., Morton/Z-order codes) or relative offsets, enabling traversal from root to leaf based on input ray or query coordinates [G].
## Subtopics

### [Domain-based Octree with Range Bounding Boxes](2806-domain-based-octree-with-range-bounding-boxes.md)
Accelerates fiber surface extraction by organizing tetrahedra into an octree where nodes store Range Bounding Boxes (RBBs) in the function's range space, replacing exact polygon-polygon tests with conservative AABB tests.

### Fast Classification Shear-Warp
- **Definition:** A fast classification shear-warp method that uses a min-max octree and a summed area table to skip transparent voxels, enabling interactive classification [S1].
- **Layout:** Acceleration structures include a min-max octree and a summed area table, implemented as templated classes [S1]. Function signatures include `CompositeIntermediateNearestUnclassified` and `CompositeIntermediateLinearUnclassified` [S1].

### Octree Space Leaping
- **Step:** Build an octree data structure hierarchically containing important regions [S2, book]. For object-order rendering, traverse only nonempty leaf nodes of the octree during rendering [S2, book]. For image-order ray casting, cast rays through leaf nodes, using the regular structure of the octree to quickly step over empty nodes [S2, book].
- **Layout:** The octree structure consists of a root node containing the entire volume, with eight child nodes each representing 1/8 of the volume [S2, book]. Subdivision continues recursively until a node represents a homogeneous region [S2, book].

### Grid-based Shadow Ray Acceleration
- **Definition:** A technique to reduce the number of shadow rays cast in scenes with many light sources by using a grid to store shadow information per voxel [S3, unofficial].
- **Step:** Store shadow status in the grid for each light source per voxel to determine if shadow rays are necessary, thereby avoiding their execution [S3, unofficial].
- **Parameter:** Storage cost is two bits per light source per voxel: one bit indicates the voxel is completely in shadow, and the other indicates nothing blocks the voxel from seeing the light source [S3, unofficial].

## Background
Traversal acceleration in volume rendering has evolved alongside hierarchical data structures. Early techniques like space leaping [S2, book] focused on skipping empty regions using octrees. The introduction of min-max octrees and summed area tables [S1] enabled interactive classification by skipping transparent voxels. More recent developments include grid-based shadow ray acceleration [S3, unofficial] to handle complex lighting by reducing the number of shadow rays cast.
## Sources
[S1] Shear Warp, https://www.cg.tuwien.ac.at/courses/Visualisierung/2002-2003/Beispiel2/2-BrucknerSt-SeemannR/index2.htm, fetched 2026-10-29
[S2] Chapter 7 - Advanced Computer Graphics - VTK, https://examples.vtk.org/site/VTKBook/07Chapter7/, fetched 2026-10-29 (book)
[S3] A Fast Voxel Traversal AlgorithmforRay Tracing, https://devpress.csdn.net/v1/article/detail/102420463, fetched 2026-10-26 (unofficial)
