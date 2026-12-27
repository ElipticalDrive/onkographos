# Octree and Hierarchical Grid Traversal
## Overview
This family extends Dual Contouring to hierarchical spatial structures (octrees, k-d trees) to enable multi-resolution representation and efficient processing of sparse domains [G]. Unlike uniform grid methods, it adapts resolution locally, allowing for Level of Detail (LOD) generation and crack-free connectivity between cells of varying sizes without external stitching algorithms like Transvoxel [G, Dual Contouring on Octree](4469-dual-contouring-on-octree.md). It sets itself apart from siblings by explicitly managing the topology and vertex merging across different subdivision depths using mechanisms such as Disjoint Set Union (DSU) or minimal-edge traversal logic [G, Isomesh Octree Build and Clustering](4984-isomesh-octree-build-and-clustering.md), [Dual Contouring on Octree](4469-dual-contouring-on-octree.md).

## Shared principles
All methods in this family operate on a discretized domain represented by a spatial hierarchy, where leaf nodes correspond to grid cells of potentially varying sizes [G]. They generate a mesh by placing a single vertex inside each leaf cell intersecting the isosurface, determined by minimizing a Quadratic Error Function (QEF) constructed from Hermite data (intersection points and normals) on the cell's edges [G]. The QEF minimization is defined as:
$$ \mathbf{v} = \arg \min_{\mathbf{x}} \sum_{i} (\mathbf{n}_i \cdot (\mathbf{x} - \mathbf{p}_i))^2 $$
where $\mathbf{n}_i$ is the surface normal and $\mathbf{p}_i$ is the intersection point for the $i$-th Hermite data entry [G]. Connectivity is established by traversing the hierarchy and generating triangles along shared boundaries (faces/edges) between adjacent nodes, ensuring manifold continuity even when adjacent leaves have different subdivision depths [G].

## Subtopics

### [Dual Contouring on Octree](4469-dual-contouring-on-octree.md)
Produces crack-free meshes from signed octrees by constructing vertices at cell boundaries via QEF minimization and generating triangles along minimal edges. It differs from siblings by enforcing a single vertex per leaf cell and handling variable-sized cells directly, whereas clustering variants allow multiple vertices per cell. Choose this for static, high-fidelity meshes requiring free LOD without seam-stitching [G].

### [Isomesh Octree Build and Clustering](4984-isomesh-octree-build-and-clustering.md)
Generates triangular meshes from implicit functions over an octree by recursively building the tree and clustering vertices using DSU and QEF solvers. It sets itself apart by explicitly handling "skirt" recalculation for LOD updates and merging vertices across different subdivision levels. Choose this for dynamic scenes or applications requiring efficient multi-resolution mesh updates and material property preservation [G].

### [Manifold Dual Contouring with Adaptive Grids](22907-manifold-dual-contouring-with-adaptive-grids.md)
Constructs two-manifold meshes from implicit scalar fields using adaptive spatial hierarchies (k-d trees or octrees) and QEF minimization. It solves the problem of generating watertight meshes from complex surfaces while allowing error-controlled simplification, particularly for thin structures. Choose this when manifold connectivity is critical and the domain requires adaptive resolution to handle complex topology or thin features efficiently [G].

## Background
The integration of dual contouring with hierarchical grids originated from the need to overcome the limitations of uniform grids, such as excessive polygon counts on flat surfaces and the complexity of stitching cracks between different resolution levels [G]. Early work by Ju et al. established the QEF-based vertex placement [G]. Subsequent developments introduced octree-based traversal strategies to handle variable cell sizes without external patching [G]. The use of Disjoint Set Union (DSU) for vertex clustering across hierarchy levels was introduced to facilitate efficient LOD management and multi-resolution mesh generation [G]. These methods are widely used in computer graphics for high-quality surface reconstruction from point clouds and implicit fields, particularly in applications requiring adaptive refinement and real-time rendering [G].

## Sources
