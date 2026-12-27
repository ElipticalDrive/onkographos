# Tetrahedral representation and traversal
## Overview
Tetrahedral representation and traversal is a family of volume rendering techniques that decompose volumetric data into tetrahedral cells to handle unstructured or irregular grids [G]. It solves the problem of rendering non-Cartesian data (such as finite element meshes or adaptive refinement grids) where standard voxel-based or structured grid methods fail or require excessive sampling [G]. Unlike sibling methods that may rely on voxelization or structured grid approximations, this family projects tetrahedra directly into screen space or traverses them analytically, preserving the geometric fidelity of the underlying mesh [G].

## Shared principles
This family builds on the shared principles of [Cell projection](26-cell-projection.md), which define the primitive representation, projection and subdivision, scalar interpolation, opacity calculation, visibility and sorting, and compositing mechanisms.

## Subtopics

### [Marching Tetrahedrons Algorithm](940-marching-tetrahedrons-algorithm.md)
An iso-surface extraction method that decomposes cubic grid cells into tetrahedra to determine material boundaries. It operates in object space, unlike [Projected Tetrahedra](877-projected-tetrahedra.md) which projects primitives to screen space [G]. It introduces directional ambiguities because a cube cannot be subdivided into tetrahedra symmetrically. Choose this method when extracting isosurfaces from regular grid data is required.

### [Early Tetrahedron Termination](1451-early-tetrahedron-termination.md)
An optimization technique for projected tetrahedra that reduces the number of processed tetrahedra by leveraging a summed-area table (SAT) to accumulate and compare opacity during rendering. It sets itself apart by skipping tetrahedra that are fully occluded by previously rendered layers. Choose this method when rendering large volumes with high opacity to improve performance.

### [Adaptive Delaunay Update](4923-adaptive-delaunay-update.md)
Manages the computational cost of maintaining a Delaunay tetrahedralization during iterative optimization by recomputing the topology periodically rather than continuously. It decouples the frequency of topology changes from attribute updates, balancing rendering speed with geometric accuracy. Choose this method when the underlying point cloud or mesh topology changes dynamically during optimization.

### [Grid-based Traversal](7083-grid-based-traversal.md)
A method for rendering irregular volume data at interactive rates by partitioning the volume into a hierarchical rectilinear grid structure to quickly determine candidate tetrahedra. It avoids explicit connectivity information and instead relies on spatial hashing via a multilevel grid, allowing for on-the-fly iso-surface computation. Choose this method when rendering large unstructured meshes where connectivity traversal is too slow.

### [Parallel Projected Tetrahedra with KD-Tree Partitioning](8767-parallel-projected-tetrahedra-with-kd-tree-partitioning.md)
Enables parallel volume rendering of unstructured tetrahedral grids by partitioning the data using a kd-tree to facilitate a traditional sort-last compositing algorithm. It renders unstructured grids natively without sampling into a regular grid, avoiding oversampling/undersampling issues. Unlike other parallel approaches, it requires no further cell transfer after distribution; only image data is communicated. Choose this method for high-performance parallel rendering of large unstructured datasets.

### [Tetrahedral Mesh Connectivity Encoding](8957-tetrahedral-mesh-connectivity-encoding.md)
Also known as the Basic Cut-Border Machine (CBM), this is a region-growing compression scheme that encodes the connectivity of a tetrahedral mesh by traversing it and emitting opcodes. It solves the problem of efficiently storing and transmitting the topological structure for visualization systems. Unlike global indexing methods, CBM uses local, sequential traversal ensuring unique identification without global coordinate lookups. Choose this method when bandwidth or storage of mesh connectivity is a bottleneck.

### [Delaunay Triangulation for Tetrahedral Representation](9905-delaunay-triangulation-for-tetrahedral-representation.md)
Constructs a surface or volumetric mesh by defining tetrahedra from arbitrarily distributed 3D points, characterized by the empty circumsphere property. It solves the problem of generating a valid tetrahedral representation from unstructured sites, required by methods like [DCCVT](11862-local-convex-hull-lch.md). It is distinguished from [Marching Tetrahedrons Algorithm](940-marching-tetrahedrons-algorithm.md) by generating the mesh from arbitrary point clouds rather than a regular grid. Choose this method when the input data is a set of unstructured points.

### [Neighbor Configuration Lookup Tables](11622-neighbor-configuration-lookup-tables.md)
Provides a constant-time, grid-aware method for determining the spatial relationship between adjacent tetrahedra in a structured tetrahedral grid. It solves the problem of analytic traversal and boundary detection by mapping local topological indices to global neighbor offsets. This method is distinct from [Projected Tetrahedra](877-projected-tetrahedra.md) which rely on rasterization, and [Marching Tetrahedrons Algorithm](940-marching-tetrahedrons-algorithm.md) which uses static lookup tables for scalar field signs. Choose this method for efficient isosurface extraction on structured tetrahedral grids.

### [TetraSDF](11632-tetrasdf.md)
An analytic isosurface extraction framework for neural Signed Distance Functions (SDFs) that represents the SDF as a ReLU Multi-Layer Perceptron (MLP) composed with a multi-resolution tetrahedral positional encoder. It solves the problem of discretization error inherent in sampling-based methods like Marching Cubes by preserving a global Continuous Piecewise Affine (CPWA) structure. Choose this method when extracting exact meshes from neural SDFs is required.

### [Tetrahedral Primitive Representation](12385-tetrahedral-primitive-representation.md)
A family of volume rendering techniques that define specific geometric primitives and transmission protocols for unstructured tetrahedral meshes. It addresses the bandwidth and computational bottlenecks of rendering tetrahedral data by optimizing vertex transmission, silhouette determination, and rasterization state. Choose this method when optimizing the graphics pipeline for tetrahedral primitives.

### [Approximate PT with 2D Texture Mapping](24200-approximate-pt-with-2d-texture-mapping.md)
Renders projected tetrahedra by approximating the volume rendering integral's dependency on ray length $l$ with linear terms, implemented via vertex color modulation, while tabulating the remaining dependencies on front and back scalar values ($s_f, s_b$) into a 2D texture map. It differs from [Marching Tetrahedrons Algorithm](940-marching-tetrahedrons-algorithm.md) by enabling arbitrary (non-linear) transfer functions through hardware-accelerated 2D texturing. Choose this method when hardware-accelerated rendering with complex transfer functions is needed.

## Background
The tetrahedral representation approach originated as a solution for rendering unstructured grids, which are common in scientific computing (e.g., finite element analysis) [G]. Early work focused on projecting tetrahedra to screen space to handle the irregular topology of unstructured meshes [G]. The method has evolved to include parallel implementations using kd-trees for load balancing, compression techniques for mesh connectivity, and integration with neural networks for SDF representation [G]. It is widely used in scientific visualization, medical imaging, and engineering simulation post-processing where data is naturally unstructured [G].

## Sources
