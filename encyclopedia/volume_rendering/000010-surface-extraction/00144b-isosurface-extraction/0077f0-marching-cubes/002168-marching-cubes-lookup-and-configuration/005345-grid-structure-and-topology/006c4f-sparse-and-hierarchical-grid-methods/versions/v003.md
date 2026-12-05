# Sparse and Hierarchical Grid Methods
## Overview
Sparse and Hierarchical Grid Methods extract isosurfaces from large, sparse, or adaptively refined datasets by skipping empty regions and resolving topological ambiguities at level-of-detail boundaries [G]. Unlike [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md), which assumes a dense uniform grid, these methods use sparse hashes, octrees, or hypertrees to traverse only active cells [G]. They differ from [Dual Grid Isosurface Extraction](10271-dual-grid-isosurface-extraction.md) by operating on primal grid topology or simple dual vertex placement rather than optimizing vertex positions via quadratic error functions, and from [Dual-Grid Non-Manifold Contouring](14936-dual-grid-non-manifold-contouring.md) by focusing on manifold surface generation through hierarchical traversal or sparse edge grouping [G].

## Shared principles
Builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) for the precomputed lookup tables, case index calculation, and ambiguity handling [G]. The family relies on a consistent vertex ordering and edge indexing scheme to map discrete scalar values to continuous surface geometry [G].

Key shared mechanisms include:
1. **Sparsity/Hierarchy Exploitation:** The algorithm does not iterate over all possible grid cells [G]. Instead, it traverses a sparse data structure (hash map of active voxels, tree of coarse/leaf nodes) to identify only those cells that intersect the isosurface [G].
2. **Dual or Primal Vertex Placement:** In sparse methods, dual vertices are often placed at voxel centers (e.g., Sparse Dual Marching Cubes) or interpolated along edges [G]. In hierarchical methods, traversal logic determines which cells require processing based on sign changes between neighbors or within a descent [G].
3. **Edge Grouping or Tree Traversal:** Sparse methods group active edges by global coordinates to form quads or triangles across shared boundaries [G]. Hierarchical methods use a truth array or sign array to recursively process tree nodes, ensuring that boundary conditions between different resolution levels or coarse/leaf nodes are handled correctly [G].
4. **Topology Consistency:** All methods must ensure that the resulting mesh is manifold [G]. This often requires special handling for boundary cases (missing neighbors in sparse grids) or ambiguous faces (in adaptive grids) [G].

## Subtopics

### [Sparse Dual Marching Cubes](3801-sparse-dual-marching-cubes.md)
Sparse Dual Marching Cubes extracts a quad-based mesh from sparse voxel Signed Distance Fields (SDFs) or scalar fields by placing dual vertices at voxel centers and connecting them across shared marching cube edges. It differs from standard Dual Contouring by using a fixed dual vertex position (the voxel center) rather than optimizing vertex positions via quadratic error functions, and from standard Marching Cubes by outputting quads instead of triangles. It is chosen when the input is a sparse set of voxels and a quad-based output is desired for efficiency or compatibility with specific rendering pipelines.

### [Dual Marching Cuboids](11163-dual-marching-cuboids.md)
Dual Marching Cuboids is a surface extraction method that generates axis-aligned cuboids from a voxel grid, merging adjacent cuboids to reduce polygon count while preserving the Marching Cubes topology at boundaries. It operates by identifying 'cuboids' (initially 1x1x1 cubes) at seed cells, determining their topology via Marching Cubes cases, interpolating vertex positions based on the cell's axis orientation, and merging adjacent cuboids to reduce polygon count before triangulation. It sets itself apart from standard Marching Cubes by producing a mesh composed of merged rectangular prisms rather than individual triangles per cell. It is chosen when the input is a dense voxel grid and significant polygon reduction is required without complex optimization.

### [Hypertree Grid Isocontouring](18933-hypertree-grid-isocontouring.md)
Hypertree Grid Isocontouring is a surface extraction method for adaptive mesh refinement (AMR) data with rectilinear geometry, specifically designed for hypertree grids. It solves the problem of efficiently generating isocontours on general polyhedral cells without the prohibitive memory and time costs associated with subdividing polyhedra into simplices. Unlike [Sparse Dual Marching Cubes](3801-sparse-dual-marching-cubes.md) which operates on structured sparse grids, this method leverages the hierarchical tree structure to pre-select cells requiring processing, using a dual-based approach to generate the isosurface directly from the primal grid topology. It is chosen for AMR data where the grid structure is a hypertree and efficient traversal is critical.

### Adaptive Marching Cubes with Crack Patching
- **Definition:** A scheme to apply the MC algorithm to cell-centered AMR data by patching cracks in an isosurface with an appropriate triangulation [S1, unofficial].
- **Pitfall:** Leads to non-manifold (not locally flat) surfaces when applied to cracks resulting from a finer level resolving an ambiguity in the coarser level [S1, unofficial]. Produces small triangles that reduce the quality of the isosurface triangulation [S1, unofficial].

### Marching Cubes on Continuation Cells
- **Definition:** A contouring method that reconstructs the swept volume surface from sparse continuation cells using linear interpolation of signed distance values at cell corners [S2, unofficial].
- **Step:** Triangulate each cell independently based on the sign changes of the cell values CS [S2, unofficial].
- **Comparison:** Marching Cubes is the default contouring method because it is cleaner, faster, and scales to finer epsilon values compared to Dual Contouring [S2, unofficial].

### [Transvoxel (Transition Cell)](20442-transvoxel-transition-cell.md)
- **Definition:** A transition cell used to fill holes generated from LOD transitions by replacing voxels along a lower resolution LOD boundary [G].
- **Step:** Replace any voxel along a lower resolution LOD boundary with $1 + N$ transvoxels, where $N$ is the number of sides surrounded by higher resolution LOD [G]. The original voxel generates triangle vertices like normal but takes up half the space in the dimension of the LOD boundary [G]. The other half is filled by the transvoxel [G]. Use transvoxel tables to generate triangle vertices, identical to the process for Modified Marching Cubes [G].
- **Layout:** A transvoxel consists of 13 points: 9 points along the higher resolution LOD face and 4 along the lower resolution LOD face [G]. The 4 points along the lower resolution LOD face share isovalues with the 4 corners of the higher resolution LOD face [G].

## Background
Early work by Shu, Zhou & Kankanhalli (1995) introduced adaptive marching cubes and crack patching for AMR data [S1, unofficial]. Shekhar et al. (1996) and Westermann, Kobbelt & Ertl (1999) developed approaches to remove cracks by adjusting vertices or using triangle fans [S1, unofficial]. The concept of Transvoxels was introduced by Eric Lengyel to handle LOD transitions in voxel-based rendering [G].

## Sources
[S1] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
[S2] Python bindings (nanobind) with zero-overhead numba.cfunc transform, https://github.com/alecjacobson/swept-volumes/pull/1, fetched 2026-10-26 (unofficial)
