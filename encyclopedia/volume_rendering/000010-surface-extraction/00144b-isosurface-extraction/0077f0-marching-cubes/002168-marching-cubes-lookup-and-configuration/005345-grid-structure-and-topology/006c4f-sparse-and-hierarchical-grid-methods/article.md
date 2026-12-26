# Sparse and Hierarchical Grid Methods


## Overview
Sparse and Hierarchical Grid Methods extract isosurfaces from data structures that are not uniformly dense, such as sparse voxel grids or adaptive mesh refinement (AMR) trees, by adapting the topology of surface extraction to handle missing data or varying resolution levels [S1, unofficial]. They differ from standard [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) by replacing uniform cell processing with sparse lookups or hierarchical traversal.

## Shared principles
The family relies on the mechanism, terms, and math defined in the parent [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G].

## Subtopics

### [Sparse Dual Marching Cubes](3801-sparse-dual-marching-cubes.md)
Extracts an iso-surface mesh from sparse voxel Signed Distance Fields (SDFs) or scalar grids, generating a quad-based mesh rather than a triangle mesh. It differs from standard Marching Cubes by placing vertices at voxel centers (dual vertices) and connecting them across shared edges where the isosurface crosses, resulting in a topology that respects the dual grid structure. Choose this method when working with sparse SDFs and requiring a quad-dominant mesh.

### [Dual Marching Cuboids](11163-dual-marching-cuboids.md)
Generates axis-aligned cuboids from a voxel grid, merging adjacent cuboids to reduce polygon count while preserving the Marching Cubes topology at boundaries. It sets itself apart from standard Marching Cubes by producing a mesh composed of merged rectangular prisms rather than individual triangles per cell. Choose this method when the input data is highly structured and voxel-aligned, and polygon reduction is a priority.

### [Hypertree Grid Isocontouring](18933-hypertree-grid-isocontouring.md)
Generates isocontours on hypertree grids (adaptive mesh refinement with rectilinear geometry) using a dual-based approach to avoid the prohibitive memory and time costs of subdividing general polyhedra into simplices. It distinguishes itself by handling level-of-detail boundaries via recursive traversal guided by sign arrays rather than transition cells, unlike [Transvoxel (Transition Cell)](20442-transvoxel-transition-cell.md). Choose this method for AMR data where the grid hierarchy is explicit and non-uniform.

### [Transvoxel (Transition Cell)](20442-transvoxel-transition-cell.md)
Fills geometric holes at Level of Detail (LOD) boundaries in sparse hierarchical grids by replacing voxels along a lower-resolution LOD boundary with a hybrid cell that bridges the gap between coarse and fine grids. Unlike standard Marching Cubes, which assumes a uniform grid, Transvoxel adapts the topology to handle the discontinuity in sampling density, ensuring a watertight mesh without manual hole-filling. Choose this method when rendering hierarchical grids with abrupt resolution changes.

### Adaptive Marching Cubes with Crack Patching
A scheme to apply the MC algorithm to cell-centered AMR data by patching cracks in an isosurface with an appropriate triangulation [S1, unofficial]. It leads to non-manifold (not locally flat) surfaces when applied to cracks resulting from a finer level resolving an ambiguity in the coarser level [S1, unofficial]. It also produces small triangles that reduce the quality of the isosurface triangulation [S1, unofficial].

### Marching Cubes on Continuation Cells
A contouring method that reconstructs the swept volume surface from sparse continuation cells using linear interpolation of signed distance values at cell corners [S2, unofficial]. It triangulates each cell independently based on the sign changes of the cell values [S2, unofficial]. Marching Cubes is the default contouring method because it is cleaner, faster, and scales to finer epsilon values compared to Dual Contouring [S2, unofficial].

## Background
The concept of adaptive marching cubes was introduced by Shu, Zhou & Kankanhalli (1995), who proposed patching cracks in an isosurface by filling them with an appropriate triangulation [S1, unofficial]. Shekhar et al. (1996) developed a multi-resolution MC approach that removes cracks by adjusting the additional finer-level triangulation vertices to coincide with the line-segment approximation in the coarse level [S1, unofficial]. Westermann, Kobbelt & Ertl (1999) modified this approach by replacing triangles in the coarse cell by a triangle fan that matches up with the polyline in the finer level [S1, unofficial]. All these approaches fail if a crack results from the resolution of an ambiguous face in the finer level [S1, unofficial].

## Sources
[S1] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
[S2] Python bindings (nanobind) with zero-overhead numba.cfunc transform, https://github.com/alecjacobson/swept-volumes/pull/1, fetched 2026-10-26 (unofficial)
