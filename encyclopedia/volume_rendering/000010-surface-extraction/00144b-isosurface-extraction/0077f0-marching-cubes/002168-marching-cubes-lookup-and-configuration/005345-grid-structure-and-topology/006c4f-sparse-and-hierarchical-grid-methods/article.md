# Sparse and Hierarchical Grid Methods


## Overview
Sparse and Hierarchical Grid Methods extract isosurfaces from data structures that are not uniform, such as sparse voxel grids or adaptive mesh refinement (AMR) trees, addressing the memory and computational inefficiency of applying standard Marching Cubes to dense, uniform grids [G]. Unlike [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) which assumes a dense, regular topology, these methods adapt the extraction topology to handle missing voxels, varying resolutions, or hierarchical transitions, often using dual-based approaches or specialized transition cells to maintain manifold connectivity [G].

## Shared principles
Builds on [Marching Cubes Lookup and Configuration](2518-marching-cubes-lookup-and-configuration.md) [G].

## Subtopics

### [Sparse Dual Marching Cubes](3801-sparse-dual-marching-cubes.md)
Sparse Dual Marching Cubes extracts a quad-based mesh from sparse voxel Signed Distance Fields (SDFs) by generating a dual vertex at the center of each active voxel and connecting these vertices across shared Marching Cubes edges. Unlike primal Marching Cubes which outputs a triangle mesh from voxel corners, this method produces a quadrilateral mesh directly from the dual graph of the voxel grid. It operates on a sparse set of active voxels identified by integer coordinates. It supports two input modes: pre-computed corner values for each voxel, or a sparse list of point values (SDFs) from which corner values are gathered. See [Sparse Dual Marching Cubes](3801-sparse-dual-marching-cubes.md).

### [Dual Marching Cuboids](11163-dual-marching-cuboids.md)
Dual Marching Cuboids is a surface extraction method that generates axis-aligned cuboids from a voxel grid, merging adjacent cuboids to reduce polygon count while preserving the Marching Cubes topology at boundaries. It operates by identifying 'cuboids' (initially 1x1x1 cubes) at seed cells, determining their topology via Marching Cubes cases, interpolating vertex positions based on the cell's axis orientation, and merging adjacent cuboids to reduce polygon count before triangulation. It sets itself apart from standard Marching Cubes by producing a mesh composed of merged rectangular prisms rather than individual triangles per cell, and from Sparse Dual Marching Cubes by explicitly handling the growth and merging logic of these cuboids in a single pass over seed cells. See [Dual Marching Cuboids](11163-dual-marching-cuboids.md).

### [Hypertree Grid Isocontouring](18933-hypertree-grid-isocontouring.md)
Hypertree Grid Isocontouring is a method for generating isocontours on hypertree grids (adaptive mesh refinement with rectilinear geometry) using a dual-based approach. It solves the problem of extracting surfaces from adaptive grids without the prohibitive memory and time costs associated with subdividing general polyhedral cells into simplices. Unlike standard Marching Cubes which operates on primal vertices, this method operates on dual cells, allowing it to handle the hierarchical and potentially non-convex topology of hypertree grids efficiently. See [Hypertree Grid Isocontouring](18933-hypertree-grid-isocontouring.md).

### [Transvoxel (Transition Cell)](20442-transvoxel-transition-cell.md)
Transvoxel is a surface extraction method designed to fill geometric holes that arise at the boundaries between different levels of detail (LOD) in hierarchical volume rendering. It replaces voxels located along a lower-resolution LOD boundary with a specialized "transition cell" geometry that bridges the gap to higher-resolution neighbors. Unlike standard Marching Cubes which assumes uniform voxel spacing, Transvoxel adapts the cell topology to handle the discontinuity in resolution, ensuring manifold connectivity across LOD transitions. See [Transvoxel (Transition Cell)](20442-transvoxel-transition-cell.md).

### Adaptive Marching Cubes with Crack Patching
A scheme to apply the MC algorithm to cell-centered AMR data by patching cracks in an isosurface with an appropriate triangulation [S1, unofficial]. It leads to non-manifold (not locally flat) surfaces when applied to cracks resulting from a finer level resolving an ambiguity in the coarser level, and produces small triangles that reduce the quality of the isosurface triangulation [S1, unofficial].

### Marching Cubes on Continuation Cells
A contouring method that reconstructs the swept volume surface from sparse continuation cells using linear interpolation of signed distance values at cell corners [S2, unofficial]. It triangulates each cell independently based on the sign changes of the cell values CS [S2, unofficial]. Marching Cubes is the default contouring method because it is cleaner, faster, and scales to finer epsilon values compared to Dual Contouring [S2, unofficial].

## Background
Adaptive Marching Cubes with Crack Patching was introduced by Shu, Zhou & Kankanhalli (1995) as an implementation for adaptive mesh refinement data, proposing to patch cracks in an isosurface by filling them with an appropriate triangulation [S1, unofficial]. Shekhar et al. (1996) developed a multi-resolution MC approach that removes cracks by adjusting the additional finer-level triangulation vertices to coincide with the line-segment approximation in the coarse level [S1, unofficial]. Westermann, Kobbelt & Ertl (1999) modified this approach by adjusting replacing triangles in the coarse cell by a triangle fan that matches up with the polyline in the finer level [S1, unofficial]. These approaches fail if a crack results from the resolution of an ambiguous face in the finer level [S1, unofficial]. Visualization tools, including ParaView and VisIt, simply ignore cracks in the isosurface [S1, unofficial]. Alternatively, techniques developed for other (most commonly Octree-based) multiresolution data representations are used [S1, unofficial].

Marching Cubes on Continuation Cells is used in the context of swept volume reconstruction, where it is validated analytically against dual contouring [S2, unofficial]. It is noted that Marching Cubes triangulates each cell independently, which is sufficient for the thin ~1-cell surface shell of continuation cells, whereas Dual Contouring requires four cells around a sign-change edge [S2, unofficial].

## Sources
[S1] Visualization of Scalar Adaptive Mesh Refinement Data, https://digital.library.unt.edu/ark:/67531/metadc901373/?q=adaptive mesh refinement visualization ray casting, fetched 2026-10-28 (unofficial)
[S2] Python bindings (nanobind) with zero-overhead numba.cfunc transform, https://github.com/alecjacobson/swept-volumes/pull/1, fetched 2026-10-26 (unofficial)
