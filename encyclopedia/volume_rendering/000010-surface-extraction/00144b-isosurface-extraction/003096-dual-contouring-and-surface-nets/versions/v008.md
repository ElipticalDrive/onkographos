# Dual Contouring and Surface Nets
## Overview
Dual Contouring and Surface Nets are isosurface extraction methods that place a single vertex inside each grid cell intersecting the isosurface, rather than on cell edges as in Marching Cubes [G]. Dual Contouring preserves sharp features by using Hermite data (intersection points and surface normals) to minimize a Quadratic Error Function (QEF) for vertex placement [G]. Surface Nets simplifies this by abandoning gradient data, using the weighted average of edge intersections for vertex placement, resulting in faster computation and smoother topology at the cost of geometric fidelity for sharp features [G].
## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid, where each cell contains scalar values or occupancy states at its vertices or centers [G]. They generate a mesh by placing a single vertex inside each grid cell intersecting the isosurface, rather than on cell edges [G]. The vertex position is determined either by optimizing a quadratic error function using Hermite data (intersection points and normals) or by averaging edge intersection points [G].
## Subtopics

### Dual Contouring
Dual Contouring is a feature-preserving isosurface extraction method that generates a mesh by placing a single vertex inside each grid cell intersecting the isosurface. It solves the topological ambiguities of Marching Cubes and the loss of sharp features in Surface Nets by using Hermite data (intersection points and surface normals) to minimize a Quadratic Error Function (QEF) for vertex placement. Unlike its siblings, it constructs quadrilateral faces dual to the grid edges where sign changes occur, allowing for sharp crease preservation and non-manifold handling.

### [MLS Projection](823-mls-projection.md)
MLS Projection is an iterative algorithm that projects a query point onto a surface defined by a set of input points and their associated normals (Hermite data) by fitting a local quadratic function. It solves the problem of robustly estimating the surface position and normal at arbitrary locations in the presence of noise or sparse sampling, which is critical for generating high-quality implicit fields in surface reconstruction pipelines. Unlike standard isosurface extraction methods that rely on grid-based scalar values, MLS Projection operates directly on unstructured point sets, using weighted averages of neighbor projections to converge to the implicit surface. It is distinguished from its siblings in the Dual Contouring family by its reliance on local geometric fitting rather than global optimization or grid-based marching, making it suitable for hybrid approaches where grid vertices are projected onto a point-set-defined surface.

### DCX Mesh Extraction via UDF and Marching Cubes
DCX extracts a triangular mesh from a BVH structure by computing an Unsigned Distance Field (UDF) on a regular grid, converting it to a Signed Distance Field (SDF) via flood fill to determine interior regions, and applying Marching Cubes.

### Sparse Dual Marching Cubes
Sparse Dual Marching Cubes generates a quad-based mesh from sparse voxel Signed Distance Fields (SDFs) or scalar fields by placing a dual vertex at the center of each active voxel and connecting them across shared isosurface edges. It differs from standard Marching Cubes by producing quadrilateral topology rather than triangles, and from standard Dual Contouring by using fixed voxel centers as dual vertices instead of optimizing vertex positions via linear systems.

### [Screened Poisson Surface Reconstruction](6315-screened-poisson-surface-reconstruction.md)
Screened Poisson Surface Reconstruction (SPSR) is an optimization-based method that fits a surface directly to a single oriented point cloud without prior training. It solves a Poisson equation to reconstruct a watertight manifold mesh, contrasting with marching cubes which may produce non-watertight results and require threshold tuning. It is particularly suited for converting oriented point clouds, such as those derived from 3D Gaussian splats, into explicit triangle meshes for downstream tasks like physics simulation or rendering.

### Dual Contouring Feature Point Iterative Projection
This method computes the position of a single vertex (the "feature point") inside a voxel cell for Dual Contouring by iteratively projecting a point onto planes defined by intersecting edges and their normals. It solves the problem of finding a vertex that best represents the intersection of multiple surface constraints within a cell, avoiding the sharp corners or artifacts that can arise from simpler centroid-based placements. It differs from [Dual Contouring](778-dual-contouring.md) by using a fixed-iteration heuristic rather than solving a constrained least-squares system, and from [MLS Projection](823-mls-projection.md) by operating on planar constraints derived from edge intersections rather than local surface fitting.

### DCx (Dual Contouring over Expanded Cubes)
DCx is an isosurface extraction method designed to reconstruct zero-level sets from neural Unsigned Distance Functions (UDFs), addressing the lack of sign information inherent in unsigned fields. Unlike standard Dual Contouring, which relies on sign changes to identify active cubes and connect vertices, DCx uses an optimization-based strategy to determine active cubes and operates on 2x2x2 voxel blocks (expanded cubes) with a voxel-to-mesh lookup table to handle sparse, irregular active cube distributions and non-manifold structures. It produces single-layer, intersection-free meshes for both manifold and non-manifold inputs without requiring supervision, avoiding the double-layer entanglement and topological errors common in prior UDF extraction methods.

## Background
Not given in the sources.
## Sources
