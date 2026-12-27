# Topology-Preserving and Combinatorial Methods


## Overview
This family extracts isosurfaces by enforcing global or local topological constraints (manifoldness, convexity, minimal area) rather than relying solely on local geometric interpolation [G]. It solves the ambiguity and topological errors (non-manifold edges, disconnected components) inherent in standard local methods like [Marching Cubes](30-isosurface-extraction.md) [G]. Unlike [Marching Cubes](30-isosurface-extraction.md) which uses fixed lookup tables, these methods use optimization, decision trees, or combinatorial topology to ensure the output mesh is a valid 2-manifold with specific topological properties [G].

## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid (Cartesian, octree, or tetrahedral) where each cell contains scalar values or occupancy states at its vertices or centers [G]. They share the goal of producing a two-manifold mesh [G]. They differ from [Dual Contouring and Surface Nets](6319-dual-contouring-and-surface-nets.md) by not necessarily optimizing vertex positions for geometric error, but rather for topological consistency or combinatorial optimality [G].

## Subtopics

### [Minimal Area Triangulation for Polygons](859-minimal-area-triangulation-for-polygons.md)
Converts complex 3D isopolygons into minimal-area triangle meshes using dynamic programming on tables $M(i,j)$ and $K(i,j)$. The recurrence $M(i, j) = \min_{k \in (j, i)} \{ M(i, k) + M(k, j) + A(i, j, k) \}$ finds the global optimum for triangulation. It handles cofacial vertices via fan triangulation from the centroid to avoid face artifacts. Choose when minimizing visual artifacts on non-convex isopolygons (e.g., octree nodes) is critical.

### [Convex Contouring with Decision Trees](1201-convex-contouring-with-decision-trees.md)
Generates topologically consistent surfaces with local convexity by using pre-computed decision trees to select triangulations based on corner values. It ensures negative space inside each cell is convex, enabling fast collision detection. Uses a 4-point test to eliminate invalid triangulations, with optimized decision tree depths of 1, 3, and 5 for patch lengths 4, 5, and 6 respectively. Average 1.88 tests per patch. Choose when collision detection or convexity guarantees are required.

### [Isosurface Extraction with Topological Optimization](2132-isosurface-extraction-with-topological-optimization.md)
Extracts a triangle mesh by optimizing global topological properties (triangle count, genus, connected components) rather than local disambiguation rules. Resolves ambiguities in X-faces (alternating corners) and X-cubes (multiple loops) using an X-face graph and Merge Tree to ensure a two-manifold mesh. Choose when topological correctness (e.g., genus minimization) is more important than local geometric fidelity.

### [Digital Surface Extraction via Khalimsky Space](3937-digital-surface-extraction-via-khalimsky-space.md)
Extracts a boundary surface from a digital image by constructing a Khalimsky space and defining a digital set based on intensity thresholds. Guarantees a combinatorial manifold structure through topological adjacency rules (interior/exterior surfel connectivity) rather than geometric interpolation. Handles voxel center ambiguity by applying a $+0.5$ offset during embedding. Choose when working with binary/thresholded digital images requiring strict topological validity.

#### Topology-Preserving Isosurface Extraction
Builds a multiresolution ICM representation using hierarchical or selective clustering algorithms [S1, unofficial]. Extracts topology-preserved isosurfaces under various error thresholds and uses a dynamic, topology-preserving vertex refinement/collapse framework for level-of-detail rendering [S1, unofficial].

## Background
The concept of preserving topological features during simplification and extraction has been explored in multiresolution modeling [S1, unofficial]. The ICM representation allows for topology-preserved isosurface extraction and solid modeling using CSG operations [S1, unofficial].

## Sources
[S1] Multiresolution isosurface modeling and rendering, https://openalex.org/W2534430728, fetched 2026-10-26 (unofficial)
