# Surface extraction
## Overview
Surface extraction converts discretized volume data into an explicit polygonal mesh representation, typically consisting of triangles or quads . It solves the problem of visualizing internal structures or material boundaries that are obscured by opacity in direct volume rendering, enabling the use of standard surface rendering techniques such as z-buffering and Phong shading . This family is distinguished from direct volume rendering by generating an intermediate geometric representation rather than rendering the volume data directly .

## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid (Cartesian, octree, or tetrahedral) where each cell contains scalar values or occupancy states at its vertices or centers [G]. The core mechanism involves traversing the grid cells and evaluating the data to determine which parts of the domain constitute the surface [G].

1.  **Domain Traversal**: The algorithm iterates over the volume data structure [G]. For regular grids, this often involves checking each cell or voxel [G].
2.  **Surface Determination**: A criterion is applied to identify surface locations [G]. In [Isosurface extraction](30-isosurface-extraction.md), this involves comparing scalar values against a threshold (isovalue) to detect sign changes or equality . In [Blocky meshing](31-blocky-meshing.md), this involves checking occupancy states or material IDs to identify exposed boundaries .
3.  **Primitive Generation**: Geometric primitives (vertices, edges, faces) are generated based on the determined surface locations [G].
4.  **Mesh Coherence**: Adjacent primitives are merged or connected to form a coherent mesh, often requiring vertex merging to avoid duplicates and ensure watertightness [G].

## Subtopics

### [Isosurface extraction](30-isosurface-extraction.md)
Converts a discretized scalar field into an explicit polygonal mesh representing the boundary where the scalar value equals a specific threshold, known as the isovalue. Unlike [Blocky meshing](31-blocky-meshing.md), which produces voxel-aligned blocky approximations, isosurface extraction methods generally aim for smooth, continuous surfaces by interpolating between grid points. Choose this method when visualizing internal structures or material boundaries requiring smooth shading and standard surface rendering techniques.

### [Blocky meshing](31-blocky-meshing.md)
Generates a triangle mesh from a voxel chunk by iterating over each block, determining which of its six faces are exposed (adjacent to empty space or chunk boundary), and generating a quad for each exposed face. It preserves the exact voxel grid geometry, resulting in a blocky, stair-stepped appearance. It is distinguished from optimized meshing methods like [Greedy face merging](8935-greedy-face-merging.md) by typically generating non-shared vertices for each face, resulting in a dense but simple mesh that avoids complex UV mapping or vertex sharing logic [G]. Choose this method for visualizing segmented 3D structures or binary volume data where computational simplicity and exact grid alignment are prioritized over surface smoothness.

## Background
Not given in the sources.

## Sources
Not given in the sources.
