# Greedy face merging


## Overview
Greedy face merging is a surface extraction technique that converts a discretized voxel volume into an optimized triangle mesh by merging adjacent, coplanar faces of identical material into maximal axis-aligned rectangles (quads) [G]. It solves the problem of excessive vertex counts and draw calls inherent in naive per-voxel rendering, where every visible face of every voxel generates geometry [G]. Unlike simple face culling, which only removes hidden faces but leaves individual unit quads, Greedy Meshing actively merges contiguous blocks of identical material into larger primitives, reducing vertex and triangle counts by 10–20x in typical terrain scenarios [G]. It differs from smooth surface extraction methods like Marching Cubes by preserving the sharp, discrete, axis-aligned boundaries characteristic of voxel-based worlds [G].

## Shared principles
All methods in this family operate on a discretized domain, typically a regular grid (Cartesian, octree, or tetrahedral) where each cell contains scalar values or occupancy states at its vertices or centers [G]. The core mechanism involves traversing the grid cells and evaluating the data to determine which parts of the domain constitute the surface [G].
1. **Domain Traversal**: The algorithm iterates over the volume data structure [G]. For regular grids, this often involves checking each cell or voxel [G].
2. **Surface Determination**: A criterion is applied to identify surface locations [G]. In [Isosurface extraction](30-isosurface-extraction.md), this involves comparing scalar values against a threshold (isovalue) to detect sign changes or equality [G]. In [Blocky meshing](31-blocky-meshing.md), this involves checking occupancy states or material IDs to identify exposed boundaries [G].
3. **Primitive Generation**: Geometric primitives (vertices, edges, faces) are generated based on the determined surface locations [G].
4. **Mesh Coherence**: Adjacent primitives are merged or connected to form a coherent mesh, often requiring vertex merging to avoid duplicates and ensure watertightness [G].

## Subtopics

### [Voxel Mesh Generation (Run-based Greedy Meshing)](3127-voxel-mesh-generation-run-based-greedy-meshing.md)
A CPU-based algorithm that extends the 2D greedy approach to 3D chunks, optimizing for generation speed over minimal triangle count by using a linear scan with a `done` mask. Choose this method for real-time chunk regeneration in multiplayer environments where performance is critical. [Voxel Mesh Generation (Run-based Greedy Meshing)](3127-voxel-mesh-generation-run-based-greedy-meshing.md)

### [Binary Greedy Meshing with Packed Quads](3312-binary-greedy-meshing-with-packed-quads.md)
Generates maximal quads by treating voxel slices as packed bitmasks and using bitwise operations to skip empty space and expand rectangles in constant time. Choose this method when memory bandwidth and clock cycles are bottlenecks, particularly for high-performance CPU or GPU implementations. [Binary Greedy Meshing with Packed Quads](3312-binary-greedy-meshing-with-packed-quads.md)

### [Chunk Meshing with Greedy Merge](4470-chunk-meshing-with-greedy-merge.md)
Reduces vertex count by merging adjacent coplanar faces into maximal rectangles, handling all six face orientations in a unified or parallelized manner. Choose this method for standard voxel chunk rendering that requires full surface coverage without directional bias. [Chunk Meshing with Greedy Merge](4470-chunk-meshing-with-greedy-merge.md)

### [Greedy Meshing for Opaque/Undefined Blocks](4917-greedy-meshing-for-opaque-undefined-blocks.md)
Targets a single surface normal ($+X$) and iterates along the X-axis to construct the mesh in the Z-Y plane for opaque blocks. Choose this method for simple directional face generation or when rendering specific opaque block types. [Greedy Meshing for Opaque/Undefined Blocks](4917-greedy-meshing-for-opaque-undefined-blocks.md)

### [Greedy Meshing with Vertex Pooling](6808-greedy-meshing-with-vertex-pooling.md)
Combines greedy face merging with a specialized memory management system that batches quads into shared vertex pools and uses indirect draw commands. Choose this method to reduce driver overhead and memory fragmentation when rendering large numbers of independent voxel meshes. [Greedy Meshing with Vertex Pooling](6808-greedy-meshing-with-vertex-pooling.md)

### [Greedy Meshing / Face Culling](8783-greedy-meshing-face-culling.md)
Emits one quad per exposed face without merging adjacent coplanar faces into larger primitives. Choose this method when minimal code complexity is preferred over draw call reduction, or for dynamic geometry where merging overhead is prohibitive. [Greedy Meshing / Face Culling](8783-greedy-meshing-face-culling.md)

### [Greedy Meshing UV Recomputation & Gradient Stabilization](10572-greedy-meshing-uv-recomputation-gradient-stabilization.md)
A shader injection technique that recomputes UV coordinates and texture derivatives to ensure correct tiling and stable mipmapping across merged quad boundaries. Choose this method to fix visual artifacts and seams in distant patterned textures on greedy-meshed geometry. [Greedy Meshing UV Recomputation & Gradient Stabilization](10572-greedy-meshing-uv-recomputation-gradient-stabilization.md)

### [Rectangular Face Merging (2D Dynamic Programming)](13629-rectangular-face-merging-2d-dynamic-programming.md)
Minimizes triangle count by using dynamic programming to find the largest rectangles of occupied cells in 2D slices, though it produces T-junctions. Choose this method when minimal primitive count is critical and T-junctions can be safely handled by the renderer. [Rectangular Face Merging (2D Dynamic Programming)](13629-rectangular-face-merging-2d-dynamic-programming.md)

### [Greedy Meshing](18808-greedy-meshing.md)
The standard algorithm that sweeps along each principal axis, greedily expanding contiguous blocks of identical material into maximal axis-aligned quads. Choose this method as the default approach for general voxel meshing where a balance of simplicity and efficiency is desired. [Greedy Meshing](18808-greedy-meshing.md)

### [Greedy Meshing with Occlusion Culling](19014-greedy-meshing-with-occlusion-culling.md)
Pre-computes face-specific bitwise occlusion masks to cull hidden faces before applying the greedy expansion sweep. Choose this method for large volumes where aggressively culling internal faces before meshing significantly reduces output size. [Greedy Meshing with Occlusion Culling](19014-greedy-meshing-with-occlusion-culling.md)

## Background
Not given in the sources.

## Sources
