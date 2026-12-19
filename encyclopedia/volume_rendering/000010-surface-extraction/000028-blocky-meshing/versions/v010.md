# Blocky meshing

## Overview
Blocky meshing generates a triangle mesh from a discretized voxel volume by iterating over occupied cells, determining which of their six faces are exposed to empty space or chunk boundaries, and generating a quad (two triangles) for each exposed face [S1, unofficial][S2, unofficial]. It solves the problem of visualizing segmented 3D structures by converting binary or categorical volume data into a polygonal shell representation [S3]. Unlike smooth surface extraction methods (e.g., [Isosurface extraction](30-isosurface-extraction.md)) which approximate the true surface with interpolated triangles, blocky meshing preserves the exact voxel grid geometry, resulting in a blocky, stair-stepped appearance [S1, unofficial].

## Shared principles

## Subtopics

### [Task Shader Cell Classification](1535-task-shader-cell-classification.md)
A GPU-driven preprocessing stage for blocky meshing that identifies occupied cells within a volume block and generates compact workgroup lists for subsequent mesh shader execution. It solves the performance bottleneck of processing empty or occluded volume data by minimizing mesh shader invocations, ensuring that geometry extraction only occurs for cells containing isosurface geometry. Unlike its siblings, which may process full blocks or rely on hierarchical culling, this method operates on a flat list of fixed-size blocks, using the task shader to classify cells and emit dynamic task counts for the mesh shader pipeline.

### [Cuberille Method](1718-cuberille-method.md)
The Cuberille Method renders a volumetric dataset by treating the object of interest as a discrete collection of voxels (a "cuberille") and projecting each occupied voxel as an opaque cube onto the image plane. It solves the problem of visualizing segmented 3D structures by converting binary volume data into a polygonal shell representation. Unlike smooth surface extraction methods (e.g., [Marching Cubes](30-marching-cubes.md)) which approximate the true surface with triangles, the Cuberille Method preserves the exact voxel grid geometry, resulting in a blocky, stair-stepped appearance. The method creates surface pieces at the boundary of inside and outside voxels and renders them using visibility algorithms such as z-buffering or a painter's algorithm.

### [ChunkMesh Vertex Packing and Management](3566-chunkmesh-vertex-packing-and-management.md)
ChunkMesh Vertex Packing and Management is a dynamic mesh construction technique for voxel terrain that packs vertex attributes into compact 32-bit integers and manages buffer updates via a free-list of reusable vertex indices. It solves the problem of high memory overhead and frequent GPU buffer reallocations in dynamic voxel worlds by enabling efficient addition and removal of individual block faces without rebuilding the entire mesh.

### [GPU Face Extraction](3760-gpu-face-extraction.md)
GPU Face Extraction is a compute-shader-based algorithm that extracts visible surface geometry (quads) from a 3D voxel subchunk and writes them to a persistent indirect draw buffer. It solves the problem of high CPU overhead in per-frame meshing by keeping generated descriptors resident until the subchunk becomes dirty, reducing GPU/CPU synchronization costs. It differs from its parent [Blocky meshing](31-blocky-meshing.md) by operating entirely on the GPU with atomic counters and persistent buffers, and from [Task Shader Cell Classification](1535-task-shader-cell-classification.md) by emitting packed quad descriptors directly rather than classifying cells for subsequent processing.

### [VoxelBlockyModelMesh](8738-voxelblockymodelmesh.md)
VoxelBlockyModelMesh is a surface extraction method for blocky voxel terrain that generates voxel geometry from a custom 3D mesh resource rather than a primitive cube. It solves the limitation of standard voxel cubes by allowing arbitrary shapes and UV-mapped textures within a voxel grid. It differs from sibling methods like [Cuberille Method](1718-cuberille-method.md) by relying on pre-defined mesh assets instead of procedural voxel classification, and from [Greedy face merging](8935-greedy-face-merging.md) by performing culling and mesh assembly at the voxel instance level rather than global geometry simplification.

### [Greedy face merging](8935-greedy-face-merging.md)
Greedy face merging is a surface extraction technique that converts a discretized voxel volume into an optimized triangle mesh by merging adjacent, coplanar faces of identical material into maximal axis-aligned rectangles (quads) [G]. It solves the problem of excessive vertex counts and draw calls inherent in naive per-voxel rendering, where every visible face of every voxel generates geometry [G]. Unlike simple face culling, which only removes hidden faces but leaves individual unit quads, Greedy Meshing actively merges contiguous blocks of identical material into larger primitives, reducing vertex and triangle counts by 10–20x in typical terrain scenarios [G]. It differs from smooth surface extraction methods like Marching Cubes by preserving the sharp, discrete, axis-aligned boundaries characteristic of voxel-based worlds [G].

### [Block Subdivision](8959-block-subdivision.md)
Block subdivision partitions a volumetric particle set into disjoint spatial blocks to enable sequential, memory-bounded surface extraction while maintaining a seamless global result. It differs from global hashing approaches by limiting the active memory footprint to a single block's cache, reducing overhead to approximately 12% for typical configurations, and enabling independent multi-threaded rendering of each block.

### [VoxelMesherBlocky](12797-voxelmesherblocky.md)
VoxelMesherBlocky is a surface extraction method for blocky, voxel-based terrains that combines small meshes corresponding to model IDs into chunks. It culls occluding faces to reduce draw calls but does not perform greedy meshing, a technique similar to that used in Minecraft.

### [Rendering and Post-Processing](14298-rendering-and-post-processing.md)
Rendering and Post-Processing rasterizes blocky meshes extracted from volumetric data, handling transparency, visual quality enhancement, and specialized geometry types like vegetation [G]. It differs from sibling methods like [Blocky Mesh Alpha Rendering](3569-block-mesh-alpha-rendering.md) and [Crossed Vegetation Rendering](18924-crossed-vegetation-rendering.md) by encompassing a broader pipeline that includes smoothing, tessellation, and specific texturing strategies, rather than focusing solely on alpha blending or specific geometry culling [G].

### [Geometry Definition and Assembly](14339-geometry-definition-and-assembly.md)
This family defines the static geometric primitives used to represent voxel boundaries [2374-block-face-vertex-layout.md] and assembles them into coherent meshes by culling internal faces between adjacent solid voxels [11724-voxel-face-and-geometry-generation.md]. It differs from topology-based methods by using fixed, axis-aligned geometry rather than interpolating vertices on cell edges, and from shared-vertex optimizations by often duplicating vertices per face to simplify attribute mapping [G].

### [Minkowski Sum Boundary Rendering via Primitive Culling](14570-minkowski-sum-boundary-rendering-via-primitive-culling.md)
This method renders the outer boundary of the Minkowski sum of two 2-manifold triangular meshes, $A$ and $B$, by generating a superset of surface primitives (triangles and quadrilaterals) and culling invalid ones using geometric propositions, without computing a complete boundary representation (B-rep). It differs from B-rep based algorithms by avoiding complex 3D Boolean operations and high combinatorial complexity, instead leveraging GPU rasterization and parallel culling to generate the volumetric representation. It builds on [Blocky meshing](31-blocky-meshing.md) by providing a geometric culling mechanism for Minkowski sum boundaries.

### [Bitmask-based Culling](16406-bitmask-based-culling.md)
Bitmask-based culling generates surface quads for a voxel chunk by using 2D bitmasks to cull occluded faces, thereby reducing draw calls and vertex count. It solves the problem of naively rendering all six faces of every solid voxel by determining face visibility through bitwise operations on slice masks. Unlike sibling methods that rely on continuous geometric clipping or complex placement logic, this approach uses a matrix of precomputed integer bitmasks to perform fast, deterministic occlusion tests that cull entire faces when fully covered by neighbors.

### [Terrain light sampling from air voxels](19242-terrain-light-sampling-from-air-voxels.md)
This method ensures that terrain mesh vertices sample light data from the air voxel adjacent to the surface they face, rather than from the solid block interior or the sky directly, ensuring surfaces display the lighting of the space they bound. It differs from trilinear sampling by using endpoint sampling; since every vertex on a 0/1 density boundary lies on an edge with exactly one air sample, it requires only one lookup per vertex with no blending rules. It builds on [Blocky meshing](31-blocky-meshing.md) by providing the correct lighting data for the geometry it produces.

### [Greedy Mesh Generation with LOD](19353-greedy-mesh-generation-with-lod.md)
Greedy Mesh Generation with LOD converts voxel data into an optimized triangle mesh using greedy meshing, supporting multiple levels of detail (LOD) for performance tuning.

### Beveled Chunk Meshing
A meshing technique where every block is drawn as a beveled cube with its own panel, a dark groove where it meets its neighbors, and ambient occlusion in the corners, forming a closed surface without greedy merging [S3]. For each block, it generates up to four kinds of pieces: a panel per exposed face, a strip per exposed edge, a triangle per exposed corner, and a small cap where four blocks meet along an edge [S3]. Faces and chamfers that a neighbor hides are dropped, so a wall is one closed surface with a groove between blocks [S3]. Without caps, four chamfered blocks around an edge leave a diamond shaft open, so caps are required to close this geometry [S3]. A typical chunk takes 0.3 to 1.3 ms to mesh; a very dense chunk (hollow room of 28k triangles) takes about 7 ms [S3].

### Radiance Mesh Extraction
Converts a tetrahedral radiance mesh into a polygonal surface mesh by filtering and grouping tetrahedra based on their visual contribution [S4, unofficial]. It measures the peak color contribution of each tetrahedron across all pixels and all training views, then thresholds the radiance mesh by removing tetrahedra with a peak color contribution smaller than 0.1 [S4, unofficial]. It identifies connected components of the remaining tetrahedra and constructs a surface mesh for each [S4, unofficial]. It uses peak color contribution across views/pixels as the filtering metric instead of geometric density, opacity, or gradient magnitude [S4, unofficial].

### Marching Slices with Block Subdivision
A rendering approach that uses marching slices combined with block subdivision to allow for unbounded rendering and efficient memory usage, compared to surface-following marching cubes [S5]. The algorithm performs 1.5 to 2.5 times faster than marching cubes with block subdivision and 3.5 to 6.9 times faster than the hashing approach across benchmarks [S5]. It reduces memory usage by a factor of 8 to 43 compared to surface-following marching cubes, and by a factor of 2 to 15 compared to the hashing approach [S5]. However, the particle cache memory footprint is 2 to 5 times larger than the hashing approach, which is a reasonable tradeoff for performance [S5].

### Corner-Based Cube Coloring
A method where cubes are colored by corners instead of faces, using 'corner volumes' corresponding to corner colors to synthesize cubes, ensuring texture continuity for the whole space [S6, unofficial]. The minimum cube set size for this method is 128 cubes [S6, unofficial].

### Winding Consistency Test
Validates that all generated triangles wind consistently outward relative to the solid volume [S7, unofficial]. For blocky and coarse meshers, it verifies that each triangle's $(b-a)\times(c-a)$ points the same way as its vertex normal [S7, unofficial]. For marching cubes, it verifies that each triangle's $(b-a)\times(c-a)$ points away from the solid corners, exhaustively over `cell_triangles(1..=254)` [S7, unofficial].

## Background
Blocky meshing originated as a fundamental technique for rendering voxel-based games and simulations, where the discrete nature of the data allows for efficient face culling. Early implementations, such as those in Java/libgdx engines, demonstrated the basic algorithm of iterating over chunk data, checking neighbors for emptiness, and generating quads for exposed faces [S1, unofficial]. The technique was further refined in OpenGL-based engines to reduce unnecessary geometry by removing faces that would never be visible to the player [S2, unofficial]. Modern implementations leverage GPU compute shaders and task shaders to accelerate the extraction process, moving from CPU-bound mesh generation to GPU-driven dynamic meshing [S2, unofficial][S3].

## Sources
[S1] brzez/java-voxel-engine, https://github.com/brzez/java-voxel-engine, fetched 2026-10-27 (unofficial)
[S2] cadenmbond/Voxel-Terrain-Generation, https://github.com/cadenmbond/Voxel-Terrain-Generation, fetched 2026-10-27 (unofficial)
[S3] Draw the blocks: beveled chunk meshing, tier tiles, remesh budget (Phase 2c), https://github.com/austinbryanprice-droid/Claude-Survivor-Builder/pull/8, fetched 2026-10-26
[S4] Radiance Meshes for Volumetric Reconstruction, https://arxiv.org/abs/2512.04076v1, fetched 2026-10-26 (unofficial)
[S5] Real-time particle isosurface extraction, https://doi.org/10.1145/1342250.1342256, fetched 2026-11-04
[S6] Example-based volume illustrations, https://ieeexplore.ieee.org/abstract/document/1532854/, fetched 2026-10-31 (unofficial)
[S7] [ENG-F9-06] Voxel meshes fail a test when their behaviour changes, https://github.com/WrackedFella/moho/issues/370, fetched 2026-10-27 (unofficial)
