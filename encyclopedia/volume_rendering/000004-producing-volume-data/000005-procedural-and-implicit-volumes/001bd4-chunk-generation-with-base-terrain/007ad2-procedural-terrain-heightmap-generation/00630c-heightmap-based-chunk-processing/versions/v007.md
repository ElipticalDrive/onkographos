# Heightmap-based Chunk Processing
## Overview
Heightmap-based Chunk Processing is a family of techniques for generating procedural terrain by decoupling the 2D heightmap generation from the 3D volumetric or mesh representation [G]. It solves the problem of efficiently populating large-scale voxel or mesh terrains by processing data in fixed-size spatial units (chunks) rather than the entire world at once [G]. It differs from sibling methods by integrating culling, LOD management, and chunk lifecycle logic directly into the generation pipeline, ensuring that computational resources are only spent on visible, non-empty, or necessary terrain segments [G].

## Shared principles
All methods in this family operate on a fixed-size spatial unit called a **chunk** [G]. The core mechanism involves:
1. **Chunk Coordinate System:** The world is divided into a grid of chunks, indexed by integer coordinates $(cx, cz)$ or an octree hierarchy [G]. Each chunk has a defined size $N$ (vertices/voxels per dimension) and a world-space origin [G].
2. **Heightmap Sampling:** A 2D heightmap is generated or sampled for each chunk [G]. This heightmap is typically a 2D array of floats or integers, where the value at $(x, z)$ represents the terrain elevation [G].
3. **Boundary Handling:** To ensure seamless geometry between adjacent chunks, heightmaps often include a border of extra vertices or voxels [G]. For mesh generation, this border is used for normal calculation and vertex sharing [G]. For voxel filling, the heightmap index is calculated using a stride that accounts for the padded grid dimensions [G].
4. **Culling and LOD:** Generation tasks are dispatched based on camera distance and Level of Detail (LOD) thresholds [G]. Chunks are only processed if they are visible or if their LOD state requires an update [G].
5. **Asynchronous Dispatch:** Tasks are often enqueued in a thread pool to avoid blocking the main thread, with generation counters used to invalidate stale tasks [G].

## Subtopics

### [Chunk-based Terrain Generation and Culling](15193-chunk-based-terrain-generation-and-culling.md)
Generates procedural heightmaps for an octree-based chunk structure and determines meshing eligibility based on camera distance and LOD hierarchy. It integrates culling into the task dispatch logic, ensuring only visible, non-empty chunks are processed. Choose this for large-scale voxel terrains requiring efficient LOD management and culling.

### [Chunk Filling with Height Map](15196-chunk-filling-with-height-map.md)
Populates a 3D voxel chunk by filling all voxels below a 2D heightmap surface. It converts a procedural surface representation into dense volumetric data without intermediate mesh conversion. Choose this when generating voxel data directly from height values for ray marching or voxel-based rendering.

### [Chunk-based Terrain Mesh Generation](18521-chunk-based-terrain-mesh-generation.md)
Produces a 3D terrain mesh from a procedural noise function by calculating geometry in fixed-size spatial units ($N \times N$). It pre-calculates the heightmap on the CPU, freeing GPU resources, and uses border sampling for seamless chunk fitting. Choose this for real-time mesh rendering where CPU-side geometry generation is preferred over shader-based sampling.

## Background
Originating from procedural terrain generation systems in game engines and voxel-based games, this approach allows for infinite or large-scale worlds by processing terrain locally [G]. The use of chunks enables dynamic loading and unloading of terrain data based on player position [G]. The integration of culling and LOD into the generation pipeline addresses the computational cost of generating high-resolution terrain for the entire world [G].

## Sources
