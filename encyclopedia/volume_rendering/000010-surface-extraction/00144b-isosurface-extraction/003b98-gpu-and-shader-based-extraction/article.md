# GPU and Shader-Based Extraction

Also called: GPU-based Isosurface Extraction, Real-time Isosurface Extraction

## Overview
GPU and Shader-Based Extraction performs isosurface extraction directly on the GPU using graphics pipelines (e.g., DirectX 10 geometry shaders) or compute units to process volumetric data in real-time [S1, S2, unofficial]. It solves the performance bottleneck of CPU-side mesh generation for high-resolution datasets, enabling real-time interaction in applications such as medical visualization, fluid dynamics, pharmacological simulations, meteorology, and special effects rendering [S1, S2, unofficial]. It sets itself apart from CPU-based siblings like [Parallel Marching Cubes](12211-parallel-marching-cubes.md) by leveraging massive parallelism within the GPU pipeline [S1, S2, unofficial].

## Shared principles

## Subtopics

### [Marching Cubes with Gaussian Deformation](3769-marching-cubes-with-gaussian-deformation.md)
Extracts a triangle mesh using a Geometry Shader, applying Gaussian-based deformation along a user-provided force vector to simulate real-time terrain or mesh interaction. It differs from standard static Marching Cubes implementations by integrating the deformation calculation directly into the geometry shader pipeline, allowing for dynamic, GPU-accelerated surface modification without CPU-side mesh regeneration.

### [GPU Marching Cubes Terrain Pipeline with Indirect Rendering](3803-gpu-marching-cubes-terrain-pipeline-with-indirect-rendering.md)
A GPU-accelerated pipeline that extracts an implicit terrain surface from voxel data using Marching Cubes, manages multiple LOD levels, and renders generated triangles via indirect draw calls to minimize CPU-GPU synchronization overhead. Unlike the original CPU implementation or Keijiro's GPU version which read back to CPU, this method uses indirect rendering to keep the RenderThread time low (~1.5ms) and avoids CPU mesh copy, requiring custom physics/collision solutions.

### [GPU-accelerated Marching Cubes with Distance Extraction](3818-gpu-accelerated-marching-cubes-with-distance-extraction.md)
This method extracts an STL mesh from a signed distance function (SDF) by offloading the distance evaluation to a GLSL shader to minimize GPU/CPU round trips, then processing the resulting data on the CPU. It avoids the high retrieval costs of running the full algorithm on the GPU by extracting vertex distances first.

### [GPU Marching Cubes with Atomic Counter Emission](4082-gpu-marching-cubes-with-atomic-counter-emission.md)
A real-time isosurface meshing technique that uses one compute thread per grid cell to classify density, reserve vertex slots via atomic addition on indirect draw arguments, and write vertices directly into a capped pool, avoiding prefix sums. It sets itself apart from sibling methods like [Marching Cubes with Gaussian Deformation](3769-marching-cubes-with-gaussian-deformation.md) or [GPU Marching Cubes Terrain Pipeline with Indirect Rendering](3803-gpu-marching-cubes-terrain-pipeline-with-indirect-rendering.md) by avoiding prefix sums and compaction, using the indirect-draw argument buffer itself as the atomic counter to reserve output space.

### [Transvoxel](6277-transvoxel.md)
Transvoxel is a GPU-based surface extraction method that extends Marching Cubes to support Level of Detail (LOD) transitions in voxel grids. It solves the problem of non-watertight meshes and artifacts that occur when neighboring voxels have different resolutions by introducing a specialized set of polygon configurations for "transition cells". Unlike standard Marching Cubes, which assumes a uniform grid, Transvoxel adjusts vertex positions and normals to maintain surface continuity across resolution boundaries.

### [GPU Isosurface Extraction from Molecular Orbital Densities](6862-gpu-isosurface-extraction-from-molecular-orbital-densities.md)
This method extracts isosurfaces from molecular orbital densities represented by Gaussian Type Orbitals (GTOs) directly on the GPU, avoiding the generation of a uniform volumetric grid. It solves the problem of efficiently visualizing complex quantum chemical fields by using an octree for spatial culling and a gridless brick-based Surface Nets approach.

### [Fragment Shader Isosurface Extraction with MRTs](7507-fragment-shader-isosurface-extraction-with-mrts.md)
This method extracts isosurfaces from unstructured grids by leveraging fragment shaders and Multiple Render Targets (MRTs) to compute vertex data directly on the GPU, allowing results to be reused with render-to-vertex-arrays functionality. It solves the problem of inefficient post-processing by avoiding the transfer of intermediate position data to CPU memory, instead writing extracted vertices directly into GPU memory targets. Unlike [Marching Cubes with Gaussian Deformation](3769-marching-cubes-with-gaussian-deformation.md) which operates on structured grids, this approach is designed for unstructured tetrahedral grids, and unlike [Rasterization-based Isosurface Extraction (Alpha-Test/Stencil)](8487-rasterization-based-isosurface-extraction-alpha-test-stencil.md), it utilizes programmable fragment shaders rather than legacy fixed-function pipeline states.

### [Parallel Marching Cubes](12211-parallel-marching-cubes.md)
Parallel Marching Cubes is a parallel isosurface extraction method designed to compute surfaces from volumetric datasets that exceed a single machine's physical memory. It partitions the volume into independent regions (slices or sub-cubes) so that multiple processors generate surface fragments concurrently. Unlike image-space rendering, this object-space approach leverages coarse-grained parallelism where voxels are processed independently, though it introduces a sequential communication bottleneck during the final compositing phase.

### [Parallel Regional Growth Marching Cubes](24050-parallel-regional-growth-marching-cubes.md)
Parallel Regional Growth Marching Cubes (PRGMC) is a surface reconstruction method that partitions a 3D volume data field into Z-slices and assigns each partition to a separate MPI process to execute the Regional Growth Marching Cubes (RGMC) algorithm independently. It solves the problem of high computational cost in classic Marching Cubes by combining the efficiency of region-growing (which ignores empty cubes) with parallel processing. Unlike classic Marching Cubes, which scans all cubes in the volume, PRGMC only processes cubes that intersect the target surface, and unlike serial RGMC, it distributes this workload across multiple processes using a peer-to-peer MPI mode.

### GPU Marching Cubes (Potential Triangles)
Renders the isosurface on the GPU by enumerating all possible triangles per voxel in a single draw call, letting the vertex shader compute and discard inactive triangles [S3, unofficial]. It calculates `numVoxels = (gridSize - 1)^3`, sets `maxTrisPerVoxel = 5` and `vertsPerTri = 3`, and computes `vertexCount = numVoxels * maxTrisPerVoxel * vertsPerTri` [S3, unofficial]. It allocates a `Uint32Array` of size `vertexCount * 3` and fills indices with nested loops: for each voxel `v`, triangle `t` (0-4), vertex `k` (0-2), it stores `(v, t, k)` [S3, unofficial]. It creates a VAO and buffer data with `gl.STATIC_DRAW`, enabling vertex attributes 0, 1, 2, and setting `vertexAttribIPointer` with stride 12, offsets 0, 4, 8, type `UNSIGNED_INT` [S3, unofficial]. The index buffer layout uses 3 `UNSIGNED_INT` components per entry, stride 12 bytes: Component 0 is the voxel index, Component 1 is the triangle index (0-4), and Component 2 is the vertex index (0-2) [S3, unofficial]. This uses a single static index buffer enumerating all potential triangles instead of dynamic per-frame triangle lists, reducing CPU-GPU transfer overhead [S3, unofficial]. It is implemented in the `GpuMarchingCubesRenderer` class with an `isoLevel` default of 80.0 [S3, unofficial].

## Background
The method originated with AMD's demonstration of real-time isosurface extraction using the DirectX 10 pipeline and the computational power of the ATI FireGL 2007 Series PCI Express graphics processors [S1, S2, unofficial]. This implementation leveraged the flexible and powerful geometry shaders introduced with DirectX 10, offering performance advantages up to 50 times faster than competing solutions at the time [S1, S2, unofficial]. The technique was showcased in medical visualization demos, where it extracted isosurfaces from 64x64x64 grids with 0.02mm voxel edges, resulting in hundreds of thousands of triangles [S1, S2, unofficial]. The dataset was stored in 576 MB of 3D textures in graphics card memory, with an additional 120 MB used for offscreen buffers to accelerate ray casting, compositing, and intermediate computation [S1, S2, unofficial]. Beyond medical visualization, the method is used for fluid dynamics, pharmacological simulations, meteorology, and special effects rendering [S1, S2, unofficial].

## Sources
[S1] FireGL™ V8600 PCI-Express Real-Time Demos - AMD GPUOpen, https://gpuopen.com/archived/firegl-v8600-pci-express-real-time-demos/, fetched 2026-10-27 (unofficial)
[S2] Radeon™ HD 3000 Series Real-Time Demo - AMD GPUOpen, https://gpuopen.com/archived/radeon-hd-3000-series-real-time-demo/, fetched 2026-10-27 (unofficial)
[S3] 3merillon/WebGL2-GPU-Marching-Cubes, https://github.com/3merillon/WebGL2-GPU-Marching-Cubes, fetched 2026-10-28 (unofficial)
