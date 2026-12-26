# Indexed Splats
## Overview
Indexed Splats is a data structure for volumetric splatting that maintains separate arrays for source splat indices and visible splat indices, enabling opacity fading for display without altering the underlying source data used for picking [S1, unofficial]. It differs from the base `Splats` structure [10289-splat-data-structure-isplatsource.md] by decoupling the persistent source identity from the transient visibility state, allowing efficient CPU reads and rendering contracts [S1, unofficial]. It contrasts with `Seed Generation for Initial Splats` [4634-seed-generation-for-initial-splats.md], `Splat Texture Layout & Mapping` [7089-splat-texture-layout-mapping.md], and `World-aligned lattice octree bake` [11637-world-aligned-lattice-octree-bake.md] by focusing on index separation rather than primitive generation, texture mapping, or spatial baking.
## How it works
**Inputs and Outputs:**
The structure manages a collection of splats [G]. It takes splat data and outputs a packed memory layout suitable for GPU rasterization and CPU inspection [S1, unofficial].
**Data Structures:**
The core class `IndexedSplats` extends `Splats` and provides fixed packed storage with a visible-index contract for rendering and CPU reads [S1, unofficial]. Its fields are:
- `layerSize` (readonly): The number of splats per layer [S1, unofficial].
- `numSh` (readonly): The number of spherical harmonic coefficients (0-4) [S1, unofficial].
- `opacities`: An instance of `SplatOpacityTable` managing opacity values [S1, unofficial].
- `sourceIndices`: A `Uint32Array` mapping visible splats to their persistent source IDs [S1, unofficial].
- `visibleIndices`: A `Uint32Array` containing the indices of splats currently visible for rendering [S1, unofficial].
- `sourceArrays`: Arrays holding source attributes [S1, unofficial].
- `sourceCenters`: Specific array for splat centers [S1, unofficial].
- `sourceTextures`: Textures associated with source data [S1, unofficial].
- `indexTexture`: A texture representation of the index data [S1, unofficial].
- `blockBits` (readonly): Bit depth for block packing [S1, unofficial].
- `disposed`: Boolean flag indicating disposal status [S1, unofficial].
- `uploadQueue`: A `PendingUploads` object for asynchronous data transfer [S1, unofficial].
- `spatialChunks`: Spatial partitioning data [S1, unofficial].
- `spatialBoundsBytes`: Byte array for spatial bounds [S1, unofficial].
**Configuration Options:**
The `IndexedSplatsOptions` object configures the structure with the following parameters [S1, unofficial]:
- `capacity`: Total number of splats [S1, unofficial].
- `layerSize`: Number of splats per layer [S1, unofficial].
- `numSh`: Number of SH coefficients [S1, unofficial].
- `blockBits`: Bit packing size [S1, unofficial].
- `packedOpacityGroups`: Optional boolean to enable packed opacity groups [S1, unofficial].
**Algorithm Steps:**
1. Initialize `IndexedSplats` with `IndexedSplatsOptions` [G].
2. Allocate `sourceIndices` and `visibleIndices` as `Uint32Array`s [G].
3. Populate `sourceArrays` with raw splat data [G].
4. When visibility changes (e.g., opacity fading), update `visibleIndices` to reflect the current display state while keeping `sourceIndices` intact for picking [S1, unofficial].
5. Use `uploadQueue` to send `indexTexture` and `sourceArrays` to GPU memory [G].
6. During rendering, bind `visibleIndices` to determine which splats are rasterized [G].
**Edge Cases and Pitfalls:**
- Precision: Ensure `Uint32Array` handles large index spaces without overflow [G].
- Boundaries: `numSh` is strictly limited to 0-4 [S1, unofficial].
- Degenerate Input: Empty splat lists should result in empty `visibleIndices` and `sourceIndices` arrays [G].
## Subtopics

### Interactive Classification with Auxiliary Data Structure
A technique to avoid unnecessary rendering of transparent voxels by classifying them on-the-fly using an auxiliary data structure with sorted index buffers [S2, unofficial]. It performs interactive classification to identify valid splats before rendering [S2, unofficial]. The auxiliary data structure includes a sorted index buffer in the GPU [S2, unofficial]. The patch size is chosen to contain no more than 65,535 vertices to allow 2-byte indices instead of 4-byte indices, reducing memory bandwidth [S2, unofficial].

## Operating characteristics
Indexed Splats separates source and visible indices, which adds memory overhead for the two index arrays but enables efficient opacity fading without re-uploading source data [S1, unofficial]. The use of `Uint32Array` for indices implies 4-byte per index overhead unless optimized variants (like the 2-byte patch indices in interactive classification) are used [S2, unofficial]. Performance depends on the efficiency of the `uploadQueue` and the spatial chunking strategy [G].
## Background
Indexed Splats is a data structure implementation for volumetric splatting [G]. The concept of separating source and visible indices for efficient rendering and picking is specific to this implementation [S1, unofficial]. The related technique of interactive classification with auxiliary data structures originates from hardware-accelerated adaptive EWA volume splatting research [S2, unofficial].
## Sources
[S1] WilliamLiu-1997/Gaussian-Splat-Lite, https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite, fetched 2026-10-27 (unofficial)
[S2] Hardware-Accelerated Adaptive EWA Volume Splatting, https://studylib.net/doc/14460374/hardware-accelerated-adaptive-ewa-volume-splatting, fetched 2026-11-16 (unofficial)
