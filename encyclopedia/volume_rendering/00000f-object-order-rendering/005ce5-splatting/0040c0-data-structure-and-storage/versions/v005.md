# Data Structure and Storage
## Overview
This family defines the memory layouts, data structures, and storage mechanisms required to hold volumetric splat primitives for efficient GPU rasterization and CPU-side management [G]. It solves the problem of mapping high-dimensional primitive attributes into hardware-accessible formats while supporting asynchronous loading and level-of-detail streaming [G]. It differs from sibling methods like [Seed Generation](4634-seed-generation-for-initial-splats.md) by focusing on *storage* rather than *creation*, and from [Splat Texture Layout](7089-splat-texture-layout-mapping.md) by providing the broader architectural contracts that texture mapping implements [G].
## Shared principles

## Subtopics

### [Seed Generation for Initial Splats](4634-seed-generation-for-initial-splats.md)
Generates initial splat positions using gradient-weighted Poisson-disk sampling and uniform grid tiling. Chosen when initializing a splat cloud from volume data.

### [Splat Texture Layout & Mapping](7089-splat-texture-layout-mapping.md)
Maps splat data into two 3D textures backed by `Uint32Array` buffers, standardizing storage to two 16-byte records per splat. Chosen for GPU rasterization efficiency.

### [Splat Data Structure (ISplatSource)](10289-splat-data-structure-isplatsource.md)
Abstract interface for asynchronous splat loading, returning a `LoadResult` with splats, SH degree, and error status. Chosen to decouple I/O from rendering.

### [World-aligned lattice octree bake](11637-world-aligned-lattice-octree-bake.md)
Constructs a hierarchical LOD octree with strict node size limits (16,384 splats) and importance-ordered payloads. Chosen for streaming and culling large splat clouds.

### Indexed Splats
**Definition:** An abstract class extending `Splats` that provides fixed packed storage with a visible-index contract for rendering and CPU reads, separating source opacity from display fade [S1, unofficial].

**Layout:** Defined by `IndexedSplatsOptions` with fields: `capacity` (number), `layerSize` (number), `numSh` (number), `blockBits` (number), and `packedOpacityGroups` (boolean, optional) [S1, unofficial]. The `IndexedSplats` instance exposes: `layerSize` (readonly), `numSh` (readonly, 0-4), `opacities` (`SplatOpacityTable`), `sourceIndices` (`Uint32Array`), `visibleIndices` (`Uint32Array`), `sourceArrays`, `sourceCenters`, `sourceTextures`, `indexTexture`, `blockBits` (readonly), `disposed`, `uploadQueue` (`PendingUploads`), `spatialChunks`, and `spatialBoundsBytes` [S1, unofficial].

**Comparison:** `IndexedSplats` differs from standard `Splats` by maintaining separate `sourceIndices` and `visibleIndices` arrays, allowing opacity fading for display without altering the source data used in picking [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] WilliamLiu-1997/Gaussian-Splat-Lite, https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite, fetched 2026-10-27 (unofficial)
