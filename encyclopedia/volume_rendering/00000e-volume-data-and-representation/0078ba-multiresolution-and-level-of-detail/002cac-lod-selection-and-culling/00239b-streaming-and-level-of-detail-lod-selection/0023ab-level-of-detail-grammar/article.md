# Level-of-Detail Grammar

Also called: LOD grammar, additive ladders

## Overview
Level-of-Detail (LOD) Grammar is a system for managing scenes that exceed rendering budgets by using additive ladders, substitutive levels, and spatial tiles to adjust detail based on data arrival, distance, and screen position [S1, unofficial]. It enables scalable interactive web visualization of multidimensional scientific data by allowing scenes to outgrow a single rendering budget [S1, unofficial]. Unlike [Additive levels of detail for Gaussian splats](3114-additive-levels-of-detail-for-gaussian-splats.md) which focuses on specific splat optimization, or [CP-LOD](9646-cp-lod-coverage-preserving-prefix-lod.md) which preserves coverage via prefix ordering, LOD Grammar is an optional feature that adds a second axis of economy through additive ladders and substitutive spatial tiles [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Scene primitives (Gaussian splats, points, lines, meshes, annotations) with spatial coordinates and attributes [S1, unofficial].
*   **Output:** A hierarchical archive (e.g., `.luxar.zarr`) containing LOD groups and spatial chunks, served via static HTTP [S1, unofficial].

**Data Structures:**
The archive uses a Zarr-like directory layout [S1, unofficial]. For a layer named `nuclei`, the structure is:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```text
nuclei/
├─ centers
├─ cholesky
├─ amplitudes
├─ chunk_bounds
└─ additive_0 … additive_3 (LOD)
```
`centers`, `cholesky`, and `amplitudes` store Gaussian splat parameters [S1, unofficial]. `chunk_bounds` defines spatial tile boundaries [S1, unofficial]. `additive_0` through `additive_3` store hierarchical LOD levels, where `additive_0` is the coarsest base representation [S1, unofficial].

**Steps:**
1. **Compile Scene:** The scene is compiled into the archive structure using a compiler (e.g., `LuxarZarrCompiler`), fitting Gaussian splats to the data with a cross-validated splat count [S1, unofficial].
2. **Create Additive Ladders:** For each layer, multiple LOD levels are generated (`additive_0` to `additive_3`) [S1, unofficial]. These form an additive ladder where `additive_0` provides a coarse representation [S1, unofficial].
3. **Spatial Tiling:** Data is divided into spatial tiles using `chunk_bounds` [S1, unofficial]. This allows distant or off-screen objects to be represented by fewer tiles or lower LOD levels [S1, unofficial].
4. **Streaming and Selection:**
    *   **Data Arrival:** The coarse scene is painted from the first chunk (`additive_0`) [S1, unofficial]. As more data arrives, higher additive levels are streamed and added to sharpen the image [S1, unofficial].
    *   **Distance/Screen Position:** Substitutive levels and spatial tiles are selected based on the projected splat footprint [S1, unofficial]. Distant or off-screen objects use coarser substitutive levels or are culled entirely [S1, unofficial].
5. **Rendering:** A client-side viewer (WebGL/WebGPU) renders the selected tiles and LOD levels [S1, unofficial]. A client-side cache with prefetching hides network latency during orbit or dimension scrubbing [S1, unofficial].

**Formulas:**
Not given in the sources.

**Parameters:**
*   **LOD Levels:** The archive structure includes LOD groups `additive_0` through `additive_3` for additive levels [S1, unofficial].
*   **Splat Count:** Cross-validated to fit GPU memory and rendering budget [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Network Latency:** A client-side cache with prefetching is required to hide network latency when the user orbits or scrubs a dimension [S1, unofficial].
*   **Precision/Boundaries:** Not given in the sources.
*   **Degenerate Input:** Not given in the sources.

**Pseudocode:**
Not given in the sources.

## Subtopics

### [Levels of Detail (LOD) for Implicit Surfaces](20176-levels-of-detail-lod-for-implicit-surfaces.md)
Levels of Detail (LOD) for Implicit Surfaces manages computational complexity in hierarchical implicit modeling by replacing computationally intensive sub-trees with simpler models based on accuracy requirements. Unlike proxy nodes, which modify the field function $f$ in regions not straddling the surface to preserve the object volume $O$, LOD nodes explicitly change the surface $\partial O$ itself. This family enables interactive editing and visualization speeds up by an order of magnitude. Choose this when working with implicit surfaces requiring dynamic accuracy adjustments rather than rasterized splats or points.

## Operating characteristics
*   **Time Complexity:** Rendering time depends on the number of visible tiles and LOD levels selected [G]. Streaming time depends on network latency and chunk size [G].
*   **Memory Complexity:** GPU memory usage is proportional to the number of visible splats/points at the selected LOD levels [G].
*   **Measured Performance:** Scales from a handful of primitives to millions of points and splats while remaining interactive [S1, unofficial].
*   **Scaling:** Scales linearly with visible tile count and LOD depth [G].
*   **Strengths:** Enables interactive visualization of large multidimensional datasets in the browser. Handles scenes that outgrow a single rendering budget [S1, unofficial].
*   **Limitations:** Requires a compiled archive structure. Performance depends on network conditions for streaming [G].
*   **When to Use:** For web-based visualization of large scientific datasets (e.g., microscopy) where interactivity is required [S1, unofficial].
*   **When Not to Use:** For offline rendering or when network access is unavailable [G].

## Background
LOD Grammar was introduced in the Luxar system for Gaussian splatting for microscopy and scalable interactive web visualization of multidimensional scientific data [S1, unofficial]. It addresses the challenge of visualizing large nD datasets in browsers by combining additive ladders for progressive detail and spatial tiling for culling [S1, unofficial].

## Sources
[S1] Luxar: Gaussian splatting for microscopy and scalable interactive web visualisation of multidimensional scientific data, https://doi.org/10.64898/2026.09.22.753676, fetched 2026-10-26 (unofficial)
