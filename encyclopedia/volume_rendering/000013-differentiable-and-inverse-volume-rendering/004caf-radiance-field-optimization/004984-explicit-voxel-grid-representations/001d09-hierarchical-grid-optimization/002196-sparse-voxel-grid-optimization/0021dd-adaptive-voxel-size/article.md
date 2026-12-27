# Adaptive Voxel Size


## Overview
Adaptive Voxel Size is a sparse voxel grid optimization technique where voxels are subdivided adaptively based on local detail requirements, rather than using a fixed uniform grid resolution [S1]. It solves the memory and computational inefficiency of uniform high-resolution grids by concentrating primitives only where necessary [S1]. What sets it apart from sibling methods like [SVRecon](4359-svrecon.md) and [DirectVoxGO](8134-directvoxgo.md) is the explicit separation of the refinement decision logic from the topology update, allowing the grid to adapt dynamically to the scene's complexity during optimization [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A sparse voxel grid and a refinement criterion based on detail requirements [S1].
*   **Output:** An adapted sparse voxel grid with varying voxel sizes across the domain [S1].

**Data Structures:**
The grid uses voxel primitives ordered by 48-bit Morton codes (16 levels, each with 3 bits) for efficient ray intersection and sorting [S1]. Each active voxel stores radiance and opacity attributes [S1].

**Steps:**
1.  **Evaluate Detail Requirements:** Compute a metric for each active voxel indicating local detail needs [S1].
2.  **Adaptive Subdivision:** Subdivide voxels that exceed the detail threshold, rather than subdividing all voxels uniformly until a fixed resolution is reached [S1].
3.  **Topology Update:** Apply the subdivision changes to the grid structure [S1].

**Formulas:**
Not given in the sources. [S1]

**Parameters:**
*   **Refinement Threshold:** Not given in the sources. [S1]
*   **Coarsening Threshold:** Not given in the sources. [S1]
*   **Minimum/Maximum Depth:** Not given in the sources. [S1]

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** Coarsening must be applied conservatively to avoid destroying existing details, particularly when updates affect already refined regions [S2, unofficial].
*   **Precision:** Sorting 48-bit Morton codes for primitive ordering is used instead of 32-bit floats to manage memory and speed, which may impact precision compared to other methods [S1].
*   **Degenerate Input:** Large uniform regions (e.g., sky) can lead to excessive refinement if not handled by coarsening strategies [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode not provided in the sources. The method adaptively subdivides voxels based on detail requirements rather than uniform subdivision [S1].
```

## Subtopics

### [Resolution-selection criteria](23961-resolution-selection-criteria.md)
Resolution-selection criteria define the logic for determining when and where to refine or coarsen a sparse voxel grid during optimization or reconstruction. They adapt the grid resolution to local data characteristics, typically derived from an observation model rather than geometry alone, rather than using a fixed uniform grid. What sets this family apart from sibling methods is the separation of the *decision* (the criterion) from the *mechanism* (the topology update operator); the criterion acts as a predicate evaluated over the active set, which serves as the input mask for a bulk-synchronous refinement or coarsening epoch.

### Adaptive Brush Size
A technique to maintain interactivity for large brushes by refining the grid only to a resolution sufficient for brush detail, and coarsening the center of the brush to merge color [S2, unofficial]. If a brush is applied to an already refined region, the grid is coarsened at the center of the brush conservatively to avoid destroying existing details [S2, unofficial]. The coarsest refinement level is roughly 10 voxels corresponding to the brush radius [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1] Sorting 48-bit Morton codes is used for primitive ordering, which avoids the overhead of computing inverse covariance matrices from quaternions and scaling parameters [S1].
*   **Memory Complexity:** Not given in the sources. [S1] The method uses more voxel primitives than Gaussian-based methods, resulting in larger model size and requiring more GPU memory [S1]. However, it avoids Out Of Memory (OOM) errors at high resolutions where uniform grids fail [S1].
*   **Measured Performance:** On Mip-NeRF360, adaptive voxel size achieves LPIPS 0.200, PSNR 28.01, and FPS 171, outperforming uniform 512^3 (LPIPS 0.326, PSNR 25.37, FPS 190) and uniform 256^3 (LPIPS 0.444, PSNR 23.98, FPS 457) [S1]. It also outperforms Plenoxels (640^3 grid, LPIPS 0.452, PSNR 23.29, FPS <10) [S1]. Uniform 1024^3 resolution causes Out Of Memory (OOM) on a machine with 24GB GPU memory [S1].
*   **Strengths:** Better quality (LPIPS) than uniform grids and competitors like 3DGS and Plenoxels; scalable to higher resolutions without OOM; faster rendering than some explicit voxel methods [S1].
*   **Limitations:** Requires more GPU memory than Gaussian-based methods like 3DGS; performance can degrade on scenes with large exposure variations, producing brightness boundaries and floaters that slow rendering [S1].
*   **When to Use:** When high-fidelity novel-view synthesis is required and memory is a constraint for uniform grids. [S1]
*   **When Not to Use:** When extreme speed is prioritized over quality, or on scenes with large exposure variations where brightness boundaries may cause artifacts [S1].

## Background
Adaptive Voxel Size was introduced in the context of sparse voxel rasterization for real-time high-fidelity radiance field rendering [S1]. It addresses the limitations of uniform voxel grids, which are either too memory-intensive at high resolutions or too low-quality at coarse resolutions [S1].

## Sources
[S1] Sparse Voxels Rasterization: Real-time High-fidelity Radiance Field Rendering, https://doi.org/10.1109/cvpr52734.2025.01509, fetched 2026-10-26
[S2] CanvoX: High-resolution VR Painting in Large Volumetric Canvas, https://archive.org/details/arxiv-1704.02724, fetched 2026-10-29 (unofficial)
