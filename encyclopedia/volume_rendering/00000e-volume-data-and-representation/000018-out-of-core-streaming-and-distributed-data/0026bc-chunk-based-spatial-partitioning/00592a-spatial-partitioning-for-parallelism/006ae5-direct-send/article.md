# Direct Send
Also called: Envoi direct
## Overview
Direct Send (French: *envoi direct*) is a parallel volume rendering composition technique for object-partitioned data where each processor sends its rendered partial image directly to a designated target processor for final accumulation [S1, unofficial]. It builds on [Chunk-based spatial partitioning](3862-chunk-based-spatial-partitioning.md) and differs from sibling methods like [MPI-based Volume Partitioning](1093-mpi-based-volume-partitioning.md) by using a fixed, one-way data flow to a single compositor rather than distributed exchanges [S1, unofficial].
## How it works
**Inputs and outputs:** Standard volume rendering inputs (voxel grid, transfer function, camera) and output (final image) are assumed [G].
**Data structures:** Partial images are stored as 2D pixel buffers with opacity and color channels [G].
**Steps:**
1. **Partitioning:** The global volume domain is partitioned into chunks assigned to processors [G].
2. **Local Rendering:** Each processor renders its assigned chunk independently, producing a partial image [S1, unofficial].
3. **Direct Transmission:** Each processor sends its partial image directly to a designated target processor [S1, unofficial].
4. **Composition:** The target processor receives all partial images and composites them into the final image [S1, unofficial].
**Formulas:**
**Parameters:**
**Edge cases and pitfalls:**
## Subtopics

### Parallel Pipeline
A composition technique for object partitioning where processors are arranged in a pipeline to compose partial images [S1, unofficial]. Unlike Direct Send, which routes all partial images to a single target processor, the pipeline variant distributes composition across a linear chain of processors [S1, unofficial]. Choose this when network bandwidth is limited and processors can be arranged linearly [G]. See [Spatial Partitioning for Parallelism](16344-spatial-partitioning-for-parallelism.md).

## Operating characteristics
## Background
Introduced in the early 1990s alongside "binary swap" and parallel pipeline methods, with foundational citations by Hsu (1993) and Neumann (1993) [S1, unofficial]. It is classified as one of the base composition techniques for parallel volume rendering on clusters [S1, unofficial].
## Sources
[S1] Visualisation de données volumiques massives : application aux données sismiques, https://hal.univ-lorraine.fr/tel-01752737v1, fetched 2026-10-26 (unofficial)
