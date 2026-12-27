# DDA Optimizations (Rejected/Retained)

Also called: Boundary event counts, DDA region traversal, Explicit zero-event guards, Per-ray subtree caching, Redundant floor removal

## Overview
This article documents the empirical evaluation of various Digital Differential Analyzer (DDA) traversal optimizations within the Bend voxel renderer, distinguishing between techniques retained in the final implementation and those rejected due to performance regressions or lack of net benefit [S1, unofficial]. The default DDA crosses compressed uniform regions, motivating the search for more efficient traversal methods [S1, unofficial]. What sets this family apart from its siblings is its focus on micro-optimizations to the core DDA loop logic, such as event counting, floor operations, and boundary checks, rather than high-level parallelization strategies or shader occupancy tuning [S1, unofficial].

## Shared principles
All evaluated optimizations share a common goal: reducing the computational cost of determining the next voxel boundary along a ray without altering the visual output, as exact surfaces and image bytes are preserved across all variants [S1, unofficial]. Each method operates on the same underlying DDA state machine, which tracks the current voxel coordinates, the distance to the next boundary along each axis, and the step direction [G]. The baseline DDA relies on a binary search or simple arithmetic progression to locate the next event, while the evaluated techniques attempt to replace or guard these calculations with cheaper integer arithmetic, bounded estimates, or early-exit conditions [S1, unofficial].

## Subtopics

### DDA region traversal
Compares upstream world representations to guide traversal [S1, unofficial]. It sets itself apart by focusing on world representation comparison rather than loop arithmetic [S1, unofficial]. Choose it when optimizing path logic across regions [S1, unofficial]. [DDA region traversal](docs/dda-optimization.md)

### Corrected event counting
Replaces the baseline binary search with a bounded estimate and exact plane correction [S1, unofficial]. It sets itself apart by using exact plane correction instead of iterative search [S1, unofficial]. Choose it for CPU12 performance gains [S1, unofficial]. [Corrected event counting](docs/dda-estimate.md)

### Per-ray subtree caching
Caches traversal subtrees per ray [S1, unofficial]. It sets itself apart by reducing tree visits through caching [S1, unofficial]. Choose it when tree traversal dominates (rejected due to ownership overhead) [S1, unofficial]. [Per-ray subtree caching](docs/dda-cursor.md)

### Explicit zero-event guards
Checks for zero-length events to skip calculations [S1, unofficial]. It sets itself apart by short-circuiting advancement planes [S1, unofficial]. Choose it for early exits (rejected due to GPU regression and CPU cost) [S1, unofficial]. [Explicit zero-event guards](docs/dda-zero.md)

### Redundant floor removal
Simplifies the event estimate by removing redundant floor operations [S1, unofficial]. It sets itself apart by optimizing integer arithmetic [S1, unofficial]. Choose it for GPU batch improvements [S1, unofficial]. [Redundant floor removal](docs/dda-floor.md)

### Boundary event counts
Reuses the known integer limit for axes leaving a region [S1, unofficial]. It sets itself apart by handling boundary axes specifically [S1, unofficial]. Choose it for CPU improvements [S1, unofficial]. [Boundary event counts](docs/dda-boundary.md)

### Indexed compressed-tree storage
Uses a paged-index prototype for tree storage [S1, unofficial]. It sets itself apart by introducing memory paging [S1, unofficial]. Choose it for sparse data (rejected; accepted DDA remains) [S1, unofficial]. [Indexed compressed-tree storage](docs/dda-indexed.md)

### GPU decomposition and pixel assignment
Adds a typed Bend sweep and opt-in interleaved layout [S1, unofficial]. It sets itself apart by GPU-specific decomposition [S1, unofficial]. Choose it for large-scene GPU workloads [S1, unofficial]. [GPU decomposition and pixel assignment](docs/dda-gpu.md)

## Background
The optimizations were developed and evaluated within the Bend voxel renderer project, specifically in the context of optimizing the face renderer with shadows omitted to match minimal DDA shading [S1, unofficial]. The work is documented in a series of internal markdown files (`docs/dda-*.md`) within the `aivv73/bend-voxel` repository [S1, unofficial]. The evaluation records cumulative CPU costs, actual work counters, and complete-frame measurements across CPU1, CPU6, and CPU12 architectures, with separate GPU measurements noted for specific optimizations [S1, unofficial].

## Sources
[S1] aivv73/bend-voxel, https://github.com/aivv73/bend-voxel, fetched 2026-10-28 (unofficial)
