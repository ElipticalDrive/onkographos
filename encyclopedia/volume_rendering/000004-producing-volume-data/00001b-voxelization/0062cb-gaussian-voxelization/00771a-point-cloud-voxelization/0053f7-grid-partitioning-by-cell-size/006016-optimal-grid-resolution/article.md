# Optimal Grid Resolution
Also called: Cell Size Selection
## Overview
Optimal Grid Resolution selects a uniform cell edge length for a regular 3D grid to balance traversal efficiency against memory overhead [S1, unofficial]. It addresses the trade-off where too many cells cause slow traversal, heavy memory usage, and poor cache utilization, while too few cells result in excessive objects per cell [S1, unofficial]. Unlike adaptive partitioning methods, it relies on global statistical averages of object size rather than local density variations [S1, unofficial].
## How it works
**Inputs:**
- A set of objects or points to be voxelized [S1, unofficial].
- The bounding box (BBox) of the scene or object set [S1, unofficial].
- The total number of objects $N$ [S1, unofficial].

**Outputs:**
- The optimal cell edge length $s$ [S1, unofficial].

**Method:**
The method applies two primary heuristics to determine $s$, followed by a geometric constraint [S1, unofficial].

1. **Primary Heuristic (Object Size):** Calculate the average spatial extent of the input objects, typically measured via their bounding boxes [S1, unofficial]. Set the cell edge length to approximately this average size [S1, unofficial].
2. **Fallback Heuristic (Count-Based):** If the average object size is unknown or too expensive to compute, estimate the cell edge length using the total object count [S1, unofficial]:
   $$ s = \sqrt[3]{N} $$
   [S1, unofficial].
3. **Cuboid Constraint:** Adjust the final spacing to ensure the resulting cells are cuboid-like [S1, unofficial].

**Parameters:**
- $N$: Total number of objects [S1, unofficial].
- $s$: Selected cell edge length [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Teapot in a Stadium Problem:** Regular grids cannot adapt to varying local geometry densities, making a single global $s$ suboptimal for scenes with large empty spaces mixed with dense clusters [S1, unofficial].
- **Cache Utilization:** Poorly chosen cell sizes can lead to bad cache utilization, as macro blocks may fail to fit entirely within L2 cache [S1, unofficial].
- **Precision and Bounds:** The sources do not specify numerical precision limits or explicit memory bounds for $s$ [G].

## Subtopics

### [GridParams Computation from Atoms](25012-gridparams-computation-from-atoms.md)
Computes concrete grid geometry (bounds, dimensions, spacing) from atomic data, applying padding and alignment rules. It builds on [Grid Partitioning by Cell Size](15111-grid-partitioning-by-cell-size.md) by translating the optimal resolution heuristic into concrete grid geometry.

## Operating characteristics
**Time Complexity:** Not given in the sources. [G]
**Memory Complexity:** Not given in the sources. [G]
**Performance:**
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Poor performance on scenes with high density variance due to the Teapot in a Stadium Problem [S1, unofficial].
- **When to Use:** Not given in the sources. [G]
- **When Not to Use:** Not given in the sources. [G]

## Background
The method originates from computer graphics acceleration data structures for voxel-based rendering and collision detection [S1, unofficial]. It was popularized in lecture materials on Advanced Computer Graphics by G. Zachmann (2013) as a heuristic for balancing voxel grid efficiency [S1, unofficial].

## Sources
[S1] Advanced Computer Graphics, https://cgvr.cs.uni-bremen.de/teaching/cg2_13/folien/03%20-%20Acceleration%20data%20structures.pdf, fetched 2026-10-24 (unofficial)
