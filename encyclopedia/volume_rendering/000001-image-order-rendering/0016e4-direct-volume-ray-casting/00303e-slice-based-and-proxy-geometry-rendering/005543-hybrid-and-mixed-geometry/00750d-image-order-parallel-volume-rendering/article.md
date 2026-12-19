# Image-order parallel volume rendering

Also called: Parallel image-order rendering, Screen-space decomposition volume rendering

## Overview
Image-order parallel volume rendering is a distributed rendering approach that decomposes the computational task by assigning distinct, non-overlapping regions of screen space to each processor [S1]. Unlike [Object-order parallel volume rendering](23166-object-order-parallel-volume-rendering.md), which distributes the volume dataset itself, this method eliminates the need for ordered image composition but scales worse due to data duplication and suffers from view-dependent load imbalance [S1].

## How it works
The method builds on the shared principles of the [Hybrid and Mixed Geometry](15423-hybrid-and-mixed-geometry.md) family, specifically depth sorting, attenuation handling, and compositing [G]. The parallelization strategy proceeds as follows:
1. Assign non-overlapping regions of screen space to each processor [S1].
2. Each processor renders its assigned screen region to produce a non-overlapping image [S1].
3. Combine the non-overlapping images without an ordered composition step [S1].

**Pitfalls and Edge Cases**:
*   Data duplication across processors is required depending on the view, which reduces scalability with data size [S1].
*   Performance is highly sensitive to view orientation; certain views may leave some processors with little or no work [S1].
*   As the model moves or the view orientation changes, the source volume data required at a given processor shifts, requiring dynamic data redistribution [S1].

## Subtopics

### [Object-order parallel volume rendering](23166-object-order-parallel-volume-rendering.md)
A distributed approach that decomposes the task by distributing the volume dataset across processors. It avoids data duplication, scales better with data size, and is less sensitive to view orientation compared to image-order methods. When to choose it: Not given in the sources.

## Operating characteristics
*   **Scalability**: Scales worse with data size compared to object-order methods due to the necessity of data duplication across processors [S1].
*   **Performance Sensitivity**: Highly sensitive to view orientation, as certain views may leave some processors idle [S1].
*   **Communication Overhead**: Requires dynamic data redistribution as the model or view changes, since the required source volume data per processor shifts [S1].
*   **Composition**: Eliminates the need for ordered image composition, simplifying the final assembly step [S1].

## Background
Not given in the sources.

## Sources
[S1] Using High-Speed WANs and Network Data Caches to Enable Remote and Distributed Visualization, https://doi.org/10.5555/370049.370397, fetched 2026-10-26
