# Hardware-Assisted Projection
## Overview
Hardware-Assisted Projection is a family of volume rendering techniques that project 3D unstructured grid cells into 2D screen space and use graphics hardware rasterization to compute optical properties per pixel [S1, book]. It addresses the visibility ordering and rendering bottleneck of irregular meshes by leveraging the graphics pipeline for scan conversion and compositing [G]. See [Hardware-Assisted Polyhedron Projection](1453-hardware-assisted-polyhedron-projection.md) for arbitrary convex polyhedra, [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md) for tetrahedra, [GPU-based Projected Tetrahedra](7484-gpu-based-projected-tetrahedra.md) for GPU-offloaded classification, [Absorption-Only Radiography via Unsorted Hexahedron Projection](10255-absorption-only-radiography-via-unsorted-hexahedron-projecti.md) for unsorted hexahedra, and [Pre-integrated Volume Rendering for Tetrahedra](16501-pre-integrated-volume-rendering-for-tetrahedra.md) for pre-integrated transfer functions [G].

## Shared principles
The family projects 3D cells into 2D screen space, decomposes them into rasterizable primitives (typically triangles), and composites them using hardware blending in back-to-front order [S1, book]. Cells must be sorted back-to-front relative to the viewpoint before rendering [S1, book]. To avoid interpolation artifacts, methods utilize 2D texture mapping hardware to accelerate opacity interpolation and provide correct per-pixel opacity values [S1, book].

## Subtopics

### [Hardware-Assisted Polyhedron Projection](1453-hardware-assisted-polyhedron-projection.md)
Hardware-Assisted Polyhedron Projection is a technique for volume rendering arbitrary unstructured grids composed of convex polyhedral cells by projecting 3D cells into 2D screen space and using hardware rasterization to compute optical properties per pixel. It solves the problem of efficiently rendering complex, non-uniform volumetric data by leveraging the graphics pipeline for scan conversion and compositing, avoiding the memory bandwidth bottlenecks of raycasting. Unlike raycasting, which groups connected cells to exploit coherence, this method disperses connected cells widely to achieve static load balancing in parallel environments. It provides the specific geometric subdivision and data distribution strategies required for arbitrary convex polyhedra.

### [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md)
Hardware-Assisted Projected Tetrahedra (HAPT) is a flexible, highly efficient volume rendering method grounded on the original Projected Tetrahedra (PT) algorithm. It solves the visibility ordering and rendering bottleneck of irregular tetrahedral meshes by streaming sorted tetrahedra as point primitives, decomposing them into triangles in a geometry shader, and evaluating the volume ray integral per fragment during rasterization. Unlike its sibling [PTINT](1861-tetrahedral-projection-with-partial-pre-integration.md), which requires a two-pass approach with GPU read-back, HAPT performs the entire rendering pipeline in a single GPU pass, eliminating auxiliary data structures and reducing GPU memory consumption.

### [GPU-based Projected Tetrahedra](7484-gpu-based-projected-tetrahedra.md)
GPU-based Projected Tetrahedra is a method for interactive volume rendering of unstructured scalar data that offloads the geometric classification and decomposition of tetrahedral cells to the graphics processing unit (GPU) using programmable vertex shaders. It solves the bottleneck of CPU-based tetrahedron classification and sorting, enabling the visualization of tens of millions of cells at interactive frame rates. Unlike its sibling [Hardware-Assisted Polyhedron Projection](1453-hardware-assisted-polyhedron-projection.md), which handles general polyhedra, this method is specialized for tetrahedra by using a fixed-topology "basis graph" to map geometric computations to the GPU. It differs from [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md) by explicitly utilizing vertex shaders to perform the classification and decomposition logic within the graphics pipeline, rather than relying on pre-computed geometry or hybrid CPU/GPU sorting strategies.

### [Absorption-Only Radiography via Unsorted Hexahedron Projection](10255-absorption-only-radiography-via-unsorted-hexahedron-projecti.md)
This method simulates X-ray radiographs for curvilinear hexahedral meshes by accumulating optical thickness additively, thereby eliminating the need for a global back-to-front visibility sort. It differs from its parent [Hardware-Assisted Projection](5625-hardware-assisted-projection.md) by exploiting the commutative property of addition in the absorption-only regime ($J=0$) to allow unsorted rendering, and from [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md) by supporting direct projection of hexahedral cells to reduce mesh storage and rendering overhead.

### [Pre-integrated Volume Rendering for Tetrahedra](16501-pre-integrated-volume-rendering-for-tetrahedra.md)
Pre-integrated Volume Rendering for Tetrahedra is an extension of the Projected Tetrahedra algorithm that uses 3D texture mapping to accurately render tetrahedral volume cells with arbitrary transfer functions for both opacity and color. It solves the problem of linear interpolation artifacts (Mach bands) inherent in the original PT algorithm by pre-computing the volume rendering integral into a texture map, allowing hardware-accelerated compositing without per-pixel integration. Unlike the Hardware-Assisted Polyhedron Projection method which relies on linear opacity approximation, this method provides exact opacity calculation for constant extinction coefficients and supports arbitrary non-linear transfer functions.

### Pre-sorted Tetrahedral Rendering
**Steps:**
- Sorting: Sort the cells before they are split into tetrahedra [S1, book].
- Acceleration: Utilize 2D texture mapping hardware to accelerate opacity interpolation and provide correct per-pixel opacity values to avoid artifacts [S1, book].

**Pitfalls:**
- Can only handle linear transfer functions without artifacts [S1, book].

## Background
The method builds on [Projected Tetrahedra](877-projected-tetrahedra.md), which generates triangles that may be rendered by hardware acceleration [S1, book]. Stein et al. [312] introduced sorting cells before splitting them into tetrahedra and utilizing 2D texture mapping hardware to accelerate opacity interpolation [S1, book]. Röttger et al. [272] later introduced preintegrated volume rendering to handle arbitrary transfer functions [S1, book].

## Sources
[S1] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
