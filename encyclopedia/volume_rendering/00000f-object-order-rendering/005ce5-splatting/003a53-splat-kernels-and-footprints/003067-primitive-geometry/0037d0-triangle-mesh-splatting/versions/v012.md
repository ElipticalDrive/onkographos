# Triangle Mesh Splatting
Also called: Laur and Hanrahan splatting
## Overview
Triangle Mesh Splatting is an object-order rendering technique that approximates continuous splat kernels as triangle meshes to leverage standard graphics hardware for rapid scan conversion [S1, unofficial]. It builds on the shared principles of [Primitive Geometry](6264-primitive-geometry.md) [G].
## How it works
**Inputs and Outputs:**
*   **Input:** A set of volumetric primitives defined by position, orientation, scale, and opacity/color attributes [G].
*   **Output:** A 2D image buffer with accumulated color and opacity [G].
**Data Structures:**
Not given in the sources [S1, unofficial].
**Steps:**
1.  **Approximation:** Each splat kernel is approximated by a triangle mesh [S1, unofficial].
2.  **Transformation:** The triangle vertices are transformed from object space to screen space using the Model-View-Projection (MVP) matrix, consistent with the parent [Primitive Geometry](6264-primitive-geometry.md) principles [G].
3.  **Scan Conversion:** The graphics hardware rasterizes the triangles to quickly scan convert the footprint [S1, unofficial].
4.  **Compositing:** The rasterized fragments contribute to the image buffer via alpha blending, consistent with the parent [Primitive Geometry](6264-primitive-geometry.md) principles [G].
**Formulas:**
Not given in the sources [S1, unofficial].
**Parameters:**
Not given in the sources [S1, unofficial].
**Edge Cases and Pitfalls:**
Not given in the sources [S1, unofficial].
## Subtopics

### [Differentiable Triangle Splatting](8761-differentiable-triangle-splatting.md)
Differentiable Triangle Splatting is a real-time differentiable renderer that represents a scene as a soup of unstructured, disconnected 3D triangles and optimizes them via end-to-end gradients by rendering each triangle as a differentiable splat in screen space. It merges the adaptability of Gaussian splatting with the efficiency of triangle primitives, surpassing 3D Gaussian Splatting (3DGS), 2D Gaussian Splatting (2DGS), and 3D Convex Splatting (3DCS) in visual fidelity, training speed, and rendering throughput.

## Operating characteristics
**Time and Memory Complexity:**
Not given in the sources [S1, unofficial].
**Measured Performance:**
Not given in the sources [S1, unofficial].
**Strengths and Limitations:**
The technique is used to improve rendering speed by leveraging graphics hardware for footprint scan conversion [S1, unofficial]. Limitations are not explicitly detailed in the source [S1, unofficial].
**When to Use:**
Use when hardware-accelerated scan conversion of approximated splats is desired [S1, unofficial].
## Background
Triangle Mesh Splatting was introduced by Laur and Hanrahan [S1, unofficial]. It is cited in the context of improving rendering speed by mapping view-dependent footprints to a generic footprint table or using hardware acceleration [S1, unofficial]. The method is discussed alongside other hardware acceleration approaches by Westover, Crawfis and Max, and Yagel et al. [S1, unofficial].
## Sources
[S1] DTIC ADA606342: An Anti-Aliasing Technique for Splatting, https://archive.org/details/DTIC_ADA606342, fetched 2026-10-26 (unofficial)
