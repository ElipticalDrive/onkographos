# Triangle Mesh Splatting
Also called: Laur and Hanrahan splatting

## Overview
Triangle Mesh Splatting is a volume rendering technique that approximates individual splat primitives with triangle meshes to leverage graphics hardware for rapid scan conversion [S1, unofficial]. It distinguishes itself from analytical footprint splatting methods like [Circle Splat Rendering](2981-circle-splat-rendering.md) by replacing per-pixel kernel evaluation with hardware-accelerated rasterization [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of splat primitives, each defined by position $\mathbf{p}_i$, orientation, scale, color $C_i$, and opacity $\alpha_i$ [G].
*   **Output:** A final composited image buffer containing accumulated color and opacity values [G].

**Data Structures:**
*   **Primitive Representation:** Each splat is mapped to a geometric primitive defined by position, shape parameters, and attributes [G]. The exact mesh topology and vertex layout are Not given in the sources [S1, unofficial].
*   **Vertex Attributes:** Vertices store screen-space coordinates and interpolated attributes derived from the splat's center and kernel shape [G]. Exact bit packing and field sizes are Not given in the sources [S1, unofficial].

**Steps:**
1.  **Projection:** Transform the splat's center and orientation from object space to screen space using the Model-View-Projection (MVP) matrix and perspective division [G].
2.  **Mesh Approximation:** Construct a triangle mesh that approximates the splat's footprint [S1, unofficial]. The exact construction method is Not given in the sources [S1, unofficial].
3.  **Rasterization:** Use standard graphics hardware rasterization to scan-convert the triangle mesh onto the screen [S1, unofficial]. The rasterizer determines which pixels are covered by the mesh and interpolates vertex attributes across the covered pixels [G].
4.  **Footprint Evaluation:** The footprint function $F(u,v)$ is implicitly evaluated by the hardware rasterizer during scan conversion [G].
5.  **Compositing:** Accumulate the rasterized fragments into the image buffer using front-to-back alpha blending [G].

**Formulas:**
$$ C_{out} = C_{in} \cdot (1 - \alpha_{splat}) + C_{splat} \cdot \alpha_{splat} $$
$$ \alpha_{out} = \alpha_{in} \cdot (1 - \alpha_{splat}) + \alpha_{splat} $$
where $C_{in}$ and $\alpha_{in}$ are the current buffer color and opacity, $C_{splat}$ and $\alpha_{splat}$ are the interpolated fragment color and opacity from the rasterized triangle, and the blending is applied per pixel [G].

**Parameters:**
*   **Culling:** Optional preprocessing using an octree structure to cull splats that do not contribute to the final image [S1, unofficial].
*   **Mesh Resolution:** The number of triangles used to approximate the splat [G]. Typical values are Not given in the sources [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Depth Sorting:** Splatting requires depth sorting of primitives to ensure correct front-to-back compositing [G]. Hardware rasterization alone does not sort; a software sort or depth peeling technique may be required [G].
*   **Precision:** Perspective division and rasterization precision can affect the accuracy of the footprint approximation, especially for splats near the view frustum boundaries [G].
*   **Degenerate Input:** Splats with zero scale or orientation singularities must be handled or culled before rasterization [G].

## Subtopics

### [Differentiable Triangle Splatting](8761-differentiable-triangle-splatting.md)
A real-time differentiable renderer that represents a scene as a soup of unstructured, disconnected 3D triangles and optimizes them via end-to-end gradients by rendering each triangle as a differentiable splat in screen space. It merges the adaptability of Gaussian splatting with the efficiency of triangle primitives, surpassing 3D Gaussian Splatting (3DGS), 2D Gaussian Splatting (2DGS), and 3D Convex Splatting (3DCS) in visual fidelity, training speed, and rendering throughput.

## Operating characteristics
*   **Time Complexity:** Dominated by the rasterization of triangle meshes and depth sorting of primitives [G]. Sorting splats is $O(N \log N)$ where $N$ is the number of splats [G]. Exact measured performance is Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Linear in the number of splats, storing vertex and index data for each mesh approximation [G]. Exact memory footprint is Not given in the sources [S1, unofficial].
*   **Performance:** Uses graphics hardware for rapid scan conversion [S1, unofficial]. Comparative speed metrics are Not given in the sources [S1, unofficial].
*   **Strengths:** High rendering speed via hardware acceleration, compatibility with standard graphics pipelines [S1, unofficial].
*   **Limitations:** Requires depth sorting for correct compositing [G]. Approximation quality depends on mesh resolution [G].
*   **When to Use:** Real-time volume rendering where hardware acceleration is prioritized [G].
*   **When Not to Use:** Applications requiring exact analytical kernel evaluation or artifact-free rendering of smooth volumetric data [G].

## Background
Triangle Mesh Splatting was introduced by Laur and Hanrahan as a method to improve rendering speed by approximating splats with triangle meshes and using graphics hardware for scan conversion [S1, unofficial]. It is part of the broader splatting family, which includes circular and elliptical footprint splatting [S1, unofficial].

## Sources
[S1] DTIC ADA606342: An Anti-Aliasing Technique for Splatting, https://archive.org/details/DTIC_ADA606342, fetched 2026-10-26 (unofficial)
