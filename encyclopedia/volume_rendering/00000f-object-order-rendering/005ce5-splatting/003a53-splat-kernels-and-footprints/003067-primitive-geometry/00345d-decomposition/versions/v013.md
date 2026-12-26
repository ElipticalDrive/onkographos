# Decomposition
## Overview
Decomposition is a volume rendering technique that converts a volumetric data set into geometric primitives, such as spheres or slices, which are placed in space, scaled, and colored based on a mapping [S1][S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A volumetric data set $V$ and a transfer function $T$ [S1][S2, unofficial].
*   **Output:** A 2D image [G].

**Data Structures:**
The method generates a list of primitives [S1][S2, unofficial]. Each primitive $P_i$ stores:
1.  **Geometry:** Position $\mathbf{p}_i$, scale/size $s_i$, and type (sphere or slice) [S1][S2, unofficial].
2.  **Attributes:** Color $\mathbf{c}_i$ and opacity $\alpha_i$ derived from the mapping $T$ [S1][S2, unofficial].

**Steps:**
1.  **Decomposition:** Convert the data set $V$ into geometric primitives (spheres or slices) [S1][S2, unofficial].
2.  **Mapping:** Place the primitives in space and scale/color them based on the mapping $T$ [S1][S2, unofficial].
3.  **Transformation:** Transform object-space positions to screen space using the Model-View-Projection matrix and apply perspective division [G].
4.  **Footprint Evaluation:** Compute the 2D footprint function $F(u,v)$ for each primitive at pixel coordinates $(u,v)$ [G].
5.  **Rendering:** Spheres are splatted using a radial footprint kernel [G]. Slices are rendered as pseudo-colored textures or height maps [S2, unofficial].
6.  **Compositing:** Accumulate the splatted contributions into the image buffer using front-to-back alpha blending [G].

**Formulas:**
$$ C_{out} = C_{in} \cdot (1 - \alpha_{splat}) + C_{splat} \cdot \alpha_{splat} $$
$$ \alpha_{out} = \alpha_{in} \cdot (1 - \alpha_{splat}) + \alpha_{splat} $$
where $\alpha_{splat}$ is the primitive opacity modulated by the footprint function value $F(u,v)$ at the pixel [G].

**Parameters:**
*   **Primitive Type:** Sphere or slice [S1][S2, unofficial].
*   **Mapping Function:** User-defined mapping from data values to color/opacity [G].
*   **Scale Factor:** Relationship between data value and primitive size [G].

**Edge Cases and Pitfalls:**
*   **Occlusion:** Spheres may occlude each other, requiring depth sorting or alpha blending [G].
*   **Data Representation:** The choice between spheres and slices affects visual continuity and performance [G]. Slices are commonly used for further processing like segmentation [S2, unofficial].
*   **Boundary Precision:** Footprint evaluation must handle non-integer pixel coordinates and degenerate primitives correctly [G].

## Subtopics

### [Curve-Skeleton Decomposition](8486-curve-skeleton-decomposition.md)
Represents a volumetric object as a 1D line-like structure (skeleton) to enable bend, move, re-pose, and sweep transformations. It sets itself apart from direct volume deformation by separating geometric abstraction from rendering, enabling fast manipulation with minimum geometric processing. Choose it when interactive manipulation of volumetric data is required.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Measured Performance:** Not given in the sources. [G]
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Slices can be used for further processing like segmentation [S2, unofficial].
*   **Limitations:** Not given in the sources. [G]
*   **When to use:** Not given in the sources. [G]
*   **When not to use:** Not given in the sources. [G]

## Background
Decomposition methods are one of the five main categories of volume rendering techniques that operate in image order, alongside MIP, X-Ray, Iso-surface, and Transparent rendering [S1][S2, unofficial]. The technique was described in early surveys of interactive volume rendering, such as those by Scheuermann et al. [SM00] and others [LCN98, HJ04], as cited in [S1][S2, unofficial].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
