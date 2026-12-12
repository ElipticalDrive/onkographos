# Pre-integrated Volume Rendering for Tetrahedra

Also called: 3D Texture Mapping PT, Accurate PT, Hardware-Assisted Projected Tetrahedra with 3D Texture Mapping, PT with Accurate Opacity and Color, Röttger 3D Texture Mapping, Röttger et al. 3D Texture Mapping

## Overview
Pre-integrated Volume Rendering for Tetrahedra is an extension of the Projected Tetrahedra algorithm that uses 3D texture mapping to accurately render volumetric data with arbitrary transfer functions for both opacity and color [S3][S6, book]. It solves the problem of linear interpolation artifacts (Mach bands) inherent in the original Shirley-Tuckman algorithm by pre-computing the volume integral along the ray segment into a texture map [S3, S4]. Unlike its sibling [Hardware-Assisted Projected Tetrahedra](1729-hardware-assisted-projected-tetrahedra.md), which relies on linear opacity approximation, this method supports non-linear transfer functions without performance penalty, though it is limited by texture memory resolution [S3].

## How it works
**Inputs:**
- A tetrahedral mesh with scalar values at vertices [S3, S4].
- A chromaticity transfer function $\kappa(s)$ and a scalar optical density (opacity) transfer function $\rho(s)$, both dependent on the same scalar field $s$ [S3].
- Viewpoint and projection matrix [G].

**Outputs:**
- A color image composited into the frame buffer [S3].

**Data Structures:**
1.  **3D Texture Map:**
    -   Dimensions: Typically $64 \times 64 \times 64$ (1 MB of texture memory) [S3].
    -   Coordinates: $(l, s_f, s_b)$.
        -   $l$: Distance through the cell (ray length).
        -   $s_f$: Scalar value at the cell entry point (front face).
        -   $s_b$: Scalar value at the cell exit point (back face) [S3].
    -   Values: Each texel stores a color vector $\text{RGB}_{\text{t3D}}$ and a scalar opacity $\alpha_{\text{t3D}}$ [S3].
2.  **Vertex Attributes:**
    -   For each projected triangle vertex, three texture coordinates are computed: $l$, $s_f$, and $s_b$ [S3].

**Pre-processing (Texture Map Generation):**
The texture map is generated as a pre-processing step, typically offline [S3]. For each texel $(l, s_f, s_b)$, the values $\text{RGB}_{\text{t3D}}$ and $\alpha_{\text{t3D}}$ are calculated by numerically integrating the volume density optical model [S3]:

$$
\text{RGB}_{\text{t3D}} = \int_0^l \exp\left(-\int_0^t \rho(s_l(u)) du\right) \kappa(s_l(t)) \rho(s_l(t)) dt
$$

$$
1 - \alpha_{\text{t3D}} = \exp\left(-\int_0^l \rho(s_l(t)) dt\right)
$$

where the scalar value along the ray at distance $x$ is linearly interpolated between entry and exit:
$$
s_l(x) = s_f + \frac{x}{l}(s_b - s_f)
$$

**Rendering Steps:**
1.  **Sort:** Sort all tetrahedra back-to-front relative to the viewpoint [S3, S4].
2.  **Project:** Project each tetrahedron into screen space [S3]. Classify the projection into one to four triangles based on the intersection of the viewing ray with the tetrahedron [S4]. Identify the "thick" vertex (the projection of the 3D segment where the viewing ray intersects the tetrahedron) and "thin" vertices (other vertices on the profile) [S4].
3.  **Compute Texture Coordinates:** For each vertex of the projected triangles, set the three texture coordinates:
    -   $l$: The length of the ray segment through the tetrahedron.
    -   $s_f$: The scalar value at the entry face.
    -   $s_b$: The scalar value at the exit face.
    -   For the thick vertex, compute the color using the exact analytic form from Williams and Max, which weights the frontmost color more heavily than the rear color, rather than using the simple average $(C_0+C_1)/2$ [S4].
4.  **Rasterize and Composite:** Render the triangles by blending the sampled texture color and opacity into the frame buffer using hardware blending [S3]. The hardware interpolates the texture coordinates $(l, s_f, s_b)$ across the triangle [S3]. For each pixel, the texture is sampled to retrieve $\text{RGB}_{\text{t3D}}$ and $\alpha_{\text{t3D}}$ [S3]. The pixel color $I$ is updated using the standard alpha compositing blend operation [S3]:

$$
I' = \text{RGB}_{\text{t3D}} + (1 - \alpha_{\text{t3D}}) \times I
$$

where $I$ is the existing pixel color in the frame buffer [S3].

**Approximation (2D Texture Mapping):**
If 3D texture mapping hardware is unavailable, the 3D texture map can be approximated using two-dimensional texture mapping [S2, unofficial][S6, book].

**Edge Cases and Pitfalls:**
-   **Same Scalar Field:** The method requires that $\kappa$ and $\rho$ depend on the same scalar field [S3].
-   **Texture Memory Limits:** Accuracy is limited by texture memory size, which restricts the resolution of the 3D texture map and thus the accuracy of resampling the transfer functions [S3].
-   **Perspective Distortion:** Non-linear transformations in perspective projections reduce accuracy compared to orthographic projections [S3].
-   **Mach Bands:** While this method solves the Mach bands caused by linear opacity interpolation, the approximation using 2D texture mapping may reintroduce artifacts if the transfer functions are highly non-linear [S4][S6, book].

## Operating characteristics
-   **Time Complexity:** Linear in the number of tetrahedra. The rendering time does not depend on the number of isosurfaces or the complexity of the transfer functions [S3].
-   **Memory Complexity:** Requires texture memory proportional to the resolution of the 3D texture map. A $64^3$ map requires 1 MB [S3].
-   **Strengths:** Supports arbitrary (non-linear) transfer functions without performance penalty; allows thin peaks and unshaded isosurfaces; hardware-accelerated [S3].
-   **Limitations:** Accuracy is constrained by texture memory size; perspective projection reduces accuracy; requires pre-computation of the texture map [S3].
-   **When to use:** When arbitrary transfer functions are needed and hardware supports 3D texture mapping [S3].
-   **When not to use:** When texture memory is insufficient for the required accuracy, or when the transfer functions for color and opacity depend on different scalar fields [S3].

## Background
The method was introduced by Röttger et al. [S3][S6, book] as an extension to the Projected Tetrahedra (PT) algorithm by Shirley and Tuckman [S3, S4]. It addresses the limitations of earlier hardware-assisted methods that could only handle linear transfer functions without artifacts [S2, unofficial][S6, book]. The approach builds on the volume density optical model proposed by Williams and Max [S3, S4]. It is used for rendering 3D scalar fields and visualizing flows by rendering the "flow volume" dyed after passing through a dye-releasing polygon [S5, unofficial].

## Subtopics

### Hardware-Assisted Projected Tetrahedra
Uses 2D texture mapping to approximate opacity, suitable for linear transfer functions but prone to Mach bands with non-linear functions [S2, unofficial][S4]. Choose when 3D texture hardware is unavailable or memory is constrained [S2, unofficial]. [1729-hardware-assisted-projected-tetrahedra.md]

### GPU-based Projected Tetrahedra
Extends the projection and compositing to the GPU for flexible sorting and shading [G]. Choose for modern GPU architectures where CPU-GPU data transfer is a bottleneck [G]. [7484-gpu-based-projected-tetrahedra.md]

## Sources
[S1] Interactive Volume Rendering Techniques, https://www.scribd.com/document/479714183/Interactive-Volume-Rendering-with-Ray-Tracing, fetched 2026-10-25 (unofficial)
[S2] Overview of Volume Rendering - Stony Brook Computer Science, https://www3.cs.stonybrook.edu/~mueller/papers/volvisOverview.pdf, fetched 2026-10-27 (unofficial)
[S3] Hardware-Accelerated Volume And Isosurface Rendering Based On Cell Projection, https://www.sci.utah.edu/~jmk/papers/hardware-accelerated-volume-and.pdf, fetched 2026-10-27
[S4] Sorting and Hardware Assisted Rendering for Volume Visualization, https://digital.library.unt.edu/ark:/67531/metadc1316168/?q=procedural volume rendering, fetched 2026-10-28
[S5] Applications of texture mapping to volume and flow visualization, https://digital.library.unt.edu/ark:/67531/metadc626633/?q=volume splatting, fetched 2026-10-28 (unofficial)
[S6] Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
