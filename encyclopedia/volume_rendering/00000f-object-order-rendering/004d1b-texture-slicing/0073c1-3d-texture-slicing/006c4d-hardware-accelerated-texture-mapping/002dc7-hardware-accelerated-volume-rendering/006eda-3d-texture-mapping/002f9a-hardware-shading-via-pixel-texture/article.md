# Hardware Shading via Pixel Texture

Also called: Quantized Normal Shading, Volume Ray Tracing via 2D Texture Packing

## Overview
Hardware Shading via Pixel Texture adds shading to texture-memory based volume rendering to increase visual quality with negligible cost [S2]. It distinguishes itself from standard volume texture sampling by encoding surface normals into a 2D pixel texture and using nearest-neighbor interpolation to avoid the redundancy and truncation errors associated with standard hardware interpolation [S2]. It also supports volume ray tracing by packing all sample points into a 2D texture and processing them in a single pixel shader call [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volume dataset containing density and radiance fields, a 2D pixel texture containing quantized normals, and a view direction [S1, S2].
*   **Output:** A shaded 2D image where lighting is applied to the volume data [S2].

**Data Structures:**
*   **Pixel Texture:** A 2D texture used to store lighting information [S2]. Specifically, it stores quantized surface normals [S2].
    *   **Layout:** The first 8 bits of the quantized normal are encoded in the Red channel, and the second 8 bits are encoded in the Green channel [S2].
    *   **Interpolation:** Nearest-neighbor interpolation is used for pixel texture lookups to prevent redundancy and truncation errors [S2].

**Steps:**
1.  **Encode Normals:** Surface normals for the volume samples are encoded using a 16-bit quantization scheme [S2].
2.  **Pack Normals:** The quantized normals are packed into a 2D pixel texture, with the first 8 bits placed in the Red channel and the second 8 bits in the Green channel [S2].
3.  **Generate Shading Texture:** The shading pixel texture is generated on a per-view basis in software [S2]. This operation has minimal performance cost and could be performed in hardware [S2].
4.  **Pack Sample Points:** All sample points from the volume are packed into a 2D texture [S1].
5.  **Render Quad:** A quad of the same size as the packed sample points is drawn to trigger the pixel shader [S1].
6.  **Volume Ray Tracing:** Inside the pixel shader, volume ray tracing is performed for all sample points [S1].
    *   **Termination:** The tracing of a ray is terminated if it exits the volume [S1].
7.  **Lighting:** Quantized normals are lit using the 2D pixel texture, which is equivalent to a 16-bit 1D nearest-neighbor lookup [S2].
8.  **Combine Channels:** Density $\tilde{D}(x)$ and reflected radiance $R(x)\tilde{D}(x)$ are stored in different color channels [S1]. Dividing the radiance channel by the density channel yields $R(x)$, and adding $R(x)$ to $\tilde{D}(x)$ yields the final density $D(x)$ [S1].

**Formulas:**
*   **Lighting Combination:** The final density $D(x)$ is derived from stored channels $\tilde{D}(x)$ and $R(x)\tilde{D}(x)$:
    $$ D(x) = \tilde{D}(x) + \frac{R(x)\tilde{D}(x)}{\tilde{D}(x)} = \tilde{D}(x) + R(x) $$
    [S1]

**Parameters:**
*   **Quantization:** 16-bit quantization scheme for normals [S2].
*   **Interpolation:** Nearest-neighbor [S2].

**Edge Cases and Pitfalls:**
*   **Interpolation Artifacts:** Standard hardware interpolation of normals causes redundancy and truncation errors [S2]. Using nearest-neighbor interpolation avoids these issues [S2].
*   **View Dependency:** The shading pixel texture must be regenerated on a per-view basis in software, which can be a bottleneck if not optimized [S2].

## Subtopics

### [Quantized Normal Shading via Pixel Texture](6549-quantized-normal-shading-via-pixel-texture.md)
Quantized Normal Shading via Pixel Texture is a hardware-accelerated volume rendering technique that encodes surface normals into a 2D pixel texture to provide shading while avoiding the redundancy and truncation errors associated with standard hardware interpolation. It distinguishes itself from standard volume texture sampling by using a dedicated 2D texture lookup for lighting calculations, ensuring that the quantized normal data is retrieved without interpolation artifacts.

### [Line Bundles](7701-line-bundles.md)
Line Bundles is a hardware-accelerated technique for visualizing 3D vector fields by rendering and compositing many semitransparent line segments to produce an anisotropic volume rendering result. It solves the problem of conveying both velocity magnitude and directionality simultaneously, addressing the limitation of standard volume rendering which may lack clear directionality. Unlike standard volume rendering, Line Bundles clearly evidences directionality by orienting the line segments along the flow field. It builds on [Hardware Shading via Pixel Texture](6056-hardware-shading-via-pixel-texture.md) by extending the concept of splats to composite collections of antialiased lines in a back-to-front manner.

### Hardware-Accelerated Volume Rendering (Gouraud Alpha Shading)
This variant combines hardware shading with interpolation similar to Gouraud shading [S3, unofficial]. Color and opacity are defined for each vertex of a polygon, and the graphics hardware automatically interpolates these values between vertices [S3, unofficial].

**Formula:**
The mapping to the emission-absorption model uses the hardware blending equation:
$$ C_{\text{new}} = \alpha C + (1 - \alpha) C_{\text{old}} $$
[S3, unofficial]

This is equivalent to the emission-absorption model:
$$ I(s_k) = b_k + \theta_k I(s_{k-1}) $$
[S3, unofficial]

By identifying $I(s_k) = C_{\text{new}}$, $b_k = \alpha C$, $\theta_k = 1 - \alpha$, and $I(s_{k-1}) = C_{\text{old}}$, the hardware blending performs the volume integration [S3, unofficial].

**Parameter:**
If emission and absorption coefficients are constant within a voxel, color $C$ is proportional to the emission coefficient or source term $q_0$ [S3, unofficial].

## Operating characteristics
*   **Performance Cost:** The performance cost of generating the shading pixel texture is minimal [S2]. Shading increases quality with negligible cost compared to previous work that lacked shading [S2].
*   **Strengths:** Dramatically increases the quality of renderings by adding shading [S2]. Avoids interpolation artifacts for normals [S2].
*   **Limitations:** Requires per-view generation of the shading texture in software (though this could be done in hardware) [S2].

## Background
*   **Origin:** The method is described in the context of interactive volume rendering using multi-dimensional transfer functions [S2].
*   **History:** Previous work with texture-memory based volume rendering often lacked shading [S2]. This method was introduced to address that gap [S2].
*   **Usage:** Used in volume rendering pipelines on hardware such as GeForce3 and Octane2 [S2].

## Sources
[S1] Gradient‐based Interpolation and Sampling for Real‐time Rendering of Inhomogeneous, Single‐scattering Media, https://doi.org/10.1111/j.1467-8659.2008.01343.x, fetched 2026-10-27
[S2] PDF Interactive Volume Rendering Using Multi-Dimensional Transfer Functions ..., https://publications.sci.utah.edu/publications/jmk01/simian-paper.pdf, fetched 2026-10-27
[S3] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
