# Simplified Pre-integration

Also called: Pré-integração Simplificada, Simplified Pre-integrated Volume Rendering

## Overview
Simplified Pre-integration is a fast approximation of the volume rendering integral used to accelerate ray casting by pre-computing color and opacity contributions for ray segments [S2, unofficial][S3, unofficial]. It sets itself apart from full pre-integration by neglecting color attenuation inside volume slabs, trading a deviation in total color contribution for superior performance [S3, unofficial]. This method is particularly suited for interactive scenarios where multiple transfer functions (TFs) are modified simultaneously, as it allows for rapid updates without the computational cost of full pre-integration [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D scalar volume texture (8-bit precision) [S1], a transfer function (TF) mapping scalar values to color and opacity [S1], and the geometric distance between sample points along the ray [S2, unofficial].
*   **Output:** A lookup table (LUT) storing pre-integrated color and opacity values, stored as a 3D texture indexed by scalar values and distance [S2, unofficial], or as a 2D RGBA texture [S1]. During rendering, this LUT is accessed to composite the final image [S2, unofficial].

**Data Structures:**
*   **Pre-integration Table:** A 3D texture where the x and y axes represent the scalar values sampled at two different positions of the ray, and the z-axis represents the distance between these samples [S2, unofficial]. Some implementations store the pre-integrated tables as 2D RGBA textures [S1].
*   **Transfer Function:** Represented as a lookup table with 256 entries [S1].

**Algorithm Steps:**
1.  **Pre-computation:** For every pair of scalar values $(s_1, s_2)$ sampled at two positions along a ray segment, and for a given distance $d$ between them, compute the pre-integrated color $C$ and opacity $\alpha$ using the transfer function $TF$ [S2, unofficial].
2.  **Simplification:** Unlike full pre-integration, this method neglects the attenuation of color contribution within the ray segment [S3, unofficial]. The integration assumes that the color contribution is not attenuated by the opacity of the segment itself during the pre-computation phase [S3, unofficial].
3.  **Storage:** Store the resulting $(C, \alpha)$ values in the pre-integration table indexed by $(s_1, s_2, d)$ [S2, unofficial].
4.  **Rendering:** During rasterization, for each ray segment, sample the scalar values $s_1$ and $s_2$ and the distance $d$ [S2, unofficial]. Look up the pre-computed $(C, \alpha)$ from the table [S2, unofficial].
5.  **Compositing:** Combine the looked-up color and opacity with the accumulated color and opacity from previous segments using standard front-to-back or back-to-front compositing equations [S2, unofficial].

**Formulas:**
Let $TF(s)$ return the color $c_s$ and opacity $\alpha_s$ for a scalar value $s$ [G].
In full pre-integration, the accumulated color $C_{seg}$ and opacity $\alpha_{seg}$ for a segment with endpoints $s_1, s_2$ and distance $d$ would involve integrating the differential volume rendering equation, accounting for attenuation [G].
In **Simplified Pre-integration**, the attenuation is neglected [S3, unofficial]. While the exact closed-form formula is not provided in the sources, the key distinction is that the color contribution is computed without the exponential attenuation term $e^{-\int \alpha(s) ds}$ affecting the color accumulation within the segment [S3, unofficial]. The resulting values are stored in the table [S2, unofficial].

**Parameters:**
*   **Precision:** 8-bit for volume data and TFs [S1].
*   **TF Entries:** 256 entries [S1].

**Edge Cases and Pitfalls:**
*   **Discretization Artifacts:** The method assumes a linear progression of scalar values between slices, which can introduce discretization artifacts [S2, unofficial].
*   **Color Deviation:** Neglecting color attenuation results in a deviation in the calculation of the total color contribution at each pixel compared to the physically correct result [S3, unofficial].
*   **Adaptive Sampling:** To overcome discretization artifacts, an adaptive sampling rate based on the actual information stored in the volume and the TF can be employed [S2, unofficial].

## Subtopics

### [Pre-integrated Volume Rendering with Dependent Texture Lookups](23534-pre-integrated-volume-rendering-with-dependent-texture-looku.md)
A hardware-accelerated volume rendering technique that uses 2D dependent textures to store pre-integrated color and opacity values for ray segments, allowing for high-quality rendering with diffuse and specular lighting without polygon extraction or additional interpolated slices. It replaces slice-by-slice compositing with slab-by-slab rendering using two adjacent slices. Unlike Simplified Pre-integration, which neglects color attenuation inside volume slabs, this method computes full pre-integration for both color and opacity, achieving full quality without the slicing artifacts of pre-shading or the performance cost of post-shading with extra slices.

## Operating characteristics
*   **Performance:** Guarantees superior performance compared to full pre-integration algorithms (e.g., Lum et al.), although the order of magnitude is similar [S3, unofficial]. It is significantly faster than full pre-integration, making it suitable for interactive interfaces where multiple TFs are modified [S1].
*   **Quality:** Introduces a deviation in total color contribution due to the neglect of color attenuation [S3, unofficial]. It is less accurate than full pre-integration but sufficient for the first level of interaction where multiple TFs are adjusted [S1].
*   **Memory:** Requires storage for the pre-integration table (3D or 2D texture) and the TF [S1][S2, unofficial].
*   **Use Cases:** Ideal for interactive volume visualization tools where speed is prioritized over physical accuracy, especially during initial exploration or when modifying multiple TFs simultaneously [S1].

## Background
Simplified Pre-integration is an approximation of the volume rendering integral calculations used to speed up the rendering process [S2, unofficial]. It was introduced as an alternative to full pre-integration to handle interactive scenarios more efficiently [S1][S3, unofficial]. The method is based on the observation that neglecting color attenuation within slabs provides a good balance between speed and visual quality for many interactive applications [S3, unofficial]. It is often used in conjunction with transfer function design tools to allow real-time feedback when users adjust multiple parameters [S1].

## Sources
[S1] Volume visualization and exploration through flexible transfer function design, https://doi.org/10.1016/j.cag.2008.04.004, fetched 2026-10-27
[S2] A Survey of GPU-Based Volume Rendering of ..., https://www.sci.utah.edu/~csilva/papers/rita2005.pdf, fetched 2026-10-29 (unofficial)
[S3] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
