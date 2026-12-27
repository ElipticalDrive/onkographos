# YUV Color Space Shading with Glow


## Overview
This method performs volume raycasting illumination in the YUV color space to decouple luminance from chrominance [S1, unofficial]. It solves the problem of applying lighting effects while preserving color perception, and adds volumetric glow effects via auxiliary texture lookups [S1, unofficial]. It differs from standard RGB shading by operating on luminance ($Y$) and chrominance ($U, V$) channels separately, enabling specific operations like luminance clamping and glow mapping that are less intuitive in RGB [S1, unofficial].

## How it works
**Inputs:**
- Volume density/opacity field [G].
- Transfer function mapping scalar values to color and opacity [G].
- Light source positions and intensities [G].
- Camera parameters [G].
- Glow texture (optional, for volumetric glow) [S1, unofficial].

**Outputs:**
- Final pixel color in RGB [G].

**Data Structures:**
- Intermediate color buffer in YUV format (3 channels: $Y, U, V$) [S1, unofficial].
- Glow texture: 2D or 3D texture storing glow intensity or color [S1, unofficial].

**Steps:**
1. **Ray Marching:** Perform standard volume ray marching to compute accumulated density and color contributions in RGB space from the transfer function and lighting [G].
2. **RGB to YUV Conversion:** Convert the accumulated RGB color $\mathbf{C}_{rgb}$ to YUV space $\mathbf{C}_{yuv} = [Y, U, V]^T$ using the JPEG standard conversion matrix and offset [S2, unofficial].
   $$ \begin{bmatrix} Y \\ U \\ V \end{bmatrix} = \begin{bmatrix} 0.299 & 0.587 & 0.114 \\ -0.168736 & -0.331264 & 0.5 \\ 0.5 & -0.418688 & -0.081312 \end{bmatrix} \begin{bmatrix} R \\ G \\ B \end{bmatrix} + \begin{bmatrix} 0 \\ 128.0 \\ 128.0 \end{bmatrix} $$
3. **Luminance Processing:** Calculate the final luminance $Y_{final}$ as the minimum of two values [S1, unofficial].
   $$ Y_{final} = \min(L_1, L_2) $$
4. **Chrominance Interpolation:** Interpolate the chrominance values $U$ and $V$ between two values using a factor derived from the technique's output [S1, unofficial].
   $$ C_{interp} = \text{Interpolate}(C_1, C_2, \text{factor}) $$
5. **Specular Highlights:** Add specular highlights to the result [S1, unofficial].
6. **Volumetric Glow:** Realize volumetric glow by exploiting an additional texture fetch and a glow mapping function [S1, unofficial].
7. **YUV to RGB Conversion:** Convert the final YUV color $\mathbf{C}_{final\_yuv}$ back to RGB space $\mathbf{C}_{rgb}$ using the inverse JPEG standard conversion matrix [S2, unofficial].
   $$ \begin{bmatrix} R \\ G \\ B \end{bmatrix} = \begin{bmatrix} 1.0 & 0.0 & 1.402 \\ 1.0 & -0.34414 & -0.71414 \\ 1.0 & 1.772 & 0.0 \end{bmatrix} \begin{bmatrix} Y_{final} \\ U_{final} \\ V_{final} \end{bmatrix} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def yuv_shading_with_glow(rgb_accumulated, glow_texture, glow_coords, specular_term, factor, L1, L2, U_target, V_target):
    # Step 2: RGB to YUV conversion with offset [S2, unofficial]
    Y = 0.299 * rgb_accumulated[0] + 0.587 * rgb_accumulated[1] + 0.114 * rgb_accumulated[2] + 0.0
    U = -0.168736 * rgb_accumulated[0] - 0.331264 * rgb_accumulated[1] + 0.5 * rgb_accumulated[2] + 128.0
    V = 0.5 * rgb_accumulated[0] - 0.418688 * rgb_accumulated[1] - 0.081312 * rgb_accumulated[2] + 128.0

    # Step 3: Luminance processing [S1, unofficial]
    Y_final = min(L1, L2)

    # Step 4: Chrominance interpolation [S1, unofficial]
    U_interp = U + factor * (U_target - U)
    V_interp = V + factor * (V_target - V)

    # Step 5: Specular highlights [S1, unofficial]
    Y_final += specular_term

    # Step 6: Volumetric glow via texture fetch [S1, unofficial]
    glow_intensity = glow_texture[glow_coords]

    # Step 7: YUV to RGB conversion [S2, unofficial]
    R = 1.0 * Y_final + 0.0 * (U_interp - 128.0) + 1.402 * (V_interp - 128.0)
    G = 1.0 * Y_final - 0.34414 * (U_interp - 128.0) - 0.71414 * (V_interp - 128.0)
    B = 1.0 * Y_final + 1.772 * (U_interp - 128.0) + 0.0 * (V_interp - 128.0)

    return [R, G, B]
```

**Parameters:**
- Glow texture resolution: Not given in the sources. [S1, unofficial]
- Glow mapping function: Not given in the sources. [S1, unofficial]

**Edge Cases and Pitfalls:**
- Precision: YUV conversion involves floating-point arithmetic; ensure sufficient precision to avoid banding in luminance [G].
- Boundaries: Ensure glow texture coordinates are clamped or wrapped appropriately [G].
- Degenerate Input: If luminance values are negative or exceed valid ranges, clamp them before conversion [G].

## Subtopics

### RGB to YUV Conversion
Converts RGB images to YUV color space and back, using JPEG standard conversion matrices [S2, unofficial]. It uses specific 3x3 matrices for conversion and an offset array $[0, 128.0, 128.0]$ added to the YUV output [S2, unofficial].

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: Not given in the sources.
- Measured Performance: Not given in the sources.
- Scaling: Not given in the sources.
- Strengths: Decouples luminance and chrominance, enabling specific luminance operations and volumetric glow effects [S1, unofficial].
- Limitations: Requires additional texture fetches for glow [S1, unofficial].
- When to use: When volumetric glow is needed or when luminance-chrominance separation is desired for volume raycasting [S1, unofficial].
- When not to use: Not given in the sources.

## Background
Originated in the work of Timo Ropinski at the University of Münster, Germany, in 2008, as part of "Advanced Illumination Techniques for GPU-Based Volume Raycasting" [S1, unofficial]. It is used in GPU-based volume raycasting to enhance visual quality through luminance-chrominance separation and glow effects [S1, unofficial].

## Sources
[S1] GPU-Based Volume Ray-Casting with Advanced Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2008/advanced_illumination.pdf, fetched 2026-10-29 (unofficial)
[S2] weiyithu/NerfingMVS, https://github.com/weiyithu/NerfingMVS, fetched 2026-10-27 (unofficial)
