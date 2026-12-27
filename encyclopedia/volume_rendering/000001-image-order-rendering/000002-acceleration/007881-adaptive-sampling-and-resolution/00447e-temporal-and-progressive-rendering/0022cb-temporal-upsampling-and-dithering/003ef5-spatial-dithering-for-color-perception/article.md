# Spatial Dithering for Color Perception

Also called: Half-toning / dithering methods, SLM Dithering

## Overview
Spatial dithering for color perception is a technique used in volumetric displays with single-bit-depth spatial light modulators (SLMs) to create the illusion of multi-bit color depth [S1]. It solves the problem of limited hardware color resolution by distributing quantization error spatially across the projection screen, allowing the human eye to perceive a wider color gamut than the physical device can natively produce [S1]. Unlike temporal methods that rely on frame sequencing, this approach operates within the spatial domain of a single frame or slice, often in conjunction with hardware-specific constraints like 1-bit MEMS mirrors [S1].

## How it works
The method is implemented in systems utilizing a multi-SLM projection engine where each SLM has a 1-bit depth [S1]. The core process involves processing OpenGL pipeline data through proprietary rasterization and half-toning/dithering algorithms before projection [S1].

**Inputs and Outputs:**
*   **Input:** Standard OpenGL rendering data (e.g., voxel colors, densities) [S1].
*   **Output:** 1-bit depth frames for each SLM channel (Red, Green, Blue) [S1].

**Data Structures:**
*   **SLM Frame Buffer:** A binary array corresponding to the SLM resolution (e.g., $768 \times 768$ pixels) [S1, S2]. Each element is a single bit representing the state of a micro-mirror (on/off) [S1].
*   **Color Map:** A mapping from voxel density/color values to target RGB intensities [S1].

**Steps:**
1.  **Color Quantization:** Map the desired continuous or high-bit-depth color value for each voxel to a target intensity for each of the R, G, and B channels [S1].
2.  **Dithering Application:** Apply a proprietary half-toning or dithering algorithm to the target intensity values [S1]. This algorithm distributes the quantization error to neighboring pixels or sub-pixels to preserve the average perceived brightness and color [G].
3.  **Binary Conversion:** Convert the dithered intensity values into binary states (0 or 1) for the SLM [S1].
4.  **Projection:** Project the 1-bit images from the R, G, and B SLMs onto a rotating omnidirectional diffuser screen using a color-mixing prism [S1].

**Parameters:**
*   **SLM Bit Depth:** 1-bit per SLM [S1, S2].
*   **Native Color Depth:** 3-bit per voxel (1-bit per channel) [S2].
*   **Perceived Color Depth:** Full color (via spatial dithering) [S1, S2].
*   **SLM Resolution:** $768 \times 768$ pixels [S1, S2].
*   **Update Rate:** Approximately 5 kHz [S1] or 168 µs per frame [S2].

**Edge Cases and Pitfalls:**
*   **Algorithm Disclosure:** The exact proprietary rasterization and half-toning/dithering algorithm is not disclosed in the literature [S1].
*   **Hardware Constraints:** The method is tightly coupled with specific hardware (e.g., Texas Instruments DLP technology) and optical setups (rotating screen, Lambertian diffuser) [S1].
*   **Precision:** The perceived color quality depends on the dithering algorithm's ability to preserve average brightness and color without introducing visible banding or artifacts [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spatial_dithering_for_color_perception(voxel_colors, slm_width, slm_height):
    """
    Converts high-bit-depth voxel colors to 1-bit SLM frames using spatial dithering.
    Note: The exact proprietary algorithm is not disclosed in the sources [S1].
    A standard ordered dithering implementation is provided below as a reference [G].
    """
    # Initialize binary frames for R, G, B channels
    r_frame = [[0] * slm_width for _ in range(slm_height)]
    g_frame = [[0] * slm_width for _ in range(slm_height)]
    b_frame = [[0] * slm_width for _ in range(slm_height)]

    # Standard 4x4 Bayer ordered dithering matrix [G]
    dither_matrix = [
        [ 0,  8,  2, 10],
        [12,  4, 14,  6],
        [ 3, 11,  1,  9],
        [15,  7, 13,  5]
    ]
    threshold_scale = 16.0

    for voxel in voxel_colors:
        x, y, z, r, g, b = voxel
        
        # Clamp coordinates to SLM bounds
        x = max(0, min(x, slm_width - 1))
        y = max(0, min(y, slm_height - 1))

        # Map to 0-15 range for 4-bit comparison
        target_r = int(r * threshold_scale)
        target_g = int(g * threshold_scale)
        target_b = int(b * threshold_scale)

        # Apply ordered dithering threshold
        d_r = dither_matrix[y % 4][x % 4]
        d_g = dither_matrix[y % 4][x % 4]
        d_b = dither_matrix[y % 4][x % 4]

        r_frame[y][x] = 1 if target_r > d_r else 0
        g_frame[y][x] = 1 if target_g > d_g else 0
        b_frame[y][x] = 1 if target_b > d_b else 0

    return r_frame, g_frame, b_frame
```

## Subtopics

### Perspecta Volumetric Dithering
A proprietary algorithm used in Perspecta volumetric displays that maps 3-bit color per voxel to full perceived color through dithering and quasi-halftoning on a rotating omnidirectional diffuser screen [S2]. It is distinguished by its integration with the Perspecta hardware platform and its use of a rotating screen to achieve volumetric rendering [S2]. It is chosen when using Perspecta's DLP-based microdisplay chips with 768x768 resolution and 168 µs update rates [S2]. The native color depth is 3-bit per voxel, but the perceived color depth is full color due to the dithering [S2].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The system projects approximately 200 slices of $768 \times 768$-pixel 2-D images to create a volume-filling 3-D scene at 5 kHz [S1].
*   **Scaling:** Not given in the sources.
*   **Strengths:** Enables multi-bit color perception from 1-bit hardware [S1].
*   **Limitations:** The perceived color quality depends on the dithering algorithm and viewing conditions; the method is specific to certain hardware configurations (e.g., rotating screens, DLP technology) [S1, S2].
*   **When to use:** When using volumetric displays with 1-bit SLMs and needing to render multi-bit color content [S1].
*   **When not to use:** Not given in the sources.

## Background
The method was developed for volumetric displays using Texas Instruments Digital Mirror Device (DMD) technology [S1]. The first operational system was demonstrated in March 2001 [S1]. The Perspecta system uses proprietary dithering algorithms [S2]. The technology is used in medical imaging (e.g., CT, MRI visualization), military imaging, and mathematical modeling [S1].

## Sources
[S1] 100-million-voxel volumetric display, https://doi.org/10.1117/12.480930, fetched 2026-11-01
[S2] Volumetric 3D displays and application infrastructure, https://doi.org/10.1109/mc.2005.276, fetched 2026-11-01
