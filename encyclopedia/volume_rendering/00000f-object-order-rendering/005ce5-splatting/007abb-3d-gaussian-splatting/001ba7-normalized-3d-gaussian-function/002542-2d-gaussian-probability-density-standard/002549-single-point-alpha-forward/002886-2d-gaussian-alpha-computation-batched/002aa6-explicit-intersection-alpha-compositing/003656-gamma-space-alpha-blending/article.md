# Gamma-Space Alpha Blending

Also called: Gamma-Space Alpha Blending for 3DGS, Gamma-Space Splat Blending

## Overview
Gamma-Space Alpha Blending performs Gaussian alpha compositing directly in the Gamma color space to match assets trained in that space, thereby avoiding the quality loss associated with post-blend color conversion [S1, unofficial]. It is distinct from linear-space compositing methods because it assumes the input splat colors are already in the non-linear Gamma domain and requires the rendering pipeline to remain in Gamma space to preserve the intended visual appearance [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 2D Gaussian splats with colors defined in Gamma space (typically sRGB or a project-specific Gamma curve) [S1, unofficial].
*   **Output:** The final composited pixel color in Gamma space [S1, unofficial].

**Data Structures:**
The method operates on the standard Gaussian Splatting data structures (position, covariance, opacity, color) but treats the color field as a Gamma-encoded value rather than a linear radiance value [S1, unofficial].

**Steps:**
1.  **Project Configuration:** Ensure the rendering engine's project color space is explicitly set to Gamma for correct rendering of standard assets trained in Gamma space [S1, unofficial].
2.  **Alpha Compositing:** Perform the standard alpha blending accumulation using the Gamma-encoded colors directly. A `GammaToLinear` boolean flag exists to attempt color space conversion before blending, but it is disabled by default to prevent quality degradation [S1, unofficial].
3.  **Display:** Output the resulting Gamma-encoded color to the display pipeline [S1, unofficial].

**Parameters:**
*   **GammaToLinear:** Boolean flag to attempt color space conversion before blending; disabled by default to prevent quality degradation [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Incorrect Conversion:** Enabling color space conversion before alpha blending produces incorrect results and significantly lowers rendering quality [S1, unofficial].
*   **Linear Projects:** If the project must use a Linear color space (e.g., for HDRP), the 3DGS assets must be retrained using linear-space images [S1, unofficial].
*   **HDRP Limitation:** HDRP does not support Gamma mode, making Gamma-Space Alpha Blending incompatible with HDRP unless assets are retrained in linear space [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def gamma_space_blend(splats, pixel_grid):
    # Initialize output buffers for the pixel grid [G]
    out_alpha = {p: 0.0 for p in pixel_grid}
    out_color = {p: (0.0, 0.0, 0.0) for p in pixel_grid}
    # Sort splats by depth (back-to-front) [G]
    splats_sorted = sorted(splats, key=lambda s: s.depth)
    for splat in splats_sorted:
        for p in pixel_grid:
            # Compute 2D Gaussian coverage alpha for pixel p [G]
            dx, dy = p[0] - splat.mean[0], p[1] - splat.mean[1]
            a_splat = math.exp(-0.5 * (dx**2 / splat.cov[0][0] + dy**2 / splat.cov[1][1]))
            if a_splat < 1e-4:
                continue
            # Retrieve current pixel state
            a_in = out_alpha[p]
            c_in = out_color[p]
            c_splat = splat.color  # Gamma-encoded RGB
            # Perform alpha compositing in Gamma space
            a_out = a_in + a_splat * (1.0 - a_in)
            if a_out > 0.0:
                c_out = c_in + c_splat * a_splat * (1.0 - a_in)
            else:
                c_out = c_in
            out_alpha[p] = a_out
            out_color[p] = c_out
    return out_color, out_alpha
```

## Subtopics

### [DeGS Blending Array](24305-degs-blending-array.md)
The DeGS Blending Array is the final hardware execution stage in the DeGS architecture, responsible for consuming regularized rendering packets and performing dense alpha-blending. It solves the problem of computational waste caused by spatial and temporal redundancies in Gaussian Splatting by decoupling redundancy identification from blending execution, ensuring that only valid, conflict-free tasks reach the arithmetic units. Unlike coupled architectures (e.g., GSCore, GBU, GCC) that check blending conditions during execution, the Blending Array assumes all incoming work is valid, allowing it to operate as a narrow, regular arithmetic pipeline without boundary testing or dependence arbitration.

### sRGB to Linear Composite
A vertex and pixel shader pair for the sRGB→linear composite pass using a full-screen triangle [S2, unofficial]. The pixel shader reads the intermediate sRGB-blended splat accumulation texture, converts to linear, and outputs for premultiplied alpha blending onto SceneColor [S2, unofficial].

## Operating characteristics
*   **Correctness:** Essential for maintaining visual fidelity with assets trained in Gamma space. Using this method in a Linear project without retraining leads to incorrect lighting and color appearance [S1, unofficial].
*   **Limitations:** Incompatible with render pipelines that enforce Linear color space (e.g., HDRP) unless assets are retrained [S1, unofficial].
*   **When to use:** When rendering 3DGS assets trained in Gamma space and the target pipeline supports Gamma color space (e.g., Built-in Render Pipeline, URP) [S1, unofficial].
*   **When not to use:** When the project requires Linear color space for physically based rendering or HDRP support, or when assets have been retrained in Linear space [S1, unofficial].

## Background
Gamma-Space Alpha Blending is a practical adaptation for integrating 3D Gaussian Splatting (3DGS) into real-time engines like Unity [S1, unofficial]. The official 3DGS implementation trains assets in Gamma space, which simplifies the training pipeline for standard sRGB images [S1, unofficial]. However, modern rendering pipelines often prefer Linear color space for accurate lighting calculations [G]. This method addresses the constraint that no additional render texture is available to convert the color space after alpha blending, making Gamma-space compositing necessary to preserve training-time visual consistency [S1, unofficial].

## Sources
[S1] wuyize25/gsplat-unity, https://github.com/wuyize25/gsplat-unity, fetched 2026-10-27 (unofficial)
[S2] YuanBaoSMadLab/OpenSplat4D, https://github.com/YuanBaoSMadLab/OpenSplat4D, fetched 2026-10-27 (unofficial)
