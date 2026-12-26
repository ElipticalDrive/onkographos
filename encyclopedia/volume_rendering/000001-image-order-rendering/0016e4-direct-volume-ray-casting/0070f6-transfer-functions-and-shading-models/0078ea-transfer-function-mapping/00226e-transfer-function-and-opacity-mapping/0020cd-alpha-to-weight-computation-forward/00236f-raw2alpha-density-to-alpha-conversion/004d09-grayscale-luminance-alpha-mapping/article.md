# Grayscale Luminance Alpha Mapping

Also called: Alpha Channel Adjustment via Grayscale Conversion, NTSC luminance alpha mapping

## Overview
Grayscale Luminance Alpha Mapping generates a transparency mask (alpha channel) from RGB color data by computing the luminance of each voxel [S1]. It solves the problem of distinguishing object voxels from background voxels in volume rendering when the background is black and the object has varied colors, ensuring background voxels become fully transparent while preserving object visibility [S1]. It differs from sibling methods like [Alpha Computation with Alpha Mask](10549-alpha-computation-with-alpha-mask.md) which use a separate binary mask, and [Alpha-to-Extinction Conversion](13044-alpha-to-extinction-conversion.md) which maps existing alpha values to extinction coefficients, by deriving alpha directly from the intensity of the color channels using a fixed weighted sum [G].

## How it works
**Inputs and Outputs:**
- Input: An RGBA volume stack where the RGB channels contain the object color data and the background is black (0,0,0) [S1]. The existing alpha channel is typically ignored or replaced [S1].
- Output: A new RGBA volume stack where the alpha channel is replaced by the computed grayscale luminance values [S1].

**Data Structures:**
- The input is treated as a 3D array of voxels, each with four components: $R, G, B, \alpha_{old}$ [G].
- The output is a 3D array of voxels with components $R, G, B, \alpha_{new}$ [G].
- Values are typically 8-bit unsigned integers (0–255) for storage [S1].

**Steps:**
1. For each voxel in the volume, retrieve the Red ($R$), Green ($G$), and Blue ($B$) channel values [G].
2. Compute the luminance value $\alpha_{new}$ using the NTSC luminance weighting equation:
   $$ \alpha_{new} = 0.3 R + 0.59 G + 0.11 B $$
   where $R, G, B$ are the intensity values of the respective channels [S1].
3. Replace the existing alpha channel $\alpha_{old}$ with $\alpha_{new}$ [S1].
4. Retain the original $R, G, B$ values for the color channels [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def grayscale_luminance_alpha_mapping(volume_rgba):
    """
    volume_rgba: 3D list of shape (D, H, W, 4) with values in [0.0, 1.0].
    Returns: 3D list of shape (D, H, W, 4) with updated alpha channel.
    """
    def clip(val, lo, hi):
        return lo if val < lo else (hi if val > hi else val)

    D, H, W = len(volume_rgba), len(volume_rgba[0]), len(volume_rgba[0][0])
    output = [[[None for _ in range(W)] for _ in range(H)] for _ in range(D)]

    for d in range(D):
        for h in range(H):
            for w in range(W):
                r, g, b, _ = volume_rgba[d][h][w]
                alpha_new = 0.3 * r + 0.59 * g + 0.11 * b
                alpha_new = clip(alpha_new, 0.0, 1.0)
                output[d][h][w] = (r, g, b, alpha_new)
    return output
```

**Parameters:**
- Weights: $0.3$ for Red, $0.59$ for Green, $0.11$ for Blue. These are the standard NTSC luminance coefficients [S1].
- Bit depth: Typically 8-bit unsigned integer (0–255) for storage [S1].

**Edge Cases and Pitfalls:**
- **Black Background:** If the background in the RGB channels is black (0,0,0), the computed alpha will be 0, resulting in near-total transparency for background voxels [S1].
- **Color Inversion:** If color inversion was performed on the RGB channels, the background becomes black, making this method effective for creating a clean transparency mask [S1].
- **Precision:** Not given in the sources.

## Subtopics

### Alpha-to-Grayscale Intensity Mapping
Visualizes the alpha channel as grayscale intensity [S2, unofficial]. It maps the alpha value to an RGB grayscale color using a linear interpolation between black and white, saturated to the range [0,1] [S2, unofficial]. The formula is `returnValue.rgb = lerp(float3(0.0,0.0,0.0), float3(1.0,1.0,1.0), saturate(returnValue.a/_CurveParams.x))` [S2, unofficial]. This is used for visualization and debugging rather than transparency generation [G].

## Operating characteristics
- **Time Complexity:** $O(N)$ where $N$ is the number of voxels, as it requires a single pass over the volume data with constant-time arithmetic per voxel [G].
- **Memory Complexity:** $O(N)$ for the input and output volume stacks [G].

## Background
This method was described in the context of volume rendering using Amira software, where it was necessary to adjust the alpha channel of a colored image sequence to ensure only object voxels were visible [S1]. The technique uses the standard NTSC luminance formula for grayscale conversion, which is also used by tools like Photoshop [S1]. It was implemented using Amira's CastField and ChannelWorks tools to replace the default fully opaque alpha channel with the computed luminance channel [S1].

## Sources
[S1] Showing their true colors: a practical approach to volume rendering ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC2876090/, fetched 2026-10-27
[S2] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
