# Color Transfer

Also called: Reference Image Color Transfer, Style Transfer (Color)

## Overview
Color Transfer is a technique applied to improve the color match between final volume renderings and an input style image [S1]. It builds on [Reference Image Guided Colorization](13231-reference-image-guided-colorization.md) and serves as a post-processing step to align the chromatic appearance of a rendered scene with a reference aesthetic [G]. It operates on the final rendered pixel colors rather than intermediate neural features or raw volume data [G].

## How it works
Inputs: Target rendered color image $C_{target}$ (2D array of shape $H \times W \times 3$), reference style image $C_{style}$ (2D array of shape $H \times W \times 3$) [G].
Outputs: Color-adjusted image $C'_{target}$ (2D array of shape $H \times W \times 3$) [G].
Data structures: $C_{target}$ and $C_{style}$ are stored as contiguous 2D arrays of shape $H \times W \times 3$ with 32-bit floating-point values per channel [G].
1. **Rendering**: Generate the base color image $C_{target}$ from the volume data using standard volume rendering techniques (e.g., ray marching) [G].
2. **Color Space Conversion**: Convert $C_{target}$ and $C_{style}$ into a perceptually uniform color space, such as CIELAB or YCbCr, to separate luminance from chrominance [G].
3. **Statistical Alignment**: Compute the mean ($\mu$) and standard deviation ($\sigma$) of the chrominance channels for both images [G].
4. **Transformation**: Apply a linear transformation to the chrominance channels of $C_{target}$ to match the statistics of $C_{style}$:
   $$ C'_{target} = \frac{\sigma_{style}}{\sigma_{target}} (C_{target} - \mu_{target}) + \mu_{style} $$
   where $\mu_{target}$ and $\sigma_{target}$ are the mean and standard deviation of the target chrominance channels, and $\mu_{style}$ and $\sigma_{style}$ are the mean and standard deviation of the style chrominance channels [G].
5. **Recombination**: Convert the adjusted image back to the display color space (e.g., sRGB) [G].
Parameters: Color space: LAB is preferred for perceptual uniformity [G]. Channels: Typically only the 'a' and 'b' channels in LAB are transferred; the 'L' channel is preserved to maintain original brightness and contrast [G].
Edge cases: If $\sigma_{target}$ is near zero (e.g., a monochromatic region), division by zero occurs [G]. A small epsilon ($\epsilon$) should be added to the denominator [G]. Clipping may be required after conversion back to sRGB to handle out-of-gamut colors [G].

## Subtopics

### [Adaptive Instance Normalization (AdaIN)](14826-adaptive-instance-normalization-adain.md)
Aligns statistical moments of content and style feature maps to enable arbitrary style transfer without iterative optimization. It differs from standard Color Transfer by operating on intermediate neural network feature representations rather than final pixel colors, preserving structural content while applying stylistic color distributions. Choose it when arbitrary style transfer is needed without loss-based optimization.

### PhotoWCT
Employs whitening and coloring transforms (WCT) to align the feature statistics of content and style images, aiming to generate consistent and visually coherent results [S2]. It differs from standard Color Transfer by applying statistical alignments in a feature space rather than on pixel values, preserving structural fidelity while transferring artistic styles [S2]. Choose it when neural network-based stylization is required [S2].

## Operating characteristics
- **Time Complexity**: $O(N)$ where $N$ is the number of pixels, as it involves per-pixel statistical calculations and linear transformations [G].
- **Memory Complexity**: $O(N)$ to store the intermediate color representations [G].
- **Strengths**: Computationally inexpensive; simple to implement; effective for global color matching [G].
- **Limitations**: Does not account for local structural details or spatial variations in lighting; may produce color bleeding if not applied carefully to specific channels [G].
- **When to use**: When a global aesthetic match is required and computational resources are limited [G].
- **When not to use**: When local color variations or structural consistency are critical, in which case methods like Deep Image Analogy or AdaIN are preferred [G].

## Background
Color Transfer originated in image processing as a technique to harmonize colors between images [G]. In the context of volume rendering and neural radiance fields (NeRF), it has been adopted as a practical innovation to improve the visual quality of artistic renderings [S1]. Specifically, it is used in frameworks like ARF (Artistic Radiance Fields) to balance stylization and content preservation by ensuring the final rendered colors match the input style image [S1].

## Sources
[S1] ARF: Artistic Radiance Fields, https://core.ac.uk/works/391332776, fetched 2026-10-30
[S2] A survey on 3D editing based on NeRF and 3DGS, https://link.springer.com/article/10.1007/s11704-025-41176-9, fetched 2026-10-28
