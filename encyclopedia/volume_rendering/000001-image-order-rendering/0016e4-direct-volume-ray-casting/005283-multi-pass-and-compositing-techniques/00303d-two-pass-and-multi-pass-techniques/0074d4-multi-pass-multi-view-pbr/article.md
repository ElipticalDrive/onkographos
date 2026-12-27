# Multi-pass multi-view PBR

Also called: 8 MV

## Overview
Multi-pass multi-view PBR generates $N$ distinct perspective views of a 3D dataset by executing $N$ separate rendering passes, storing each view in a render target texture, and compositing them into a final spatial image [S1]. It is primarily used for auto-stereoscopic displays such as lenticular sheets or wavelength-selective filters [S1]. It differs from single-pass multi-view techniques like [Half-angle slicing](1255-half-angle-slicing.md) or [Two-pass volume rendering](1292-two-pass-volume-rendering.md) by isolating each view into its own rasterization pass, which simplifies shader logic but incurs a performance penalty proportional to $N$ [S1].

## How it works
**Inputs:** 3D volume dataset [S1]. Number of views $N$ (commonly 8) [S1]. Display type (lenticular sheet or wavelength-selective filter array) [S1]. View frustum configurations for each view [S1].

**Outputs:** Final spatial image $I(x, y)$ conforming to the auto-stereoscopic display device [S1].

**Data Structures:** $N$ target textures (render targets) $I_i$ for $i \in \{0, \dots, N-1\}$ [S1]. Each texture holds the rendered image for one view [S1]. Mask function $Mask(x, y)$ initialized once during setup based on the display type [S1].

**Steps:**
1. **Setup:** Initialize $Mask(x, y)$ based on the target hardware [S1]. For lenticular sheets, $Mask(x, y) = x \mod N$ [S1]. For wavelength-selective filter arrays, the mask incorporates RGB component masking and diagonal shifts [S1].
2. **Render Views:** For each view $i$ from $0$ to $N-1$, set the view frustum to the configuration for view $i$ [S1]. Render the 3D data into target texture $I_i$ using standard rasterization or ray-splatting techniques [S1].
3. **Composite:** Combine the $N$ target images into the final spatial image using the mask:
   $$I(x, y) = I_{\text{Mask}(x, y)}(x, y)$$
   where $I_k(x, y)$ denotes the pixel at $(x, y)$ in texture $I_k$ [S1].

**Pitfalls:** The method requires $N$ separate rendering passes, leading to an $N$-fold cost increase compared to single-view rendering [S1]. Compositing $N$ high-resolution images (e.g., 8 views of $1900 \times 1600$) requires transferring significant data (e.g., ~70MB/frame), which can bottleneck the pipeline [S1]. If pixel-fill rate is limiting, intermediate images may be rendered at sub-resolution and up-sampled during compositing, causing blurring artifacts [S1]. Geometry processing cost overhead remains at $N-1$ times the single-view cost, which is a major limiting factor for large datasets [S1].

## Subtopics

### Conventional Multi-View Rendering
A conventional approach that renders 3D data in $N$ passes using $N$ different perspective (off-axis asymmetric sheared) view frustum configurations, then combines the resulting $N$ images into a spatial image via masking [S1]. It sets itself apart from single-pass variants by using standard render-to-texture pipelines and explicit per-view masking rather than fragment-level view selection [S1]. The process involves rendering the $N$ views to $N$ target images $I_i$, then compositing them using a mask function [S1]. For lenticular sheet displays, the mask is defined as $Mask(x, y) = x \mod N$ [S1]. For wavelength-selective filter arrays, the mask incorporates RGB component masking and diagonal shifts [S1]. The method requires $N$-fold image masking and compositing, leading to an $N$-times cost increase compared to single-view rendering [S1]. If pixel-fill rate is limiting, intermediate images can be rendered at sub-resolution and up-sampled during compositing, but this causes blurring artifacts [S1]. Geometry processing cost overhead remains at $N-1$ times the single-view cost, which is a major limiting factor for large datasets [S1]. When to choose it: Not given in the sources. [G]

## Operating characteristics
* **Time Complexity:** Measured at window resolutions from 256 to 1024, performance decreases by a factor of approximately 8 compared to single-view rendering for $N=8$ [S1].
* **Memory Complexity:** Requires storage for $N$ full-resolution target images, involving transfers of ~70MB per frame for $N=8$ at $1900 \times 1600$ resolution [S1].
* **Strengths:** Uses standard render-to-texture pipelines without complex single-pass multi-view shader logic [S1].
* **Limitations:** Immense performance penalty due to separate passes; geometry processing overhead scales with $N$; potential for blurring if sub-resolution rendering is used [S1].
* **When to use:** Not given in the sources. [G]
* **When not to use:** When pixel-fill rate or memory bandwidth is a bottleneck, or when $N$ is large, as the $N$-fold cost increase becomes prohibitive [S1].

## Background
The conventional multi-view rendering approach has been used in systems such as those by SGI, Portoni et al. (2000), Schmidt and Grasnick (2002), and Miniel et al. (2004) [S1]. It was implemented and tested for 8-view auto-stereoscopic displays using wavelength-selective filter arrays with a resolution of $1900 \times 1200$ [S1]. The method was compared against single-pass vertex-based (GPU VS) and fragment-based (GPU FS) implementations [S1].

## Sources
[S1] Multi-view point splatting, https://doi.org/10.1145/1174429.1174479, fetched 2026-11-03
