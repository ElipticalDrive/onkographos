# Temporal Upsampling and Dithering

Also called: Temporal Upsampling

## Overview
Temporal Upsampling and Dithering combines spatial dithering with temporal accumulation to mitigate sampling artifacts in volume rendering, particularly for large-scale effects like volumetric clouds [S1, unofficial]. It solves the problem of slicing artifacts caused by insufficient sampling steps, which appear as structured bands, by using blue noise dithering to scatter the error into high-frequency noise that temporal upsampling blends away over time [S1, unofficial]. It distinguishes itself from [Checkerboard Progressive Rendering](4836-checkerboard-progressive-rendering.md) by operating on continuous ray integration steps rather than pixel grid resolution, and from [Multi-Resolution Rendering for Clouds](7260-multi-resolution-rendering-for-clouds.md) by maintaining full spatial resolution while adapting temporal stability [G].

## How it works
The method operates in two phases: spatial dithering during ray marching and temporal accumulation during frame blending [G].

**Inputs and Outputs:**
*   **Input:** Current frame color buffer, previous frame color buffer (history), previous frame depth/velocity buffers, volume density field, and a blue noise dither pattern [G].
*   **Output:** Final composited color buffer at full resolution [G].

**Data Structures:**
1.  **History Buffer:** A texture storing the accumulated color $C_{prev}$ from the previous frame [G].
2.  **Velocity/Depth Buffer:** Stores per-pixel motion vectors or depth values to enable reprojection of the history buffer to the current frame's coordinate system [G].
3.  **Blue Noise Texture:** A 2D texture containing precomputed blue noise values $N(x,y)$, typically normalized to $[0, 1]$ [G].

**Algorithm Steps:**

1.  **Ray Marching with Dithering:** For each pixel, perform ray marching through the volume [G]. To break up regular sampling patterns, add a dithering offset to the step size or the starting position of the ray march [G].
    *   Let $N_{step}$ be the number of steps [G].
    *   Let $N(x,y)$ be the blue noise value sampled at the pixel's screen coordinates [G].
    *   The dithered step size $\Delta t_{dither}$ is calculated as:
        $$ \Delta t_{dither} = \Delta t_{base} \cdot (1 + \alpha \cdot (N(x,y) - 0.5)) $$
        where $\Delta t_{base}$ is the nominal step size and $\alpha$ controls the dithering magnitude [G].
    *   Alternatively, the initial ray origin or step index can be jittered using the noise value [G]. This introduces high-frequency noise that temporal upsampling reduces [S1, unofficial].
2.  **Temporal Accumulation (Upsampling):** After computing the current frame's color $C_{curr}$, blend it with the reprojected previous frame's color $C_{prev\_reproj}$ to form the output $C_{out}$ [G].
    *   **Reprojection:** Use the depth and velocity buffers to map $C_{prev}$ from the previous frame's pixel coordinates to the current frame's coordinates [G]. Let $C_{prev\_reproj}(x,y)$ be the color value at $(x,y)$ in the current frame derived from the previous frame [G].
    *   **Blending:** Compute the final color using a weighted average:
        $$ C_{out}(x,y) = w \cdot C_{curr}(x,y) + (1 - w) \cdot C_{prev\_reproj}(x,y) $$
    *   The weight $w$ is typically determined by the temporal difference or a fixed decay factor [G].
    *   **Clipping/Guard:** If the depth difference between $C_{curr}$ and $C_{prev\_reproj}$ exceeds a threshold, discard the history contribution to prevent ghosting artifacts [G].

**Parameters:**
*   **Dither Strength ($\alpha$):** Controls the magnitude of step size variation. Too low results in visible bands; too high results in excessive grain [G].
*   **Blend Weight ($w$):** Controls the temporal smoothing between current and reprojected history [G].
*   **Blue Noise Scale:** The frequency of the blue noise pattern, typically matching the rendering pass resolution [G].

**Edge Cases and Pitfalls:**
*   **Ghosting:** If objects move rapidly or the velocity buffer is inaccurate, reprojection will fail, causing ghosting. A depth-based discard is essential [G].
*   **Convergence Time:** Dithering introduces noise that takes several frames to average out. Fast-moving scenes may exhibit visible temporal flicker if the blend weight is too low or the history is discarded too aggressively [G].
*   **Precision:** Floating-point precision in the ray marching integration can interact with dithering. Ensure sufficient precision in the density accumulation to avoid quantization errors that dithering cannot smooth [G].
*   **Dynamic Step Adjustment:** When density sampling returns empty for consecutive frames, increase the step size to twice the previous value and increase the mipOffset; when density is non-empty, step back and restore the original step size and mipOffset [S1, unofficial].

## Subtopics

### [Temporal Anti-Aliasing with Anti-Smear](3614-temporal-anti-aliasing-with-anti-smear.md)
Temporal Anti-Aliasing with Anti-Smear is a post-processing technique that blends the current frame's color with an accumulated history buffer using pixel velocity for reprojection to remove dither patterns and temporal aliasing. It distinguishes itself from standard TAA by including an anti-smear feature that discards accumulated pixels when large depth differences are detected, preventing ghosting artifacts.

### [Spatial Dithering for Color Perception](9884-spatial-dithering-for-color-perception.md)
Spatial dithering for color perception is a technique used in volumetric displays with single-bit-depth spatial light modulators (SLMs) to create the illusion of multi-bit color depth. It solves the problem of limited hardware color resolution by distributing quantization error spatially across the projection screen, allowing the human eye to perceive a wider color gamut than the physical device can natively produce. Unlike temporal methods that rely on frame sequencing, this approach operates within the spatial domain of a single frame or slice, often in conjunction with hardware-specific constraints like 1-bit MEMS mirrors.

### Jittered Dithering Distributions
Jittered Dithering Distributions is a specific algorithm for generating pseudo-uniform point distributions based on a regular 2D grid, originally proposed by Mitchell [S2, unofficial]. It is used to determine the spatial placement of samples or splats [S2, unofficial]. It distinguishes itself from uniform random sampling by reducing clumping and from grid sampling by breaking up regular patterns [G]. It is chosen when a uniform distribution of points is needed quickly without complex rejection sampling [G]. The algorithm creates a regular 2D grid with sixteen times as many grid cells as the desired number of points [S2, unofficial]. Each cell $(i,j)$ is visited in left-to-right and top-to-bottom order [S2, unofficial]. A potential $D_{i,j}$ is calculated using the function:
$$ D_{i,j} = \frac{4D_{i-1,j} + D_{i-1,j-1} + 2D_{i,j-1} + D_{i+1,j-1}}{8} + R $$
where $R = \text{random}()$ is a random value [S2, unofficial]. If $D_{i,j}$ is greater than the threshold of one-half, a jittered point is selected at cell $(i,j)$, and the potential $D_{i,j}$ is reduced by one [S2, unofficial]. Approximately 1/16th of the data points are selected [S2, unofficial]. A pitfall is that modifying the threshold or random increment to generate weighted point densities produces regular patterns in the splats and causes the number of dots deposited to vary widely from the expected number [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [G]
*   **Memory Complexity:** Not given in the sources. [G]
*   **Performance:** Allows for significant reduction in the number of steps per frame by trading spatial accuracy for temporal stability, which is effective for volumetric clouds [S1, unofficial].
*   **Strengths:** Eliminates slicing artifacts without requiring massive increases in sampling rates. Effective on both high-end and mid-range hardware when combined with resolution scaling [S1, unofficial].
*   **Limitations:** Introduces temporal latency and potential ghosting. Not suitable for scenes with rapid, non-predictable motion or where exact spatial accuracy is required [G].
*   **When to use:** Large-scale volumetric effects like clouds, fog, or smoke where performance is constrained but visual quality must remain high [S1, unofficial].
*   **When not to use:** Scenes with fast-moving small objects, or where temporal consistency is not desired (e.g., some scientific visualizations) [G].

## Background
The technique is rooted in real-time rendering optimizations for volumetric effects, particularly in game engines [G]. The specific combination of blue noise dithering and temporal upsampling for volume clouds was detailed in discussions regarding the implementation of volumetric cloud effects in modern game engines, such as those found in Unreal Engine's High Definition Render Pipeline (HDRP) or similar custom engines [S1, unofficial]. The use of blue noise for dithering is a well-established technique in computer graphics for error diffusion, while temporal upsampling is a core component of modern temporal anti-aliasing (TAA) systems [G]. The integration of these two for volume rendering addresses the specific challenge of ray-marching artifacts in real-time environments [G].

## Sources
[S1] 体积云效果的实现，游戏世界的云合雾集, https://leihuo.163.com/institution/news/20230719/38423_1099592.html, fetched 2026-10-30 (unofficial)
[S2] Multivariate volume rendering, https://www.osti.gov/biblio/495676, fetched 2026-10-26 (unofficial)
