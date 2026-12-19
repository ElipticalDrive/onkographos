# Temporal and Progressive Rendering

Also called: Temporal Accumulation, Progressive Refinement, Checkerboard Rendering

## Overview
Temporal and Progressive Rendering encompasses methods that distribute rendering workload across multiple frames or refine an image iteratively to reduce per-frame computational cost [G]. It solves the problem of interactive latency and high rendering costs by trading per-frame noise or resolution for temporal stability and eventual convergence [G]. It distinguishes itself from static adaptive sampling by accumulating history or refining iteratively rather than computing a final image in a single pass [G].

## Shared principles
The core mechanism shared by all children is the deviation from a fixed, uniform sampling strategy [G]. Instead of casting a constant number of rays or samples per pixel/ray, the method computes a metric (such as gradient magnitude, rendering error, or temporal difference) and uses it to modulate the sampling rate or resolution [G].

Mathematically, this often involves a control loop:
1. **Metric Evaluation:** Compute a scalar value $M$ representing local complexity or error [G].
2. **Adaptation:** Adjust a parameter $P$ (step size $\Delta t$, resolution $R$, or sampling probability $w$) based on $M$ [G].
3. **Rendering/Training:** Execute the volume integral or loss computation with the adjusted parameter [G].

Common adaptation laws include:
* **Step Size Adaptation:** $\Delta t \propto \frac{1}{M}$ or $\Delta t = \min(\Delta t_{max}, \max(\Delta t_{min}, \frac{k}{M}))$ [G].
* **Resolution Control:** $R_{new} = R_{old} + \alpha \cdot (t_{target} - t_{actual})$ or threshold-based switching [G].
* **Probability Weighting:** $w_i \propto M_i$ for importance sampling [G].

All methods in this family aim to maintain visual fidelity while reducing the total number of volume queries [G].

## Subtopics

### [Temporal Upsampling and Dithering](2872-temporal-upsampling-and-dithering.md)
Combines spatial dithering with temporal accumulation to mitigate sampling artifacts in volume rendering, particularly for large-scale effects like volumetric clouds [G]. It solves the problem of slicing artifacts caused by insufficient sampling steps, which appear as structured bands, by using blue noise dithering to scatter the error into high-frequency noise that temporal upsampling blends away over time [G]. It distinguishes itself from [Checkerboard Progressive Rendering](4836-checkerboard-progressive-rendering.md) by operating on continuous ray integration steps rather than pixel grid resolution, and from [Multi-Resolution Rendering for Clouds](7260-multi-resolution-rendering-for-clouds.md) by maintaining full spatial resolution while adapting temporal stability [G].

### [Checkerboard Progressive Rendering](4836-checkerboard-progressive-rendering.md)
Reduces per-frame computational cost by tracing only half the pixels in a checkerboard pattern each frame, then blending the new results with previous frames to maintain a complete image [G]. It addresses the problem of interactive volume rendering where full-resolution ray tracing per frame is too expensive, trading per-frame noise for temporal stability [G].

### [Multi-Resolution Rendering for Clouds](7260-multi-resolution-rendering-for-clouds.md)
Limits the total number of volume samples by initially rendering the cloud volume at a low resolution to identify regions requiring detailed sampling, then accumulating the final image with higher-resolution passes in those specific areas [G]. This approach distinguishes itself from its siblings by using spatial resolution adaptation to guide sample allocation rather than relying on temporal accumulation or checkerboard patterns [G].

### [Progressive Refinement](14496-progressive-refinement.md)
Generates partial images which are gradually improved in quality as the user interacts with the crude image [G]. It solves the problem of long rendering times by providing immediate, low-fidelity feedback that refines interactively, allowing users to pause the process and see material changes without restarting [G]. Unlike static adaptive sampling which computes a final image in one pass, progressive refinement accumulates samples over time or resolution levels [G]. It sets itself apart from [Checkerboard Progressive Rendering](4836-checkerboard-progressive-rendering.md) by refining the entire image content (or pyramid components) rather than just spatially interleaving pixels, and from [Temporal Upsampling and Dithering](2872-temporal-upsampling-and-dithering.md) by often relying on spatial resolution hierarchies or sample accumulation rather than temporal history blending [G].

### [Output System Coupling Algorithm](24082-output-system-coupling-algorithm.md)
Solves the latency and quality mismatch in remote volume rendering by dynamically adjusting the number of Monte Carlo iterations per frame based on network bandwidth [G]. Unlike methods that send all intermediate images (causing lag) or only the final image (no feedback), it uses a buffer queue to decouple the high-speed renderer from the low-speed Web server, sending intermediate images with adaptive quality to balance smoothness and latency [G].

### Render Pacer
#### definition
- [S1, unofficial] A render pacer for each volume decides when a render shows the progress of a load, replacing the previous reRenderFraction/autoLoad mechanism to ensure a steady display rate independent of frame count.
#### step
- [S1, unofficial] The pacer requests a render immediately when data for a slice shown by the viewport is ready.
- [S1, unofficial] The pacer requests a render when a retrieve stage completes (IMAGE_RETRIEVAL_STAGE).
- [S1, unofficial] The pacer requests a render when a timer expires during a load (e.g., after 150–250 ms) if new slices are ready.
- [S1, unofficial] The pacer requests a render when the load completes.
#### pitfall
- [S1, unofficial] A render started by the user does not wait for the pacer.

### Quarter-Resolution Reprojection
#### step
- [S2, unofficial] Use a quarter resolution buffer to update 1 out of 16 pixels for each 4x4 block within the final image every frame.
- [S2, unofficial] Reproject the previous frame to ensure persistence.
#### history
- [S2, unofficial] Original optimization advice from Horizon Zero Dawn slides stated 'we render only 1/16 pixels' but omitted mention of jitter and quarter resolution buffer usage.

## Background
The concepts underlying temporal and progressive rendering in volume visualization have evolved alongside interactive visualization requirements. Early volume rendering often suffered from long frame times, leading to the development of progressive techniques that allow users to see a coarse result immediately [G]. In the context of medical and scientific visualization, where data streaming is common, mechanisms like the render pacer address the specific challenge of managing display rates during asynchronous data delivery [S1, unofficial]. In real-time graphics, techniques such as quarter-resolution reprojection have been adopted to maintain high frame rates in complex volumetric scenes [S2, unofficial].

## Sources
[S1] Volume textures: brick copies in the render, a recorded update copy, paced renders, and a preload that states its loader, https://github.com/cornerstonejs/cornerstone3D/issues/2966, fetched 2026-10-27 (unofficial)
[S2] Upsampling to Improve Volumetric Cloud Render Performance · Vertex Fragment, https://www.vertexfragment.com/ramblings/volumetric-cloud-upsampling/, fetched 2026-10-30 (unofficial)
