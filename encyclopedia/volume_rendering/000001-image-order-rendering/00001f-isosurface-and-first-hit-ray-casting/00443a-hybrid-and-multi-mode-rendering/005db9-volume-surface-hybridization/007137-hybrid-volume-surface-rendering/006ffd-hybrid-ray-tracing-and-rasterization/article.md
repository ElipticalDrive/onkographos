# Hybrid Ray Tracing and Rasterization
Also called: Hybrid RT, Ray Tracing and Hybrid Rendering, Real-time Path Tracing / Hybrid RT, リアルタイムパストレーシング / ハイブリッドRT
## Overview
Hybrid Ray Tracing and Rasterization is a rendering technique that combines the accuracy of ray tracing with the performance of rasterization-based techniques to achieve real-time interaction [S1, unofficial]. It addresses the trade-off between rasterization speed and ray tracing accuracy by using rasterization for the primary image pass and ray tracing to augment specific effects such as reflections, shadows, and global illumination [S2, unofficial].
## How it works
**Inputs and Outputs:**
*   **Inputs:** Scene geometry, materials, lighting, rasterization pipeline configuration, ray tracing acceleration structure, and an AI denoising algorithm [S2, unofficial].
*   **Outputs:** A final composite image with physically plausible lighting effects [S1, unofficial].

**Data Structures:**
*   **Rasterization Buffers:** Standard framebuffers for color, depth, and auxiliary data [G].
*   **Acceleration Structure:** A Bounding Volume Hierarchy (BVH) or equivalent structure for efficient ray-scene intersection tests [G].

**Steps:**
1.  **Rasterization Pass:** Render the scene using standard rasterization techniques to generate the base color and auxiliary buffers [G].
2.  **Ray Tracing Pass:** For specific effects (reflections, shadows, global illumination), cast rays from pixel coordinates into the scene using the acceleration structure [S2, unofficial].
3.  **Compositing:** Combine the results from the rasterization pass and the ray tracing pass [G].
4.  **Denoising:** Apply an AI-based denoising algorithm to the ray-traced components to reduce noise inherent in real-time path tracing due to limited sample counts [S2, unofficial].

**Formulas:** Not given in the sources.

**Parameters:**
*   **Ray Depth and Sample Count:** Not given in the sources. Typical real-time implementations use low sample counts per pixel and rely on denoising [S2, unofficial].

**Edge Cases and Pitfalls:**
*   **Hardware Dependency:** The technique is highly dependent on hardware support for ray tracing (e.g., RT cores) [S2, unofficial].
*   **Power and Thermal Constraints:** High computational load leads to significant power consumption and thermal issues, limiting use in thermally constrained devices [S2, unofficial].
*   **Optical Inconsistency:** Hybrid methods may exhibit optical inconsistencies compared to full path tracing in complex lighting scenarios [S2, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode not provided in the sources.
```
## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources.
*   **Performance:** Offers a balance between quality and speed, making it a practical solution for real-time applications like games [S2, unofficial].
*   **Strengths:** High visual fidelity for specific effects; real-time performance achievable on modern hardware [S2, unofficial].
*   **Limitations:** Hardware dependency; potential for optical inconsistencies; high power consumption [S2, unofficial].
*   **When to Use:** Real-time applications requiring high-quality lighting effects, such as modern video games [S2, unofficial].
*   **When Not to Use:** Applications requiring full physical accuracy (use full path tracing) or those running on hardware without ray tracing support [S2, unofficial].
## Background
The hybrid approach emerged as a practical compromise between high-quality offline rendering and real-time speed requirements [S2, unofficial]. With the introduction of NVIDIA RTX and DirectX Raytracing (DXR) in 2018, hybrid rendering became the mainstay in the gaming industry [S2, unofficial]. Since 2023, efforts have shifted towards "Real-time Path Tracing," which attempts to run full Monte Carlo path tracing in real-time, supported by AI denoising, with examples like NVIDIA Portal RTX [S2, unofficial].
## Sources
[S1] Llama version of Ct Volume Rendering, https://www.flyriver.com/l/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S2] 3Dレンダリング方式についてchatGPTに聞いてみた｜ほねぷー, https://note.com/honepoo/n/nc610518091f7, fetched 2026-10-30 (unofficial)
