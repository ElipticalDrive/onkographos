# sRGB to Linear Composite

Also called: FGaussianSplatCompositePS, FGaussianSplatCompositeVS

## Overview
This method converts an intermediate sRGB-blended splat accumulation texture to linear color space for premultiplied alpha compositing onto the scene background [S1, unofficial]. It follows [Gamma-Space Alpha Blending](7704-gamma-space-alpha-blending.md) to ensure correct lighting integration before final output [G].

## How it works
**Inputs and Outputs:**
*   **Input:** An intermediate sRGB-blended splat accumulation texture [S1, unofficial].
*   **Output:** A linear color buffer with original alpha, ready for premultiplied alpha blending onto `SceneColor` [S1, unofficial].

**Data Structures:**
*   The input is sampled per fragment as a 4-component vector $C_{srgb} = [R, G, B, A]$ [G].

**Steps:**
1.  A full-screen triangle is rendered to cover the viewport [S1, unofficial].
2.  The pixel shader samples the sRGB accumulation texture at the current fragment coordinate [S1, unofficial].
3.  The RGB components are converted to linear light using the inverse sRGB transfer function [G].
4.  The resulting linear color $C_{linear} = [R_{lin}, G_{lin}, B_{lin}, A]$ is output for compositing [S1, unofficial].

**Formula:**
For each channel $c \in \{R, G, B\}$:
$$
c_{linear} = \begin{cases} 
\frac{c_{srgb}}{12.92} & \text{if } c_{srgb} \le 0.04045 \\
\left( \frac{c_{srgb} + 0.055}{1.055} \right)^{2.4} & \text{if } c_{srgb} > 0.04045 
\end{cases}
$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def srgb_to_linear(c_srgb):
    # c_srgb is a list or tuple of 4 floats [R, G, B, A]
    linear_rgb = []
    for c in c_srgb[:3]:
        if c <= 0.04045:
            linear_rgb.append(c / 12.92)
        else:
            linear_rgb.append(((c + 0.055) / 1.055) ** 2.4)
    return linear_rgb + [c_srgb[3]]
```

**Parameters:**
*   Threshold: 0.04045 for the linear segment boundary [G].

**Edge Cases:**
*   Alpha is preserved as a linear opacity weight and is not gamma-corrected [G].
*   If the input texture is already linear, this pass is redundant [G].

## Subtopics

### [Gaussian Splatting Camera Overlay Shader](25435-gaussian-splatting-camera-overlay-shader.md)
A full-screen compositing pass that blends pre-rendered Gaussian splatting color and depth buffers onto the main camera's background, supporting stereo VR rendering. It differs from standard alpha blending by using a depth comparison against the main camera's depth buffer to determine occlusion, ensuring splats are correctly hidden behind scene geometry.

## Operating characteristics
*   **Time Complexity:** O(1) per pixel [G].
*   **Memory Complexity:** O(1) auxiliary memory [G].
*   **Strengths:** Correctly prepares gamma-blended colors for linear compositing [G].
*   **Limitations:** Adds one render pass to the pipeline [G].
*   **When to use:** Required after [Gamma-Space Alpha Blending](7704-gamma-space-alpha-blending.md) before final scene compositing [S1, unofficial].

## Background
This method is implemented as a vertex and pixel shader pair (`FGaussianSplatCompositeVS`, `FGaussianSplatCompositePS`) within the `Shaders/Private/` directory of the OpenSplat4D project [S1, unofficial]. It is integrated into the `NanoGS` rendering module to handle the final color space conversion before compositing [S1, unofficial].

## Sources
[S1] YuanBaoSMadLab/OpenSplat4D, https://github.com/YuanBaoSMadLab/OpenSplat4D, fetched 2026-10-27 (unofficial)
