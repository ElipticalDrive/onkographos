# Insane HQ Bokeh Blur

Also called: Iris/Field Blur, Screen-Space Depth of Field / Tilt-Shift Blur, TiltShiftHdrLensBlur, fragBlurInsaneHQ

## Overview
Insane HQ Bokeh Blur is a screen-space post-processing technique that simulates depth-of-field or tilt-shift effects using Poisson-disk sampling with a disc kernel [S1, unofficial]. It differs from its parent, [Separable Weighted Blur (DoF)](21017-separable-weighted-blur-dof.md), by employing a spatially varying kernel weight to control blur radius based on screen position and using a fixed set of Poisson-disk samples for uniform coverage [S1, unofficial]. It handles stereo rendering and alpha-weighted accumulation to preserve sharp edges [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A source texture `_MainTex` containing scene color and alpha, along with normalized UV coordinates `uv` [S1, unofficial].
*   **Parameters:** `_BlurSize` (maximum blur radius multiplier), `_BlurArea` (falloff gradient strength), `_Offsets` (`.w` is the Poisson scale factor, `.z` is the minimum sample count floor), and `DiscKernel` (an array of 28 `float3` vectors with layout `[x, y, weight]`) [S1, unofficial]. Only the `x` and `y` components of `DiscKernel` are used for offset calculation, while the `z` component is ignored [S1, unofficial].
*   **Output:** A blurred color texture with the computed blur weight `w` stored in the alpha channel [S1, unofficial].

**Data Structures:**
*   `DiscKernel`: Array of size 28. Each element is a `float3`. `DiscKernel[l].xy` stores normalized offset coordinates; `DiscKernel[l].z` stores a precomputed weight that is unused in the core sampling loop [S1, unofficial].

**Algorithm Steps:**
1.  **Compute Spatial Weight ($w$):** Calculate $w = \text{clamp}(\text{WeightMode}(uv), 0, \_BlurSize)$ [S1, unofficial]. Field mode uses $\text{WeightFieldMode}(uv) = |uv_y \cdot 2 - 1| \cdot \_BlurArea$ [S1, unofficial]. Iris mode uses $\text{WeightIrisMode}(uv) = \text{dot}(uv \cdot 2 - 1, uv \cdot 2 - 1) \cdot \_BlurArea$ [S1, unofficial].
2.  **Early Exit Optimization:** If $w < 10^{-2}$ and the shader API is not DirectX 9, skip sampling and return the center tap immediately to save performance and avoid D3D9 compiler crashes [S1, unofficial].
3.  **Initialize Accumulators:** Sample the center pixel: $\text{centerTap} = \text{tex2D}(\_MainTex, uv)$ [S1, unofficial]. Initialize the sum: $\text{sum} = \text{centerTap}$ [S1, unofficial]. Calculate the Poisson scale factor: $\text{poissonScale} = \_MainTex\_TexelSize.xy \cdot w$ [S1, unofficial].
4.  **Calculate Sample Count:** Determine $\text{sampleCount} = \max(\text{centerTap}.a \cdot 0.25, \_Offsets.z)$ [S1, unofficial]. The $0.25$ factor handles high-frequency specular highlights [S1, unofficial].
5.  **Poisson-Disk Sampling Loop:** Loop $l$ from $0$ to $27$ (28 iterations): Compute sample UV: $\text{sampleUV} = uv + \text{DiscKernel}[l].xy \cdot \text{poissonScale}$ [S1, unofficial]. For stereo rendering, adjust UVs for left and right eyes using `UnityStereoScreenSpaceUVAdjust` [S1, unofficial]. Sample textures: $\text{sample0} = \text{tex2D}(\_MainTex, \text{sampleUV}_{\text{left}})$ and $\text{sample1} = \text{tex2D}(\_MainTex, \text{sampleUV}_{\text{right}})$ [S1, unofficial]. If either sample has alpha, compute Bokeh weights and accumulate: $\text{weights} = \text{BokehWeightDisc2}(\text{sample0}, \text{sample1}, \text{float2}(\text{DiscKernel}[l].z/1.2, 1.0), \text{centerTap})$ [S1, unofficial]. $\text{sum} += \text{sample0} \cdot \text{weights}.x + \text{sample1} \cdot \text{weights}.y$ [S1, unofficial]. $\text{sampleCount} += \text{dot}(\text{weights}, 1)$ [S1, unofficial].
6.  **Normalize and Output:** Compute $\text{returnValue} = \text{sum} / \text{sampleCount}$ [S1, unofficial]. Preserve center alpha: $\text{returnValue}.a = \text{centerTap}.a$ [S1, unofficial]. Store $w$ in the output alpha channel [S1, unofficial]. For HQ passes, divide by $1.0 + 2.0 \cdot N$ (where $N=28$); for standard passes, divide by $1.0 + N$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_bokeh_weights(sample0, sample1, kernel_z, center_tap):
    # Alpha-based weighting to simulate bokeh shape [G]
    w0 = sample0.a if sample0.a > 0.0 else 0.0
    w1 = sample1.a if sample1.a > 0.0 else 0.0
    return (w0, w1)

def dot(v1, v2):
    return v1[0] * v2[0] + v1[1] * v2[1]

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def insane_hq_bokeh_blur(uv, main_tex, texel_size, blur_size, blur_area, offsets, disc_kernel):
    # 1. Compute spatial weight
    uv_adj = (uv[0] * 2.0 - 1.0, uv[1] * 2.0 - 1.0)
    w_field = abs(uv[1] * 2.0 - 1.0) * blur_area
    w_iris = dot(uv_adj, uv_adj) * blur_area
    w_raw = w_iris
    w = clamp(w_raw, 0.0, blur_size)

    # 2. Early exit optimization
    if w < 0.01:
        return main_tex.sample(uv)

    # 3. Initialize accumulators
    center_tap = main_tex.sample(uv)
    sum_rgb = list(center_tap[:3])
    poisson_scale = (texel_size[0] * w, texel_size[1] * w)
    sample_count = max(center_tap[3] * 0.25, offsets[2])

    # 4. Poisson-disk sampling loop
    for l in range(28):
        offset = (disc_kernel[l][0] * poisson_scale[0], disc_kernel[l][1] * poisson_scale[1])
        sample_uv = (uv[0] + offset[0], uv[1] + offset[1])
        # Stereo adjustment handled by UV mapping in actual shader [G]
        sample0 = main_tex.sample(sample_uv)
        sample1 = main_tex.sample(sample_uv)

        weights = compute_bokeh_weights(sample0, sample1, disc_kernel[l][2], center_tap)
        sum_rgb[0] += sample0[0] * weights[0] + sample1[0] * weights[1]
        sum_rgb[1] += sample0[1] * weights[0] + sample1[1] * weights[1]
        sum_rgb[2] += sample0[2] * weights[0] + sample1[2] * weights[1]
        sample_count += dot(weights, (1.0, 1.0))

    # 5. Normalize and output
    divisor = 1.0 + 2.0 * 28.0
    blurred_rgb = (sum_rgb[0] / sample_count, sum_rgb[1] / sample_count, sum_rgb[2] / sample_count)
    return (blurred_rgb[0], blurred_rgb[1], blurred_rgb[2], w)
```

**Edge Cases and Pitfalls:**
*   **D3D9 Compatibility:** The early exit optimization (`if w < 1e-2f`) must be guarded with `#ifndef SHADER_API_D3D9` to prevent compilation or runtime crashes on older DirectX 9 hardware [S1, unofficial].
*   **Disc Kernel Weights:** The `DiscKernel` array contains a `z` component representing a precomputed weight, but the implementation ignores it, using only `x` and `y` for offset calculation [S1, unofficial].
*   **Stereo Rendering:** The method supports stereo rendering by sampling both left and right eye textures, requiring UV adjustment via `UnityStereoScreenSpaceUVAdjust` [S1, unofficial].
*   **Specular Highlights:** The use of `0.25` factor in `sampleCount` calculation helps mitigate artifacts from high-frequency specular highlights [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per pixel, where $N$ is the number of disc samples (28) [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary memory per pixel [S1, unofficial].
*   **Performance:** The early exit optimization significantly improves performance in regions with low blur weight (sharp focus areas) [S1, unofficial]. Stereo rendering doubles the texture fetches [S1, unofficial].
*   **Strengths:** Simulates realistic bokeh effects using Poisson-disk sampling for uniform coverage [S1, unofficial]. Handles stereo rendering [S1, unofficial]. Preserves sharp edges via alpha weighting [S1, unofficial].
*   **Limitations:** Screen-space only, so depth-of-field effects are not visible outside the camera's view [S1, unofficial]. Performance is lower than separable blurs due to non-separable kernel sampling [S1, unofficial].
*   **When to Use:** When realistic depth-of-field or tilt-shift effects are required in post-processing, especially for stereo VR/3D content [S1, unofficial].
*   **When Not to Use:** When performance is critical and the blur radius is small (separable blurs are faster) [S1, unofficial]. When depth information is unavailable or unreliable [S1, unofficial].

## Background
Insane HQ Bokeh Blur is a screen-space post-processing technique developed for Unity's Image Effects package [S1, unofficial]. It is part of the "Insane" series of blur shaders, which include various optimizations and features for high-quality image processing [S1, unofficial]. The method is designed to simulate depth-of-field effects using Poisson-disk sampling, providing a balance between quality and performance [S1, unofficial]. It is commonly used in Unity projects requiring realistic camera effects [S1, unofficial].

## Sources
[S1] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
