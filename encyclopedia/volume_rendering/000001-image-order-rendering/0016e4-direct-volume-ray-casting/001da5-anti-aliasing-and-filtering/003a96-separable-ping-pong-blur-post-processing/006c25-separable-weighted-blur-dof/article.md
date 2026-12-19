# Separable Weighted Blur (DoF)

Also called: Alpha-Weighted Gaussian Blur, fragBlurAlphaWeighted, fragBlurDark, fragBlurWeighted

## Overview
A 2D post-processing blur that weights neighboring samples by their alpha values to preserve sharp edges in depth-of-field rendering [S1, unofficial]. It differs from its parent, [Separable Ping-Pong Blur Post-Processing](8804-separable-ping-pong-blur-post-processing.md), by using a predefined non-separable kernel (typically 11-tap) where weights are dynamically modulated by pixel alpha, rather than applying independent 1D horizontal and vertical passes [S1, unofficial].

## How it works
**Inputs:** A source texture containing RGBA color data, UV offset coordinates precomputed for the kernel taps, and Gaussian weight constants [S1, unofficial].
**Outputs:** A blurred RGBA texture.

**Data Structures:**
The vertex shader populates a `v2f` struct with UV coordinates for the 5-tap kernel layout:
- `pos`: `SV_POSITION`
- `uv`: `TEXCOORD0` (center pixel)
- `uv01`: `TEXCOORD1`, `half4` (taps B and C)
- `uv23`: `TEXCOORD2`, `half4` (taps D and E)
- `uv45`: `TEXCOORD3`, `half4` (taps F and G) [S1, unofficial].

For the 11-tap variant, the layout extends to `v2fBlur` with additional fields:
- `uv67`: `TEXCOORD4`, `half4` (taps H and I)
- `uv89`: `TEXCOORD5`, `half4` (taps J and K) [S1, unofficial].

**Parameters:**
- `G_WEIGHTS`: Array of 6 floats defining spatial decay: `{1.0, 0.8, 0.675, 0.5, 0.2, 0.075}` [S1, unofficial].
- `ALPHA_WEIGHT`: Multiplier for alpha modulation, set to `2.0` [S1, unofficial].
- `EPSILON`: Numerical stability constant for normalization, set to `1e-4f` [S1, unofficial].

**Steps:**
1. Sample center pixel $A$ at `uv`.
2. Sample 10 neighbor pixels ($B$ through $K$) using the corresponding `uv` fields in `v2fBlur` [S1, unofficial].
3. Initialize `sumColor` (RGB) to zero and `sumWeight` to zero.
4. For each neighbor pixel $P \in \{B, \dots, K\}$ with index $i$ (1 to 10):
   a. Calculate alpha-modulated weight: $w_\alpha = \text{saturate}(ALPHA\_WEIGHT \cdot P.a)$ [S1, unofficial].
   b. Retrieve spatial weight $w_{spatial} = G\_WEIGHTS[\min(i, 5)]$ (mapping the 6 predefined weights to the 10 taps) [G].
   c. Calculate total weight: $w = w_\alpha \cdot w_{spatial}$ [S1, unofficial].
   d. Accumulate color and weight: `sumColor += P.rgb * w`, `sumWeight += w` [S1, unofficial].
5. Normalize accumulated color: `sumColor /= sumWeight + EPSILON` [S1, unofficial].
6. Set output alpha to center pixel alpha: `result.a = A.a` [S1, unofficial].
7. Edge case: If center alpha is negligible ($A.a < 1e-2f$), restore original RGB: `result.rgb = A.rgb` [S1, unofficial].

**Formulas:**
- Alpha sum for weighted variant: $sum = A.a + (1.25 \cdot B.a + 1.25 \cdot C.a + 1.5 \cdot D.a + 1.5 \cdot E.a)$ [S1, unofficial].
- Alpha sum for dark variant: $sum = A.a + (0.75 \cdot B.a + 0.75 \cdot C.a + 0.5 \cdot D.a + 0.5 \cdot E.a)$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sample_texture(texture, uv):
    """Standard 2D texture lookup returning RGBA."""
    return texture[uv]

def separable_weighted_blur_doF(center_uv, neighbor_uvs, g_weights, alpha_weight, epsilon):
    sample_a = sample_texture(texture, center_uv)
    sum_color = vec3(0.0)
    sum_weight = 0.0

    for i in range(10):
        sample_p = sample_texture(texture, neighbor_uvs[i])
        w_alpha = clamp(alpha_weight * sample_p.a, 0.0, 1.0)
        w_spatial = g_weights[min(i, 5)]
        w = w_alpha * w_spatial
        sum_color += sample_p.rgb * w
        sum_weight += w

    result_rgb = sum_color / (sum_weight + epsilon)
    result_a = sample_a.a

    if sample_a.a < 0.01:
        result_rgb = sample_a.rgb

    return vec4(result_rgb, result_a)
```

## Subtopics

### 4-Tap Alpha-Weighted Blur
A 4-tap blur used for spawning low-resolution effects, weighting neighbors by their alpha [S1, unofficial]. It samples the center and 4 diagonal neighbors at an offset of $0.75 \times \text{TexelSize}$ [S1, unofficial]. Weights are calculated as $\text{saturate}(10.0 \cdot \text{alpha})$ [S1, unofficial]. If the total weight is significant ($\text{center.a} \cdot \text{sumWeights} \cdot 8.0 > 1e-5f$), it returns the weighted average; otherwise, it returns the original color [S1, unofficial].

### [Insane HQ Bokeh Blur](21018-insane-hq-bokeh-blur.md)
Insane HQ Bokeh Blur is a screen-space post-processing technique that simulates depth-of-field (DoF) or tilt-shift effects using Poisson-disk sampling with a disc kernel. It differs from its parent, [Separable Weighted Blur (DoF)](21017-separable-weighted-blur-dof.md), by employing a spatially varying kernel weight to control blur radius based on screen position and using a fixed set of Poisson-disk samples for uniform coverage, rather than a separable 1D convolution. It handles stereo rendering and alpha-weighted accumulation to preserve sharp edges in the final image.

### [Foreground CoC Blur](21024-foreground-coc-blur.md)
Foreground CoC Blur is a post-processing blur that calculates the Circle of Confusion (CoC) for foreground elements in depth-of-field rendering. It distinguishes itself from standard alpha-weighted blurs by using the smoothstep difference between neighbor and center alpha values as weights. It builds on [Separable Weighted Blur (DoF)](21017-separable-weighted-blur-dof.md) to isolate foreground blur contributions.

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
