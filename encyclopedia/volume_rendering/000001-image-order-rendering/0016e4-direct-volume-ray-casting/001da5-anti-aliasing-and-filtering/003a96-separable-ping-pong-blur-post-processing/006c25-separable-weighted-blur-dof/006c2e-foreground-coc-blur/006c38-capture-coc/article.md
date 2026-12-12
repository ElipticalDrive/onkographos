# Capture CoC

Also called: fragCaptureCoc

## Overview
Capture CoC calculates the unsigned magnitude of the Circle of Confusion (CoC) for a given pixel depth [S1, unofficial]. It differs from [Foreground CoC Blur](21024-foreground-coc-blur.md) by providing the raw magnitude value (stored in alpha) rather than performing the weighted blur specific to foreground elements [G].

## How it works
**Inputs:**
- `color`: Input color buffer where the alpha channel holds the raw CoC magnitude.
- `curve_params`: Shader parameters packed in `_CurveParams`:
  - `_CurveParams.x`: Maximum CoC value.
  - `_CurveParams.y`: Minimum CoC threshold (values below this become 0).
  - `_CurveParams.z`: Scale factor.
  - `_CurveParams.w`: Focal depth plane (linear depth).
- `depth_texture`: Camera depth texture.
- `uv`: Current UV coordinates.

**Outputs:**
- A color value where the alpha channel contains the clamped, unsigned CoC magnitude [S1, unofficial].

**Data Structures:**
- The CoC is stored as a single floating-point value in the alpha channel of the output color [S1, unofficial].

**Steps:**
1. Sample the camera depth texture at the current UV coordinates to obtain the raw depth value [S1, unofficial].
2. Convert the raw depth to linear 0-1 depth space [G].
3. Calculate the raw CoC magnitude using the scale factor, focal depth, and linear depth [S1, unofficial].
4. Subtract the minimum threshold. If the result is negative, clamp to 0 [S1, unofficial].
5. Clamp the final result to the maximum CoC value [S1, unofficial].

**Formula:**
The raw CoC magnitude $C_{raw}$ is calculated as:

$$ C_{raw} = \frac{\text{_CurveParams.z} \times |d - \text{_CurveParams.w}|}{d + 10^{-5}} $$

Where:
- $d$ is the linear depth in 0-1 range [S1, unofficial].
- `_CurveParams.z` is the scale factor [S1, unofficial].
- `_CurveParams.w` is the focal depth [S1, unofficial].

The final alpha value $\alpha$ is:

$$ \alpha = \text{clamp}(\max(0.0, C_{raw} - \text{_CurveParams.y}), 0.0, \text{_CurveParams.x}) $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_capture_coc(color, curve_params, depth_texture, uv):
    # 1. Sample depth
    raw_depth = depth_texture[uv]
    
    # 2. Convert to linear 0-1 depth
    # Standard graphics API depth-to-linear conversion depends on camera near/far planes [G]
    d = raw_depth
    
    # 3. Calculate raw CoC magnitude
    scale_factor = curve_params.z
    focal_depth = curve_params.w
    min_threshold = curve_params.y
    max_coc = curve_params.x
    
    epsilon = 1e-5
    numerator = scale_factor * abs(d - focal_depth)
    denominator = d + epsilon
    raw_coc = numerator / denominator
    
    # 4. Clamp to unsigned magnitude
    adjusted_coc = raw_coc - min_threshold
    clamped_coc = max(0.0, adjusted_coc)
    final_coc = min(clamped_coc, max_coc)
    
    return final_coc
```

**Edge Cases and Pitfalls:**
- **Division by Zero:** An epsilon ($10^{-5}$) is added to the denominator to prevent division by zero when depth $d$ is 0 [S1, unofficial].
- **Negative Depth Differences:** The formula uses `abs()` for the unsigned variant, ensuring the output is unsigned and discards sign information [S1, unofficial].
- **Precision:** Linear depth conversion precision varies by platform and depth buffer format (e.g., 16-bit vs 24-bit/32-bit) [G]. Low precision can cause banding in the CoC gradient [G].

## Subtopics

### [Depth-based Circle of Confusion (CoC) Calculation](23320-depth-based-circle-of-confusion-coc-calculation.md)
This method calculates the magnitude of the Circle of Confusion (CoC) for a given pixel based on its linear depth relative to a focal plane, producing an unsigned blur radius used in depth-of-field post-processing. It differs from parent methods by converting scene depth into a specific blur metric using a parametric formula, rather than storing raw depth or performing the blur itself. It serves as the input generator for [Foreground CoC Blur](21024-foreground-coc-blur.md).

### Capture Color and Signed CoC
This variant calculates a signed CoC based on depth distance from a target plane, stored in alpha [S1, unofficial]. It samples the camera depth texture and converts it to linear 0-1 depth space [S1, unofficial]. The raw CoC magnitude is calculated as `_CurveParams.z * abs(d - _CurveParams.w) / (d + 1e-5f)` [S1, unofficial]. The final value is clamped to the maximum CoC value and multiplied by `sign(d - _CurveParams.w)` to preserve depth-relative directionality [S1, unofficial]. It is chosen when the downstream blur pass needs to distinguish between foreground and background blur directionality or intensity [G].

## Operating characteristics
- **Time Complexity:** $O(1)$ per pixel [G].
- **Memory Complexity:** $O(1)$ auxiliary memory [G].
- **Performance:** Extremely fast, suitable for real-time post-processing [G].
- **Strengths:** Simple to implement, computationally inexpensive [G].
- **Limitations:** Does not account for lens distortion or complex optical effects [G]. The unsigned nature discards depth-relative direction information [S1, unofficial].

## Background
Not given in the sources.

## Sources
[S1] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
