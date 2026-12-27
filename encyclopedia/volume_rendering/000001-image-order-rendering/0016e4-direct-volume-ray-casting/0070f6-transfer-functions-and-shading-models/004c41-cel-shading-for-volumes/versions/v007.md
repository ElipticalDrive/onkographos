# Cel Shading for Volumes

Also called: Toon Shading for Volume Rendering, Toon Shading for Volumes, XToon, XToon Volume Rendering

## Overview
Cel Shading for Volumes (XToon) is a direct volume ray casting technique that applies stylized "toon" shading effects—including discrete tone mapping, specular highlights, and backlighting—to volumetric data [S1, unofficial]. It distinguishes itself from standard Phong shading by replacing continuous lighting gradients with quantized or piecewise-defined transfer function lookups, creating an anime-like aesthetic while preserving the internal structure of the volume [S1, unofficial].

## How it works
The method operates on a scalar field $V(\mathbf{p})$ sampled along rays [S1, unofficial]. It extends the standard ray casting loop by computing gradient-based normals and applying specific XToon transfer functions to modulate color and opacity [S1, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   Volume data: 3D texture $V$ [S1, unofficial].
    *   Ray geometry: `RayStart` and `RayStop` 2D textures defining entry and exit points per pixel [S1, unofficial].
    *   Transfer functions: 2D textures `TransferFunc_01` through `TransferFunc_04` [S1, unofficial].
    *   Uniforms: `StepLength`, `Threshold`, `Jitter`, `NoiseDelta`, `GradientScale`, `GradientDelta`, `TransScale`, `Alpha`, `r`, `s`, `BacklightDetail`, `NSamples`, `xtoonFlag`, `LightPosition`, `eyePosition` [S1, unofficial].
*   **Outputs:**
    *   Final color buffer `dst` [S1, unofficial].

### Data Structures
*   **Accumulators:** `gradient_acc` (vec4), `trans_acc` (vec4), `dst` (vec4) [S1, unofficial].
*   **Constants:**
    *   `sizes = 256.0` [S1, unofficial].
    *   `mask = vec4(1.0, 0.0, 0.0, 0.0)` [S1, unofficial].
    *   `e = vec4(vec3(-1.0, 1.0, 0.0)/sizes, 0.0)` [S1, unofficial].

### Algorithm Steps

1.  **Initialization:** For each pixel, retrieve `rayStart` and `rayStop` from textures using screen coordinates `coord = (vPosition.xy / vPosition.w + 1.0) / 2.0` [S1, unofficial]. If `rayStart == rayStop`, discard the pixel [S1, unofficial]. Compute `ray = rayStop - rayStart`, `rayLength = length(ray)`, and `stepVector = StepLength * ray / rayLength` [S1, unofficial]. Initialize `pos = rayStart`, `dst = vec4(0)`, `gradient_acc = vec4(0)`, `trans_acc = vec4(0)` [S1, unofficial].
2.  **Jittering:** If `Jitter == 1`, offset `pos` by `stepVector * rand(vPosition.xy / NoiseDelta)` [S1, unofficial].
3.  **Ray Loop:** While `dst.a < 1.0` and `rayLength > 0.0`:
    a.  **Sample:** Compute scalar value $V = \text{dot}(\mathbf{V}_{tex}, \mathbf{V}_{tex})$ where $\mathbf{V}_{tex} = \text{texture3D}(Volume, pos).xyz$ [S1, unofficial].
    b.  **Threshold Check:** If $V \le Threshold$, reset accumulators if they exceed `Threshold` (see Step 3f), advance `pos += stepVector`, `rayLength -= StepLength`, and continue to the next iteration [S1, unofficial].
    c.  **Gradient Computation:** If $V > Threshold$, compute Sobel-like gradient components $g_x, g_y, g_z$ using texture lookups at offsets defined by `e` [S1, unofficial].
        *   $g_x = 2.0 |V(pos+e.yww) - V(pos+e.xww)| + |V(pos+e.yxw) - V(pos+e.xxw)| + |V(pos+e.ywx) - V(pos+e.xwx)| + |V(pos+e.ywy) - V(pos+e.xwy)|$ [S1, unofficial].
        *   $g_y = 2.0 |V(pos+e.wyw) - V(pos+e.wxw)| + |V(pos+e.xyw) - V(pos+e.xxw)| + |V(pos+e.yyw) - V(pos+e.yxw)| + |V(pos+e.wyx) - V(pos+e.wxx)| + |V(pos+e.wyy) - V(pos+e.wxy)|$ [S1, unofficial].
        *   $g_z = 2.0 |V(pos+e.wwy) - V(pos+e.wwx)| + |V(pos+e.xwy) - V(pos+e.xwx)| + |V(pos+e.ywy) - V(pos+e.ywx)| + |V(pos+e.wxy) - V(pos+e.wxx)| + |V(pos+e.wyy) - V(pos+e.wyx)|$ [S1, unofficial].
        *   Compute `sobelResult = mask.xwww * g_x + mask.wxww * g_y + mask.wwxw * g_z + mask.wwwx` [S1, unofficial].
        *   Accumulate: `gradient_acc += abs(sobelResult)` [S1, unofficial].
    d.  **Hitpoint Refinement:** To reduce slicing artifacts, perform binary search refinement [S1, unofficial]. Initialize `s = -stepVector * 0.5` [S1, unofficial]. Update `pos += s` and re-sample $V$ [S1, unofficial]. Loop `NSamples` times: if $V > Threshold$, `s *= 0.5`; else `s *= -0.5` [S1, unofficial]. Update `pos += s` and re-sample $V$ [S1, unofficial].
    e.  **Shading and Compositing:** If refined $V > Threshold$:
        *   Compute gradient vector $\mathbf{v}_{grad} = \text{gradient\_acc}.rgb \times \text{GradientDelta}$ and normal $\mathbf{n} = \text{normalize}(\mathbf{v}_{grad})$ [S1, unofficial]. Magnitude $G = \|\mathbf{v}_{grad}\|$ [S1, unofficial].
        *   Compute lighting vectors: view direction $\mathbf{v}_{dir} = -\text{normalize}(\text{eyePosition} - \text{pos})$, normal $\mathbf{n}_{final} = \text{normalize}(\text{gl\_NormalMatrix} \times \mathbf{n})$, $N \cdot L = \text{dot}(\mathbf{n}_{final}, \text{LightPosition})$, reflection $\mathbf{r} = \text{normalize}(2(\mathbf{n}_{final} \cdot L)\mathbf{n}_{final} - L)$, $V \cdot R = \max(0.0, \text{dot}(\mathbf{v}_{dir}, \mathbf{r}))$, $N \cdot V = \text{dot}(\mathbf{n}_{final}, \mathbf{v}_{dir})$ [S1, unofficial].
        *   **XToon Mode (`xtoonFlag == 1`):**
            *   **Tone Detail:** $D_{tone} = \text{xtoonToneDetail}(V \times \text{TransScale}, \text{texture3D}(Volume, pos).z)$ [S1, unofficial]. Lookup `trans_val = lookupTransferTex(GradientMag * GradientScale, D_{tone})` [S1, unofficial]. Accumulate `trans_acc += trans_val` [S1, unofficial].
            *   **Specular:** $D_{spec} = (V \cdot R)^s$ [S1, unofficial]. Lookup `spec_val = lookupTransferTex(N \cdot L, D_{spec})` [S1, unofficial].
            *   **Backlight:** $D_{back} = (N \cdot V)^{\text{BacklightDetail}}$ [S1, unofficial]. Lookup `backlight_val = lookupTransferTex(N \cdot L, D_{back})` [S1, unofficial].
            *   **Mixing:** `color_sample.rgb = mix(mix(mix(backlight_val.rgb, trans_val.rgb, 0.5), spec_val.rgb, 0.5), trans_acc.rgb, 0.5)` [S1, unofficial]. Alpha: `color_sample.a = mix(trans_acc.a, gradient_acc.a, Alpha)` [S1, unofficial].
        *   **Standard Mode (`xtoonFlag != 1`):** `trans_val = lookupTransferTex(N \cdot L, V \times \text{TransScale})` [S1, unofficial]. `color_sample = trans_val` [S1, unofficial].
        *   **Composite:** `color_sample.rgb *= color_sample.a` [S1, unofficial]. `dst = (1.0 - dst.a) * color_sample + dst` [S1, unofficial]. Break loop [S1, unofficial].
    f.  **Reset Accumulators:** If `length(gradient_acc) > Threshold`, set `gradient_acc = vec4(0)` [S1, unofficial]. If `length(trans_acc) > Threshold`, set `trans_acc = vec4(0)` [S1, unofficial].
    g.  **Advance:** `pos += stepVector`, `rayLength -= StepLength` [S1, unofficial].
4.  **Output:** Write `dst` to `gl_FragColor` [S1, unofficial].

### Formulas

**XToon Tone Detail ($D_{tone}$):**
Let $density = V \times \text{TransScale}$ [S1, unofficial]. Let $densityMin = 0.01$, $densityMax = densityMin \times r$ [S1, unofficial]. Let $densityC$ be the current density context (often approximated by $density$ or passed as parameter) [S1, unofficial].
$$
D_{tone} = 
\begin{cases} 
1.0 - \frac{\log(density / (densityC - densityMin))}{\log((densityC - densityMax) / (densityC - densityMin))} & \text{if } density < densityC - densityMin \\
1.0 - \frac{\log(density / densityMin)}{\log(densityMax - densityMin)} & \text{if } densityC - densityMin \le density \le densityC + densityMin \\
\frac{\log(density / (densityC + densityMax))}{\log((densityC + densityMin) / (densityC + densityMax))} & \text{if } density > densityC + densityMin
\end{cases}
$$
*Note: The source code implements a specific piecewise log-ratio adjustment based on `densityC` [S1, unofficial].*

**XToon Specular ($D_{spec}$):**
$$ D_{spec} = (V \cdot R)^s $$
where $s$ is the shininess exponent [S1, unofficial].

**XToon Backlight ($D_{back}$):**
$$ D_{back} = (N \cdot V)^{\text{BacklightDetail}} $$
where $\text{BacklightDetail}$ is the exponent [S1, unofficial].

### Parameters
*   `StepLength`: Step size. Typical: 0.01 [S1, unofficial].
*   `Threshold`: Minimum $V$ to trigger shading.
*   `NSamples`: Number of refinement iterations.
*   `GradientScale`: Scales gradient magnitude for transfer function lookup.
*   `GradientDelta`: Scales gradient vector for lighting calculation.
*   `TransScale`: Scales volume value for transfer function lookup.
*   `Alpha`: Mixing factor for alpha between `trans_acc` and `gradient_acc`.
*   `r`: Tone detail range scaling factor.
*   `s`: Specular shininess exponent.
*   `BacklightDetail`: Backlight exponent.
*   `Jitter`: Enable stochastic jittering (0 or 1).
*   `NoiseDelta`: Jitter scale divisor.
*   `xtoonFlag`: Enable XToon (1) or Standard (0).

### Edge Cases and Pitfalls
*   **Precision:** The gradient computation uses absolute differences of texture samples, which can be noisy in low-resolution volumes. The refinement loop helps mitigate slicing artifacts but depends on `NSamples` [S1, unofficial].
*   **Boundary Conditions:** Texture wrapping is set to `GL_CLAMP`. Off-boundary lookups in the Sobel operator may return 0 or clamped values, affecting gradient accuracy at edges [S1, unofficial].
*   **Accumulator Reset:** Accumulators are reset if their length exceeds `Threshold` [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The XToon volume rendering technique was introduced by Andre Rogers in the "XToonVolume" project, an unofficial implementation demonstrating cel-shading effects for volumetric data using OpenGL and fragment shaders [S1, unofficial]. It adapts 2D toon shading principles (tone mapping, specular highlights, backlighting) to the volume rendering domain by leveraging gradient-based normal estimation and transfer function lookups.

## Sources
[S1] XToonVolume, https://github.com/andrerogers/XToonVolume, fetched 2026-10-26 (unofficial)
