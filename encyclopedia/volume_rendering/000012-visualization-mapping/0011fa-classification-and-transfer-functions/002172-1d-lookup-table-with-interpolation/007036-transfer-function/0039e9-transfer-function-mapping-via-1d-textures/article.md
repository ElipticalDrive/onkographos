# Transfer Function Mapping via 1D Textures

Also called: Transfer Function (1D), One-dimensional transfer function

## Overview
This method maps voxel scalar density values to RGBA color and opacity attributes using pre-sampled 1D textures, enabling visual property definition based on density thresholds [S3, unofficial]. It relies solely on density, distinguishing it from multi-dimensional approaches that incorporate additional dimensions like gradient magnitude [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar density value $d$ for a voxel or ray sample.
*   **Output:** A 4-component RGBA vector $(r, g, b, a)$ representing the color and opacity at that density.

**Data Structures:**
Standard implementations store the transfer function as two parallel 1D textures: a positions texture (thresholds) in `gl.RED` format, and a samples texture (mapped values) in `gl.RED` for opacity or `gl.RGB` for color [S1, unofficial]. Unity does not support 1D textures, requiring a 2D texture with height 1 as a workaround where the x-axis represents density and the y-axis represents opacity or color [S3, unofficial].

**Parameters:**
*   Texture size: 256 texels with 4 float32 components per texel [S2, unofficial].
*   Filtering: `MIN_FILTER` and `MAG_FILTER` set to `NEAREST` [S1, unofficial] or `GL_LINEAR` [S2, unofficial].
*   Wrapping: `S`, `T`, `R` wrap modes set to `CLAMP_TO_EDGE` [S1, unofficial]; `S` explicitly set to `GL_CLAMP_TO_EDGE` [S2, unofficial].
*   Unpack alignment: Set to 1 [S1, unofficial].
*   Shader uniforms: Indices for texture units (e.g., `opacityMapSamples`, `opacityMapPositions`, `colorMapSamples`, `colorMapPositions`) [S1, unofficial].

**Steps:**
1.  **User Definition:** The user adds color knots and alpha knots to a UI box where the x-axis represents density and the y-axis defines opacity [S3, unofficial].
2.  **Texture Generation:** Generate a 1D texture (or 2D height 1) where the x-axis is density and the texel's RGBA defines the color and opacity [S3, unofficial]. Upload using `glTexImage1D` with internal format `GL_RGBA32F`, width 256, format `GL_RGBA`, type `GL_FLOAT` [S2, unofficial].
3.  **Binding & Configuration:** Bind the positions texture to one texture unit and the samples texture to another [S1, unofficial]. Set texture parameters according to the chosen filtering mode [S1, unofficial][S2, unofficial].
4.  **Shader Lookup:** In the volume rendering shader, after computing the density $d$ of a voxel or sample, use the density to look up the RGBA value in the transfer function texture [S3, unofficial].

**Formulas:**
The density $d$ is normalized to the texture coordinate range $[0, 1]$ using known density bounds $d_{\min}$ and $d_{\max}$ [G]:
$$c = \max(0.0, \min(1.0, \frac{d - d_{\min}}{d_{\max} - d_{\min}}))$$
For a 2D height 1 texture, the lookup coordinate is $(c, 0.5)$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def lookup_transfer_function(density, min_density, max_density, samples_tex):
    """
    density: float, the scalar value of the voxel
    min_density: float, minimum density in the volume
    max_density: float, maximum density in the volume
    samples_tex: list of vec4, RGBA values at each knot (size 256)
    """
    # Normalize density to [0, 1] and clamp to texture bounds
    coord = (density - min_density) / (max_density - min_density)
    coord = max(0.0, min(1.0, coord))
    
    tex_width = len(samples_tex)
    # Map to continuous range [0, tex_width-1] for linear interpolation
    pos = coord * (tex_width - 1)
    idx = int(pos)
    idx = max(0, min(tex_width - 2, idx))
    weight = pos - idx
    
    # Linear interpolation between adjacent samples (matches GL_LINEAR filtering)
    c0 = samples_tex[idx]
    c1 = samples_tex[idx + 1]
    return [
        c0[0] + weight * (c1[0] - c0[0]),
        c0[1] + weight * (c1[1] - c0[1]),
        c0[2] + weight * (c1[2] - c0[2]),
        c0[3] + weight * (c1[3] - c0[3])
    ]
```

**Edge Cases and Pitfalls:**
*   Density values outside the $[d_{\min}, d_{\max}]$ range must be clamped to $[0, 1]$ to prevent out-of-bounds texture sampling [G].
*   Platform limitations may require the 2D height 1 workaround instead of native 1D textures [S3, unofficial].
*   Sources specify different filtering modes (`NEAREST` [S1, unofficial] vs `GL_LINEAR` [S2, unofficial]); the pseudocode implements linear interpolation to match `GL_LINEAR` and avoid systematic underestimation in accumulation.

## Operating characteristics
*   **Time Complexity:** $O(1)$ per voxel or ray sample for the texture lookup [G].
*   **Memory Complexity:** $O(N)$ where $N$ is the number of transfer function knots [G].
*   **Measured performance, scaling, limitations, and usage conditions:** Not given in the sources.

## Background
Implementation details regarding parallel 1D textures and platform-specific workarounds are documented in technical repositories and presentation decks [S1, unofficial][S3, unofficial].

## Sources
[S1] termijn/webgl-volumerendering, https://github.com/termijn/webgl-volumerendering, fetched 2026-10-27 (unofficial)
[S2] GitHub - priscilla100/medical_volume_renderer, https://github.com/priscilla100/medical_volume_renderer/, fetched 2026-10-29 (unofficial)
[S3] Volume Rendering in Unity3D - Speaker Deck, https://speakerdeck.com/mlavik1/volume-rendering-in-unity3d, fetched 2026-10-30 (unofficial)
