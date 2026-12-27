# Reinhard Tone Mapping

Also called: Reinhard HDR to sRGB conversion, Reinhard2 Tone Mapping

## Overview
Reinhard Tone Mapping compresses high dynamic range luminance or RGB values into a displayable range using a rational function parameterized by a white point, followed by gamma correction [S1, unofficial]. It operates as a direct per-channel operator or a luminance-preserving operator that separates chromaticity from luminance before compression [S1, S2, unofficial].

## How it works
### Inputs and Outputs
The method takes an HDR RGB color vector as input and produces a tone-mapped RGB vector with alpha 1.0 as output [S1, unofficial]. The operation is performed per-fragment or per-pixel [S1, unofficial].

### Data Structures
The implementation uses fragment shader uniforms: `uExposure` (float multiplier), `uGamma` (float exponent), and a white point constant (`L_white` or `Y_max`) [S1, S2, unofficial]. It operates on linear RGB or Yxy color spaces [S1, S2, unofficial]. The rendering pipeline uses a vertex shader that maps `gl_VertexID` to `vPosition` via `position * 0.5 + 0.5` and sets `gl_Position` to `vec4(position, 0, 1)` [S1, unofficial]. The fragment shader samples `uTexture`, applies the uniforms, and outputs `oColor` [S1, unofficial].

### Formulas
The core rational function is $y = \frac{x (1 + \frac{x}{L_{white}^2})}{1 + x}$, where $x$ is the input luminance or RGB component and $L_{white} = 4.0$ [S1, unofficial]. In the luminance-preserving variant, relative luminance is computed as $Y_{rel} = \frac{a \cdot Y}{Y_{log\_av}}$ with $a = 0.04$ [S2, unofficial]. The mapped luminance is $Y_{mapped} = Y_{rel} \cdot \frac{1.0 + \frac{Y_{rel}}{Y_{max}^2}}{1.0 + Y_{rel}}$ [S2, unofficial].

### Parameters
`uExposure` scales input brightness; typical value not specified [S1, unofficial]. `uGamma` controls inverse gamma correction; typical value not specified [S1, unofficial]. `L_white` is 4.0 [S1, unofficial]. `a` is 0.04 [S2, unofficial]. `Y_log_av` is the average logarithmic luminance, context-dependent [S2, unofficial].

### Numbered Steps
#### Variant A: Per-Channel (Source [S1, unofficial])
1. Sample the input texture at the current fragment position to get source color `src` [S1, unofficial].
2. Multiply the RGB components of `src` by the exposure uniform `uExposure` [S1, unofficial].
3. Apply the `reinhard2` function to each RGB component [S1, unofficial].
4. Raise the resulting RGB vector to the power of `1.0 / uGamma` (inverse gamma) [S1, unofficial].
5. Output the result as `oColor` with alpha 1.0 [S1, unofficial].

#### Variant B: Luminance-Preserving (Source [S2, unofficial])
1. Convert HDR RGB to Yxy color space: `float3 val_Yxy = rgb2Yxy( hdr_value );` [S2, unofficial].
2. Extract the luminance (Y) channel: `float Y = val_Yxy.x;` [S2, unofficial].
3. Compute the relative luminance: `float Y_rel = a * Y / Y_log_av;` [S2, unofficial].
4. Apply the tone mapping curve to the luminance: `float mapped_Y = Y_rel * (1.0f + Y_rel / (Y_max * Y_max)) / (1.0f + Y_rel);` [S2, unofficial].
5. Reconstruct the Yxy vector with the mapped luminance: `float3 mapped_Yxy = make_float3( mapped_Y, val_Yxy.y, val_Yxy.z );` [S2, unofficial].
6. Convert the mapped Yxy back to RGB: `float3 mapped_rgb = Yxy2rgb( mapped_Yxy );` [S2, unofficial].
7. Return the mapped RGB value [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reinhard_tone_mapping(src_rgb, u_exposure, u_gamma, l_white=4.0):
    """
    Applies Reinhard tone mapping to an HDR RGB color.
    Implements Variant A (Per-Channel) from [S1, unofficial].
    """
    # Step 2: Multiply RGB components by exposure
    c_exp = [src_rgb[0] * u_exposure, src_rgb[1] * u_exposure, src_rgb[2] * u_exposure]
    
    # Step 3: Apply reinhard2 function to each component
    l_white_sq = l_white * l_white
    c_mapped = []
    for i in range(3):
        x = c_exp[i]
        y = (x * (1.0 + x / l_white_sq)) / (1.0 + x)
        c_mapped.append(y)
        
    # Step 4: Raise to the power of 1.0 / uGamma
    inv_gamma = 1.0 / u_gamma
    c_out = [val ** inv_gamma for val in c_mapped]
    
    return c_out
```

### Edge Cases and Pitfalls
Floating point precision may cause artifacts if HDR values are extremely large before exposure adjustment [G]. The Reinhard function maps $[0, \infty)$ to $[0, 1)$, so values at infinity map to 1.0 [G]. Variant A can cause color shifts if RGB components have vastly different magnitudes, as the non-linear compression is applied independently [G]. Variant B requires scene-wide statistics ($Y_{log\_av}$) which are not available in a simple fragment shader without prior passes [S2, unofficial]. Clamping or careful normalization is recommended if values exceed representable ranges [G].

## Operating characteristics
The method runs in $O(1)$ time and memory per pixel [G]. It is extremely fast and suitable for real-time rendering, often implemented in a single fragment shader pass [S1, unofficial]. Strengths include simple implementation and better highlight preservation compared to linear scaling [G]. Limitations include potential color balance alteration in the per-channel variant and lack of local contrast adaptation without additional passes [G]. It is best used for final image output or real-time visualization where performance is critical [G]. It should be avoided when perceptual uniformity across varying lighting conditions is required or when color accuracy is paramount [G].

## Background
Reinhard tone mapping was introduced by Erik Reinhard et al. in "Photographic Tone Reproduction for Digital Images" (2002) [G]. It is based on a simplified model of the human visual system's response to light [G]. The rational function provides smooth compression of high dynamic range values while maintaining relative brightness of highlights [G]. The implementation in [S1, unofficial] is part of a continuous spectral volume rendering pipeline, while [S2, unofficial] integrates it into a Qt/Optix volume rendering application [S1, S2, unofficial].

## Sources
[S1] UL-FRI-LGM/continuous-spectral-volume-rendering, https://github.com/UL-FRI-LGM/continuous-spectral-volume-rendering, fetched 2026-11-02 (unofficial)
[S2] Joke-Dk/QtOptixVolumeRender, https://github.com/Joke-Dk/QtOptixVolumeRender, fetched 2026-11-03 (unofficial)
