# Tonemapping and Gamma Correction

Also called: Color Clamping, Exposure and Gamma Correction, Final image processing, Gamma Correction & PPM Output, PPM Writer, tonemap

## Overview
Tonemapping and Gamma Correction is the final image processing stage that converts high dynamic range (HDR) linear radiance values into a low dynamic range (LDR) image suitable for display [S2][S3, unofficial]. It differs from its sibling [ACES Filmic Tone Mapping](4228-aces-filmic-tone-mapping.md) by using a parameterized pipeline of exponential compression and gamma encoding rather than a perceptual filmic curve [S2][S3, unofficial]. This method ensures the final image fits within the displayable range while correcting for monitor gamma and shadow purity [S2][S3, S5, unofficial].

## How it works
The method processes the HDR color buffer through a sequence of exposure adjustment, exponential compression, chroma preservation, black point correction, and gamma encoding [S3, S5, unofficial].

### Inputs and Outputs
- **Input**: An HDR color buffer containing accumulated radiance $C_{\text{in}}$ for each pixel [S3, S4, unofficial].
- **Output**: An LDR color buffer containing the final displayable color $C_{\text{out}}$ [S3, S4, unofficial].

### Data Structures
- **Color Buffer**: A 2D image buffer with dimensions equal to the screen resolution $(W, H)$ [S4, unofficial].
- **Uniforms**:
  - `exposure` ($E$): Scalar float for brightness scaling. Typical value: $1.35$ [S3, unofficial] or configurable via `renderer->tonemap_exposure` [S4, unofficial].
  - `gamma` ($\gamma$): Scalar float for display gamma. Typical value: $2.2$ [S3, S5, unofficial].
  - `resolution`: A `vec2` containing $(W, H)$ [S4, unofficial].

### Steps

1. **Exposure and Exponential Compression**:
   Apply the exponential tone mapping operator to compress the dynamic range and adjust brightness [S2].
   $$ C_1 = 1 - \exp(-E \cdot C_{\text{in}}) $$
   where $E = 1.35$ [S3, unofficial]. This step compresses the dominant channel hardest, which desaturates bright colors [S3, unofficial].

2. **Chroma Preservation**:
   Restore saturation lost during exponential tonemapping by mixing the current color with a luminance-only version [S3, unofficial].
   Calculate luminance $L$ using standard coefficients:
   $$ L = 0.2126 \cdot R + 0.7152 \cdot G + 0.0722 \cdot B $$
   Mix the luminance vector $\mathbf{L} = (L, L, L)$ with the current color $C_1$ using a chroma mix factor $k = 1.32$:
   $$ C_2 = \text{clamp}( \text{mix}(\mathbf{L}, C_1, 1.32), 0.0, 1.0 ) $$
   [S3, unofficial]

3. **Black Point Correction (Channel-wise)**:
   Gamma lifting ($pow(col, 1/\gamma)$) lifts near-black values, causing visible haze (e.g., washed-out teal instead of deep blue-violet) [S5, unofficial]. Subtract a channel-specific black point vector $\mathbf{B} = (B_R, B_G, B_B)$ and clamp to zero [S3, unofficial].
   $$ C_3 = \text{max}( C_2 - \mathbf{B}, \mathbf{0} ) $$
   Sources disagree on the exact vector: one implementation uses $(0.006, 0.008, 0.007)$ [S3, unofficial], while another uses $(0.0175, 0.0160, 0.0060)$ for Red, Green, Blue respectively [S5, unofficial].

4. **Gamma Correction**:
   Apply gamma encoding to convert linear light values to non-linear display values [S3, unofficial].
   $$ C_4 = C_3^{1/\gamma} $$
   Typical $\gamma$: $2.2$ [S3, S5, unofficial].

5. **Final Scaling Variant**:
   Some implementations scale the output to 8-bit integer range using a square root and sample count instead of exponential tonemapping:
   $$ C_{\text{out}} = \text{clamp}\left( 255 \cdot \sqrt{\frac{C_{\text{in}}}{S}}, 0, 255 \right) $$
   Where $S$ is `samplesPerPixel` [S1, unofficial]. This formula is specific to that implementation and differs from the standard pipeline above [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def tonemap_and_gamma(color_buffer, resolution, exposure=1.35, gamma=2.2, black_point=(0.0175, 0.0160, 0.0060)):
    """
    Applies exposure, exponential tonemapping, chroma preservation, black point correction, and gamma correction.
    
    Args:
        color_buffer: 2D list of shape (H, W, 3) with float values (HDR).
        resolution: Tuple (W, H).
        exposure: Float, exposure constant E.
        gamma: Float, display gamma value.
        black_point: Tuple (R, G, B), channel-specific black point subtraction.
        
    Returns:
        2D list of shape (H, W, 3) with float values in [0, 1] (LDR).
    """
    import math
    H, W, _ = len(color_buffer), len(color_buffer[0]), 3
    output = [[[0.0, 0.0, 0.0] for _ in range(W)] for _ in range(H)]
    
    lum_coeffs = [0.2126, 0.7152, 0.0722]
    chroma_mix_factor = 1.32
    bp = list(black_point)
    
    for y in range(H):
        for x in range(W):
            c_in = color_buffer[y][x]
            
            # 1. Exposure and Exponential Compression
            c1 = [1.0 - math.exp(-exposure * c) for c in c_in]
            
            # 2. Chroma Preservation
            lum = sum(c * k for c, k in zip(c1, lum_coeffs))
            # GLSL mix(vec3(lum), col, t) = lum * (1 - t) + col * t
            c2 = [max(0.0, min(1.0, lum * (1.0 - chroma_mix_factor) + c * chroma_mix_factor)) for c in c1]
            
            # 3. Black Point Correction
            c3 = [max(0.0, c - bp_i) for c, bp_i in zip(c2, bp)]
            
            # 4. Gamma Correction
            c4 = [math.pow(c, 1.0 / gamma) for c in c3]
            
            output[y][x] = c4
            
    return output
```

### Parameters
- **Exposure ($E$)**: Controls overall brightness. Default: $1.35$ [S3, unofficial].
- **Gamma ($\gamma$)**: Display gamma. Default: $2.2$ [S3, S5, unofficial].
- **Black Point ($\mathbf{B}$)**: Channel-specific shadow lift correction. Default: $(0.0175, 0.0160, 0.0060)$ [S5, unofficial].
- **Chroma Mix Factor ($k$)**: Weight for chroma restoration. Default: $1.32$ [S3, unofficial].

### Edge Cases and Pitfalls
- **Shadow Haze**: Without black point correction, gamma lifting causes near-zero linear values to become visible haze, particularly affecting green and red channels [S5, unofficial].
- **Desaturation**: Exponential tonemapping desaturates bright colors. Chroma preservation is required to maintain vividness [S3, unofficial].
- **Precision**: Clamp operations must be applied after mixing and black point subtraction to prevent negative values or overflow [S3, S5, unofficial].

## Subtopics

### [Explicit Tone Mapping](11070-explicit-tone-mapping.md)
Explicit tone mapping is a post-processing step that compresses the high dynamic range (HDR) RGB image output from volume rendering into a perceptible low dynamic range (LDR) image suitable for display. It differs from implicit or learned tone mapping methods by using a fixed, parameterized mathematical function—typically combining exposure scaling, a global tone-mapping operator (such as Reinhard), and gamma correction—to simulate camera response and ensure the final image fits within the displayable range. Choose it when deterministic, parameter-driven control over the HDR-to-LDR mapping is required.

### Channel-wise Black Point Correction
A post-processing step to correct color purity in shadows [S5, unofficial]. Gamma lifting ($pow(col, 1/2.2)$) lifts near-black values, causing visible haze [S5, unofficial]. Choose it when deep shadow fidelity is critical and gamma encoding introduces unwanted color casts in dark regions [S5, unofficial].

### Chroma-Preserving Tonemapping
A post-processing step applied after tonemapping to restore saturation to bright colors that were desaturated by exponential tonemapping [S3, unofficial]. It mixes the original color with a luminance-only version, weighted to preserve chroma [S3, unofficial]. Choose it when exponential compression causes vivid highlights to drift toward neutral tones [S3, unofficial].

### Final Fabric Enhancement
A postprocessing step that scales the red and green color channels by the original color intensities to create a more fabric-like impression, avoiding the misunderstanding of rotating ribbons [S6, book]. Choose it when visualizing tensor field data on surfaces requires enhanced spatial perception and fabric-like texture cues [S6, book].

## Operating characteristics
- **Time Complexity**: $O(W \cdot H)$, where $W$ and $H$ are the screen dimensions [G].
- **Memory Complexity**: $O(W \cdot H)$ for the input and output color buffers [G].
- **Measured Performance**: Not given in the sources.
- **Scaling**: Performance scales linearly with pixel count; implementation typically uses compute shaders or fragment shaders for parallel execution [S4, unofficial].
- **Strengths**: Simple to implement and parameterized [S3, S5, unofficial]. Exponential compression handles high dynamic range efficiently [S2].
- **Limitations**: Exponential tonemapping desaturates bright colors, requiring a separate chroma preservation step [S3, unofficial]. Gamma lifting causes visible haze in shadows without black point correction [S5, unofficial].
- **When to use**: When a parameterized pipeline is sufficient and shadow fidelity is managed via black point correction [S3, S5, unofficial].
- **When not to use**: When a perceptual filmic curve is required instead of exponential compression [S2].

## Background
Tonemapping and Gamma Correction originated as standard practices in computer graphics to bridge the gap between HDR rendering and LDR displays [S2][S3, unofficial]. The specific pipeline described here, including exponential tonemapping and chroma preservation, was developed for real-time spectral scattering in large-scale natural participating media [S2] and visualized in educational contexts using Manim and GLSL [S3, S5, unofficial]. The method is used in various volume rendering implementations, including those for fabric-like visualization of tensor field data [S6, book].

## Sources
[S1] hexhowells/GoTracer, https://github.com/hexhowells/GoTracer, fetched 2026-10-26 (unofficial)
[S2] Real-time spectral scattering in large-scale natural participating media, https://doi.org/10.1145/1925059.1925074, fetched 2026-10-28
[S3] el-bakkali/manim-glsl-butterflies, https://github.com/el-bakkali/manim-glsl-butterflies, fetched 2026-10-26 (unofficial)
[S4] nihofm/volren: Simple OpenGL-based renderer for ..., https://github.com/nihofm/volren, fetched 2026-10-29 (unofficial)
[S5] el-bakkali/manim-glsl-jellyfish, https://github.com/el-bakkali/manim-glsl-jellyfish, fetched 2026-10-26 (unofficial)
[S6] Fabric-Like Visualization of Tensor Field Data on Arbitrary Surfaces in Image Space, https://doi.org/10.1007/978-3-642-27343-8_4, fetched 2026-10-27 (book)
