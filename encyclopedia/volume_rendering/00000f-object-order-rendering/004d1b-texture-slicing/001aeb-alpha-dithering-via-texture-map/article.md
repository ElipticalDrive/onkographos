# Alpha Dithering via Texture Map

Also called: Alpha Dithering, Opacity Dithering, Randomized Alpha Rounding, Texture-mapped transfer function alpha dithering

## Overview
Alpha dithering via texture map is a technique to overcome quantization artifacts in 8-bit color components by customizing the final quantization step of the alpha component using pseudo-random rounding [S2]. It expands the range of allowable opacity values on graphics hardware that uses only 8 bits per channel, addressing the issue where very low per-slice opacities become too small to register as slice density increases [S1, S3]. It sets itself apart from standard alpha blending by introducing a stochastic rounding mechanism at the fragment shader level, rather than relying on fixed-function hardware quantization [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A fragment's computed continuous alpha value $\alpha \in [0, 1]$ and texture coordinates for random number lookup [S2].
*   **Output:** A quantized 8-bit alpha value in $[0, 1]$ suitable for the frame buffer [S2].

**Data Structures:**
*   **Pseudo-random number tables:** Two 2D texture maps storing pre-generated random numbers, used to provide the $q$ value per fragment [S2].

**Steps:**
1.  **Retrieve Random Value:** Perform two 2D-texture lookups in the pseudo-random number tables to determine the pseudo-random number $q \in [0, 1]$ for the current fragment [S2].
2.  **Compute Fractional Part:** Calculate the fractional part of the scaled alpha: $f = 255\alpha - \lfloor 255\alpha \rfloor$ [S2].
3.  **Conditional Rounding:** Apply the randomized quantization function:
    $$
    \alpha_{\text{quantized}} = \begin{cases} 
    \frac{\lfloor 255\alpha \rfloor + 1}{255} & \text{if } f > q \\
    \frac{\lfloor 255\alpha \rfloor}{255} & \text{otherwise}
    \end{cases}
    $$
    This rounds up with a probability equal to the fractional part of $255\alpha$, otherwise it rounds down [S2].
4.  **Output and Compositing:** The fragment program outputs the quantized alpha value [S2]. The fixed-function graphics pipeline then composites fragments using hardware blending, which applies a second, non-customizable quantization [S2].

**Parameters:**
*   $q$: A pseudo-random number in $[0, 1]$, determined by texture lookups in tables of random numbers [S2].
*   Table dimensions: $256 \times 256 \times 16$ (where 16 is the dimension corresponding to thickness $l$) were used in the reference implementation [S2].

**Edge Cases and Pitfalls:**
*   **Hardware Quantization:** Graphics hardware performs a second, non-customizable quantization after the blending operation of the fixed-function OpenGL pipeline, which can reintroduce artifacts [S2].
*   **Additive Blending Exception:** Randomized rounding of RGB components is preferable to alpha rounding only in the case of purely additive blending, where the second hardware quantization is ineffective [S2].
*   **Perspective Correction:** The method does not account for varying lengths of viewing rays between slanted slice planes in a perspective view; future work aims to add opacity corrections per pixel for this [S1].
*   **Texture Map Adjustment:** The texture map for the transfer function must be adjusted for the appropriate per-slice opacity whenever the slice plane spacing is changed [S1, S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def alpha_dithering(alpha: float, uv: vec2) -> float:
    """
    Applies randomized alpha rounding to a continuous alpha value.
    
    Args:
        alpha: Continuous alpha value in [0, 1].
        uv: Texture coordinates for random number lookup.
        
    Returns:
        Quantized alpha value in [0, 1].
    """
    # Step 1: Retrieve pseudo-random number q via two 2D texture lookups
    # The sources specify two 2D-texture lookups are needed, but do not detail 
    # the exact combination logic [G]. We assume a standard sampling operation.
    q = (sample_2d_texture(random_table_1, uv) + sample_2d_texture(random_table_2, uv)) / 2.0
    
    # Step 2: Compute fractional part of 255 * alpha
    scaled_alpha = 255.0 * alpha
    floor_alpha = math.floor(scaled_alpha)
    fractional_part = scaled_alpha - floor_alpha
    
    # Step 3: Conditional rounding
    if fractional_part > q:
        quantized_alpha = (floor_alpha + 1.0) / 255.0
    else:
        quantized_alpha = floor_alpha / 255.0
        
    return quantized_alpha

def sample_2d_texture(table: Texture2D, uv: vec2) -> float:
    # Standard graphics operation: samples the red channel of a 2D texture.
    return table[uv].r
```

## Operating characteristics
*   **Time Complexity:** Requires ten arithmetic instructions and two 2D-texture lookups in pseudo-random number tables per fragment [S2].
*   **Measured Performance:** On the blunt fin dataset, alpha dithering increases rendering time from 0.314 seconds (basic enhancements) to 0.621 seconds [S2].
*   **Strengths:** Effectively overcomes quantization artifacts in 8-bit color components for low-opacity slices [S2].
*   **Limitations:** Does not eliminate artifacts caused by the fixed-function hardware's second quantization after blending [S2]. Performance cost is significant (nearly doubling render time in tested scenarios) [S2].
*   **When to use:** When rendering with 8-bit color buffers and low-opacity slices, and the blending mode is not purely additive [S2].
*   **When not to use:** When purely additive blending is used, as randomized rounding of RGB components is preferable in that case [S2].

## Background
The technique was introduced by Williams, Frank, and LaMar [S2, S3]. It is an optimization using texture-mapped transfer functions to expand the range of allowable opacity values on 8-bit per channel graphics hardware [S3]. It addresses the problem in typical scientific volume renderings where polygons have very low opacity to allow transparency, which becomes too small to register as slice density increases [S1, S3].

## Sources

[S1] Volume rendering for curvilinear and unstructured grids, https://doi.org/10.1109/cgi.2003.1214468, fetched 2026-10-24
[S2] PDF Projecting Tetrahedra without Rendering Artifacts, http://vis.computer.org/vis2004/dvd/vis/papers/kraus.pdf, fetched 2026-10-27
[S3] Volume Rendering for Curvilinear and Unstructured Grids, https://www.sci.utah.edu/~csilva/papers/cgi2003.pdf, fetched 2026-10-27
