# Multi-Sample Anti-Aliasing via Ray Distribution

Also called: MSAA via Ray Distribution, Multi-ray AA, Multi-sample AA, Multi-sampling for rendering, Multisampling, Ray Distribution AA, Subpixel Accumulation, Supersampling for Anti-Aliasing

## Overview
Multi-Sample Anti-Aliasing via Ray Distribution is an image-order technique that mitigates aliasing artifacts, such as jagged edges and moiré patterns, by casting multiple rays per pixel at offset sub-pixel coordinates and averaging the resulting color values [S1, unofficial][S2, unofficial][S3, unofficial][S4, unofficial][S5][S6, unofficial][S7, unofficial]. It sets itself apart from nearest alternatives by explicitly distributing sample origins within the pixel footprint to approximate the integral over the pixel area, rather than relying on post-processing convolution or adaptive depth-variance heuristics [S2, unofficial][S5][S6, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Pixel coordinates $(x, y)$, an antialiasing mode selector $AA \in \{1, 2, 3, 4\}$, and a rendering function `render(uv)` that returns the color at texture coordinates `uv` [S3, unofficial].
*   **Output:** A single averaged color value for the pixel [S1, unofficial][S3, unofficial][S6, unofficial].

**Data Structures:**
*   **Uniform/Parameter:** `AA` (integer), selecting the sampling mode [S3, unofficial].
*   **Fragment State:** `gl_FragCoord` (vec2), providing the integer pixel coordinates $(x, y)$ used to determine parity-based offsets [S3, unofficial].

**Numbered Steps:**
1.  **Select Mode:** Determine the number of samples $N$ based on the `AA` uniform. If `AA` is not 1, 2, or 3, default to 4 [S3, unofficial].
2.  **Generate Offsets:** Calculate 2D offset vectors $(\delta u, \delta v)$ for each of the $N$ samples within the unit square $[0, 1] \times [0, 1]$ representing the pixel area. The offsets depend on the mode and, for modes 2 and 3, the parity of the pixel coordinates [S3, unofficial].
3.  **Cast Rays:** For each sample $i \in \{0, \dots, N-1\}$, compute the texture coordinate $uv_i$ using the calculated offsets (or absolute positions if the source defines them as absolute UVs within the pixel) [S3, unofficial]. Call `render(uv_i)` to obtain color $C_i$ [S3, unofficial].
4.  **Accumulate:** Sum the color values: $C_{sum} = \sum_{i=0}^{N-1} C_i$ [S1, unofficial][S3, unofficial].
5.  **Average:** Compute the final color $C_{final} = C_{sum} / N$ [S1, unofficial][S3, unofficial][S6, unofficial].

**Formulas and Offsets:**
Let $bxy = (x + y) \pmod 2$ and $nbxy = 1 - bxy$, where $x, y$ are the integer pixel coordinates [S3, unofficial].

*   **AAx1 ($N=1$):**
    *   Offset: $(0, 0)$ [S3, unofficial].
    *   Formula: $C_{final} = \text{render}(\text{getUV}(vec2(0)))$ [S3, unofficial].

*   **AAx2 ($N=2$):**
    *   Offsets: $(0.33 \cdot nbxy, 0)$ and $(0.33 \cdot bxy, 0.66)$ [S3, unofficial].
    *   Formula: $C_{final} = \frac{1}{2} \left( \text{render}(\text{getUV}(vec2(0.33 \cdot nbxy, 0.))) + \text{render}(\text{getUV}(vec2(0.33 \cdot bxy, 0.66))) \right)$ [S3, unofficial].

*   **AAx3 ($N=3$):**
    *   Offsets: $(0.66 \cdot nbxy, 0)$, $(0.66 \cdot bxy, 0.66)$, and $(0.33, 0.33)$ [S3, unofficial].
    *   Formula: $C_{final} = \frac{1}{3} \left( \text{render}(\text{getUV}(vec2(0.66 \cdot nbxy, 0.))) + \text{render}(\text{getUV}(vec2(0.66 \cdot bxy, 0.66))) + \text{render}(\text{getUV}(vec2(0.33, 0.33))) \right)$ [S3, unofficial].

*   **AAx4 ($N=4$):**
    *   Let $e = (0.125, -0.125, 0.375, -0.375)$ [S3, unofficial].
    *   Offsets: $(e.x, e.z)$, $(e.y, e.w)$, $(e.w, e.x)$, $(e.z, e.y)$ [S3, unofficial].
    *   Formula: $C_{final} = \frac{1}{4} \left( \text{render}(\text{getUV}(e.xz)) + \text{render}(\text{getUV}(e.yw)) + \text{render}(\text{getUV}(e.wx)) + \text{render}(\text{getUV}(e.zy)) \right)$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_aa(x: int, y: int, aa_mode: int, render_func) -> Color:
    """
    Renders a pixel with multi-sample anti-aliasing.
    
    Args:
        x: Integer x-coordinate of the pixel.
        y: Integer y-coordinate of the pixel.
        aa_mode: Integer 1, 2, 3, or 4. Defaults to 4 if invalid.
        render_func: Function taking a vec2 UV coordinate and returning a Color.
        
    Returns:
        Averaged Color for the pixel.
    """
    # Default to AAx4 if mode is not 1, 2, or 3
    if aa_mode not in (1, 2, 3):
        aa_mode = 4

    if aa_mode == 1:
        # Single ray at center (offset 0,0)
        uv = vec2(0.0, 0.0)
        return render_func(uv)

    elif aa_mode == 2:
        # Parity-based offsets
        bxy = (x + y) & 1
        nbxy = 1 - bxy
        
        uv1 = vec2(0.33 * nbxy, 0.0)
        uv2 = vec2(0.33 * bxy, 0.66)
        
        col1 = render_func(uv1)
        col2 = render_func(uv2)
        
        return (col1 + col2) / 2.0

    elif aa_mode == 3:
        # Parity-based offsets + fixed center-ish offset
        bxy = (x + y) & 1
        nbxy = 1 - bxy
        
        uv1 = vec2(0.66 * nbxy, 0.0)
        uv2 = vec2(0.66 * bxy, 0.66)
        uv3 = vec2(0.33, 0.33)
        
        col1 = render_func(uv1)
        col2 = render_func(uv2)
        col3 = render_func(uv3)
        
        return (col1 + col2 + col3) / 3.0

    elif aa_mode == 4:
        # Fixed offsets derived from vec4(0.125, -0.125, 0.375, -0.375)
        e_x = 0.125
        e_y = -0.125
        e_z = 0.375
        e_w = -0.375
        
        uv1 = vec2(e_x, e_z)
        uv2 = vec2(e_y, e_w)
        uv3 = vec2(e_w, e_x)
        uv4 = vec2(e_z, e_y)
        
        col1 = render_func(uv1)
        col2 = render_func(uv2)
        col3 = render_func(uv3)
        col4 = render_func(uv4)
        
        return (col1 + col2 + col3 + col4) / 4.0
```

**Parameters:**
*   `AA`: Integer uniform selecting the mode (1, 2, 3, or 4) [S3, unofficial].
*   Number of samples: Determined by `AA` (1 to 4) [S3, unofficial]. Higher numbers reduce aliasing but increase computation time [S7, unofficial].

**Edge Cases and Pitfalls:**
*   **Performance:** This technique significantly reduces framerate due to the increased ray count, as rendering time increases linearly with the number of samples [S1, unofficial][S2, unofficial][S7, unofficial].
*   **Optimization:** An optimization is to only perform AA if the iteration count (or similar metric indicating object edges) is above average, as this likely indicates a silhouette edge where aliasing is most visible [S1, unofficial].
*   **Aliasing Sources:** Artifacts are most notable along silhouette edges where abrupt changes in intensity occur [S6, unofficial].

## Subtopics

### Regular Sampling
Samples are distributed in a regular grid within the pixel [S5]. Simple to implement but can produce patterned artifacts [S5].

### Jittered Sampling
Introduces random offsets to ray origins within the pixel grid to distribute samples more evenly and reduce patterned artifacts compared to uniform grids [S5].

### n-Rooks Sampling
Listed as a supersampling distribution technique alongside Regular, Jittered, Multi-Jittered, and Hammersley sampling [S6, unofficial].

### Multi-Jittered Sampling
Listed as a supersampling distribution technique alongside Regular, Jittered, n-Rooks, and Hammersley sampling [S6, unofficial].

### Hammersley Sampling
Listed as a supersampling distribution technique alongside Regular, Jittered, n-Rooks, and Multi-Jittered sampling [S6, unofficial].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of samples $N$. Rendering time increases linearly because the same number of interpolations and ray marching steps are required for each sample [S2, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** Significantly reduces framerate compared to single-sampling due to the $N$-fold increase in ray casting operations [S1, unofficial].
*   **Strengths:** Effectively removes jagged edges and reduces moiré patterns by approximating the integral over the pixel area [S1, unofficial][S5].
*   **Limitations:** Computationally expensive; performance scales directly with sample count [S1, unofficial][S7, unofficial].
*   **When to use:** When high-quality anti-aliasing is required and computational resources allow for multiple rays per pixel [S1, unofficial][S4, unofficial].
*   **When not to use:** When framerate is critical and the scene does not contain high-frequency details or sharp edges that benefit from supersampling [S1, unofficial].

## Background
*   **Origin:** The technique is a standard application of supersampling in image-order volume rendering, described in various graphics literature and tutorials [S1, unofficial][S2, unofficial][S6, unofficial].
*   **History:** Supersampling is a fundamental anti-aliasing technique that reduces artifacts by sampling each pixel with more than one ray and averaging the results [S2, unofficial][S6, unofficial]. Specific implementations using parity-based offsets for 2x and 3x sampling appear in modern shader-based ray marching tutorials [S3, unofficial].
*   **Usage:** Used in real-time volume rendering and offline ray tracing to improve visual quality at the cost of performance [S4, unofficial][S7, unofficial].

## Sources
[S1] Raymarching Distance Fields (2013), http://9bitscience.blogspot.com/2013/07/raymarching-distance-fields_14.html, fetched 2026-10-26 (unofficial)
[S2] DTIC ADA215533: Sampling Scattered Data Onto Rectangular Grids for Volume Visualization, https://archive.org/details/DTIC_ADA215533, fetched 2026-10-26 (unofficial)
[S3] kushchevd/RayMarching, https://github.com/kushchevd/RayMarching, fetched 2026-10-26 (unofficial)
[S4] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S5] ray casting, https://grokipedia.com/page/Ray_casting, fetched 2026-10-26
[S6] Volume ray casting techniques and applications using general purpose computations on graphics processing units, https://repository.rit.edu/cgi/viewcontent.cgi?article=6466&context=theses, fetched 2026-10-28 (unofficial)
[S7] The LLNL High Accuracy Volume Renderer for Unstructured Data: Capabilities, Current Limits, and Potential for ASCI/VIEWS Deployment, https://digital.library.unt.edu/ark:/67531/metadc1418933/?q=volume data compression rendering, fetched 2026-10-28 (unofficial)
