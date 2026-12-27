# Box Filter Dye Advection

Also called: Hanning filter replacement, Phase-shifted box filter

## Overview
Box Filter Dye Advection replaces the standard Hanning windowed filter in Line Integral Convolution (LIC) with a simple box filter to facilitate natural dye advection effects in vector field visualization [S1, unofficial]. While Hanning filters attenuate values at the ends of the integration path and possess periodic ripples that complicate parameter tuning for smooth dye concentration, the box filter provides a uniform weighting that is easier to control [S1, unofficial]. This method specifically enables phase-shifting of the filter box over time to simulate flow motion in animation sequences [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A 2D vector field, a noise texture (dye), the current animation step $l$, the total number of animation steps $\text{steps}$, and the filter box length $\Delta L$ [S1, unofficial].
*   **Output:** The LIC texture value $F_{\text{out}}(l, x, y)$ for each pixel $(x, y)$ [S1, unofficial].

**Data Structures**
*   **Predicate $T(l, s_i)$:** A boolean function returning 1 if the current streamline position $s_i$ lies within the active filter box range $[L, L + \Delta L)$, and 0 otherwise [S1, unofficial].
*   **Streamline Integration:** Standard backtracking or forward integration along the vector field to determine positions $s_i$ [G].

**Parameters**
*   $l$: Current animation step index, where $l \in [0, \text{steps}-1]$ [S1, unofficial].
*   $\text{steps}$: Total number of LIC animation steps [S1, unofficial].
*   $\Delta L$: Length of the filter box [S1, unofficial].
*   $L$: The base starting position of the filter box along the streamline, which advances with the animation step $l$ [S1, unofficial].

**Algorithm Steps**
1.  For each pixel $(x, y)$, integrate the vector field to generate a streamline segment and sample noise values at discrete positions $s_i$ [G].
2.  Define the filter box range along the streamline as $[L, L + \Delta L)$ [S1, unofficial].
3.  Evaluate $T(l, s_i)$: returns 1 if $s_i \in [L, L + \Delta L)$, else 0 [S1, unofficial].
4.  Handle wrap-around: If $L + \Delta L$ exceeds the domain boundary, apply modulo arithmetic to the end position: $(L + \Delta L) \pmod{\text{steps}}$ [S1, unofficial].
5.  Compute the LIC output using uniform weighting over the active box:
    $$F_{\text{out}}(l,x,y) = \frac{\sum_{i} T(l, s_i) \cdot \text{Noise}(s_i)}{\sum_{i} T(l, s_i)}$$
    The standard LIC convolution with a box filter implies a uniform weight $h_i = 1/\Delta s_i$ over the segment where the predicate is true [S1, unofficial].
6.  Increment $l$ for the next frame [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def box_filter_dye_advection(vector_field, noise_texture, current_step, total_steps, box_length):
    """
    Computes LIC texture using a phase-shifted box filter for dye advection.
    """
    height, width = noise_texture.shape
    output_texture = [[0.0] * width for _ in range(height)]
    
    for y in range(height):
        for x in range(width):
            # Standard LIC streamline integration along vector field [G]
            streamline_positions = [] # Populated by standard backtracking/forward integration [G]
            
            numerator = 0.0
            denominator = 0.0
            
            # Phase shift: base start position L advances with animation step
            L = (current_step * box_length) % total_steps
            
            for s_i in streamline_positions:
                # Predicate T(l, s_i): returns 1 if s_i in [L, L + Delta L), 0 otherwise [S1, unofficial]
                box_end = (L + box_length) % total_steps
                
                # Handle wrap-around if L + Delta L exceeds domain [S1, unofficial]
                if L < box_end:
                    in_box = L <= s_i < box_end
                else:
                    in_box = s_i >= L or s_i < box_end
                
                if in_box:
                    # Uniform weighting for box filter [S1, unofficial]
                    # Standard bilinear sampling of noise_texture at normalized coordinate s_i [G]
                    u, v = s_i * width, s_i * height
                    noise_val = noise_texture[min(height-1, int(v))][min(width-1, int(u))]
                    numerator += noise_val
                    denominator += 1.0
            
            if denominator > 0:
                output_texture[y][x] = numerator / denominator
            else:
                output_texture[y][x] = 0.0
    return output_texture
```

**Edge Cases and Pitfalls**
*   **Re-entry Artifacts:** Box filters can cause artifacts when the filter boxes re-enter the integration interval [S1, unofficial].
*   **Precision:** Modulo arithmetic must be handled carefully to avoid off-by-one errors in the predicate $T(l, s_i)$ [S1, unofficial].
*   **Boundary Discontinuities:** Implementers should be aware of discontinuities at the boundaries of the box filter [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Strengths:** Simpler parameter control compared to Hanning filters; allows for natural dye advection effects; computationally efficient due to uniform weighting [S1, unofficial].
*   **Limitations:** Potential for artifacts when boxes re-enter intervals; less smooth frequency response than Hanning filters [S1, unofficial].
*   **When to use:** When animating vector fields with dye advection is required and smooth, controllable flow motion is desired [S1, unofficial].
*   **When not to use:** When high-frequency noise suppression is critical and artifacts from box filter boundaries are unacceptable without additional smoothing [S1, unofficial].

## Background
The method was developed as an alternative to the Hanning windowed filter used in earlier LIC implementations [5] to better control dye concentration and motion in animations [S1, unofficial]. It builds on the shared principles of filtering and aliasing reduction in LIC [Filtering and Aliasing Reduction](20171-filtering-and-aliasing-reduction.md) [S1, unofficial].

## Sources
[S1] NASA Technical Reports Server (NTRS) 19970011183: Visualizing Vector Fields Using Line Integral Convolution and Dye Advection, https://archive.org/details/NASA_NTRS_Archive_19970011183, fetched 2026-10-26 (unofficial)
