# Multi-Texture Correct Blending
## Overview
Multi-Texture Correct Blending is a hardware-accelerated technique that combines $n$ texture images onto a single polygon so that the resulting fragment blends into the frame buffer with the exact same result as rendering $n$ separate polygons with single textures [S1]. It sets itself apart from standard multi-texturing by using register combiners to explicitly compute intermediate blending terms, ensuring mathematical equivalence to sequential polygon rendering [S1].

## How it works
**Inputs and Outputs:**
- **Inputs:** $n$ texture images (slices), where each texture $i$ provides color $C_{ti}$ and alpha $A_{ti}$, and the current frame buffer color $C_d$ [S1].
- **Outputs:** Final fragment color $C_s$ and alpha $A_s$ blended into the frame buffer [S1].

**Data Structures:**
The method relies on the OpenGL Register Combiner extension [S1]. The state is defined by the configuration of combiner stages:
- **General Combiner 0:** RGB portion calculates $C_{t0} A_{t0}$ and $C_{t1} A_{t1}$; Alpha portion computes $(1 - A_{t0})(1 - A_{t1})$ [S1].
- **Final Combiner:** Calculates the resulting RGB value $C_s$ [S1].
- **Blend Function:** Configured via `glBlendFunc(GL_ONE, GL_SRC_ALPHA)` [S1].

**Numbered Steps:**
1. **Configure Blending:** Set the blend function to `glBlendFunc(GL_ONE, GL_SRC_ALPHA)` [S1].
2. **Setup General Combiner 0 (RGB):** Program the RGB portion to calculate the product of color and alpha for each texture, yielding $C_{t0} A_{t0}$ and $C_{t1} A_{t1}$ [S1].
3. **Setup General Combiner 0 (Alpha):** Program the Alpha portion to compute the remaining transparency $(1 - A_{t0})(1 - A_{t1})$ [S1].
4. **Setup Final Combiner:** Route the outputs from General Combiner 0 RGB to the Final Combiner, which calculates $C_s = C_{t0} A_{t0} (1 - A_{t1}) + C_{t1} A_{t1}$ [S1].
5. **Output Alpha:** Use the Alpha portion of General Combiner 0 directly as the fragment alpha $A_s = (1 - A_{t0})(1 - A_{t1})$ [S1].
6. **Render:** Draw the polygon with the $n$ textures bound [S1].
7. **Final Blend:** Blend the fragment into the frame buffer using the function from Step 1, yielding $C_{d00} = C_s \cdot 1 + C_d \cdot A_s = C_{t1} A_{t1} + C_{t0} A_{t0} (1 - A_{t1}) + C_d (1 - A_{t0}) (1 - A_{t1})$ [S1].

**Formulas:**
For two slices, the core blending equations are:
- Intermediate Color Term 1: $T_0 = C_{t0} A_{t0}$ [S1].
- Intermediate Color Term 2: $T_1 = C_{t1} A_{t1}$ [S1].
- Final Color: $C_s = T_0 (1 - A_{t1}) + T_1$ [S1].
- Final Alpha: $A_s = (1 - A_{t0}) (1 - A_{t1})$ [S1].
- Destination Color after blending: $C_{d00} = C_s + C_d A_s$ [S1].

For $n$ slices, the logic extends by chaining combiners or using a more complex combiner setup to accumulate the terms $C_{ti} A_{ti}$ and the remaining transparency $\prod (1 - A_{ti})$ [S1].

**Parameters:**
- **Blend Function:** `GL_ONE`, `GL_SRC_ALPHA` [S1].
- **Texture Environment:** `GL REPLACE` [S1].

**Edge Cases and Pitfalls:**
- **Precision:** The method relies on fixed-point or floating-point arithmetic in the register combiners. Precision loss may occur if alpha values are very small or very large, affecting the accuracy of the $(1 - A)$ terms [G].
- **Degenerate Input:** If all textures have $A=0$, the result is the background color. If all $A=1$, the result is the last texture's color [G].
- **Hardware Support:** Requires hardware support for register combiners. Not available on modern programmable pipelines without emulation or shader equivalents [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def multi_texture_correct_blending(textures, frame_buffer_color):
    # textures: list of (C_t, A_t) tuples, e.g., [(C_t0, A_t0), (C_t1, A_t1)]
    # frame_buffer_color: (C_d, A_d) tuple
    # Assumes n=2 as specified in the source specification [S1]
    C_t0, A_t0 = textures[0]
    C_t1, A_t1 = textures[1]
    C_d, _ = frame_buffer_color

    # General Combiner 0 RGB: compute C_t0 * A_t0 and C_t1 * A_t1
    term0 = C_t0 * A_t0
    term1 = C_t1 * A_t1

    # General Combiner 0 Alpha: compute (1 - A_t0) * (1 - A_t1)
    alpha_remaining = (1.0 - A_t0) * (1.0 - A_t1)

    # Final Combiner RGB: compute C_s = C_t0 * A_t0 * (1 - A_t1) + C_t1 * A_t1
    C_s = term0 * (1.0 - A_t1) + term1

    # Output Alpha: A_s = alpha_remaining
    A_s = alpha_remaining

    # Final Blend: C_d00 = C_s * 1.0 + C_d * A_s
    C_d00 = C_s * 1.0 + C_d * A_s

    return C_d00, A_s
```

## Subtopics

### [Multi-Texture Register Combiner Volume Rendering](14503-multi-texture-register-combiner-volume-rendering.md)
A volume rendering technique that uses multi-texture register combiners to perform interpolation and compositing in a single rendering pass, bypassing standard OpenGL texturing units. It represents the volume data set using three object-aligned texture stacks and selects the active stack based on the view direction to prevent degenerated projected polygons. It differs from standard OpenGL 1.2 multi-texturing by providing explicit per-fragment control through a two-stage general combiner and a final combiner, which efficiently resolves dynamic opacity adaptation and avoids the visual artifacts of simple bilinear interpolation. Choose this variant when explicit per-fragment control and dynamic opacity adaptation are required over standard multi-texturing.

## Operating characteristics
- **Time Complexity:** Constant time per fragment, independent of the number of slices $n$ (assuming fixed combiner stages or efficient chaining) [G].
- **Memory Complexity:** Low. Requires only the texture memory and combiner state registers [G].
- **Measured Performance:** Not given in the sources. [G]
- **Strengths:** Visually correct blending equivalent to software compositing; efficient use of hardware; reduces overdraw and depth sorting overhead [G].
- **Limitations:** Limited by the number of available register combiners; not supported on modern programmable shaders without explicit implementation; precision issues with many slices [G].
- **When to use:** When using legacy OpenGL hardware with register combiner support and correct alpha blending is critical [G].
- **When not to use:** On modern hardware with programmable shaders, where fragment shaders can implement the same logic more flexibly [G].

## Background
The method was introduced in the context of interactive volume rendering on standard PC graphics hardware [S1]. It addresses the limitations of early 3D accelerators that lacked support for complex blending operations in multi-texturing modes [S1]. The technique leverages the register combiner extension to perform the necessary arithmetic operations in hardware [S1].

## Sources
[S1] Interactive Volume Rendering on Standard PC Graphics Hardware, https://courses.cs.duke.edu/spring03/cps296.8/papers/VolVisforPCHardware.pdf, fetched 2026-10-28
