# Layered SDF Compositing
## Overview
Layered SDF Compositing composites a fixed number of discrete layers (1, 2, or 4) using pre-multiplied alpha blending and linear interpolation on color values [S1, unofficial]. It solves the rendering of layered glyph outlines (e.g., SDF faces and strokes) by applying a deterministic blending sequence without per-pixel ray casting [S1, unofficial].

## How it works
**Inputs and Outputs:**
The method takes $N$ layers, where $N \in \{1, 2, 4\}$ [S1, unofficial]. Each layer $i$ provides a color $C_i$ (RGB) and an alpha $\alpha_i$ (A) [S1, unofficial]. The output is a single final color $C_{final}$ (RGB) and accumulated alpha $\alpha_{final}$ (A) [S1, unofficial].

**Data Structures:**
Layers are processed in a fixed hierarchical order [S1, unofficial]. The implementation uses specific alpha components (`alpha.x`, `alpha.y`, `alpha.z`, `alpha.w`) corresponding to layers 0 through 3, and color variables (`color0` to `color3`) [S1, unofficial].

**Steps:**
1. **Pre-multiplication:** For each layer $i$, multiply its RGB color by its alpha: $C_i' = C_i \cdot \alpha_i$ [S1, unofficial].
2. **Layer-Specific Compositing:**
   - **Layer1:** Multiply `color0.a` by `alpha`; set `outColor = color0` [S1, unofficial].
   - **Layer2:** Multiply `color1.a` by `alpha.y`; compute `outColor = lerp(color1, color0, alpha.x)` [S1, unofficial].
   - **Layer4:** Multiply `color3.a` by `alpha.w`; compute `outColor = lerp(lerp(lerp(color3, color2, alpha.z), color1, alpha.y), color0, alpha.x)` [S1, unofficial].
3. **Un-premultiplication:** Divide `outColor.rgb` by `outColor.a` to obtain the final non-premultiplied color [S1, unofficial].

**Formulas:**
Let $C_i$ and $\alpha_i$ be the input color and alpha for layer $i$ [G].
Let $C_i' = C_i \cdot \alpha_i$ be the pre-multiplied color [G].
The linear interpolation function is defined as $\text{lerp}(A, B, t) = A(1-t) + Bt$ [G].

**Layer1:**
$$
C_{out} = C_0'
$$
$$
\alpha_{out} = \alpha_0
$$
The source specifies `outColor = color0` after multiplying `color0.a` by `alpha` [S1, unofficial].

**Layer2:**
Inputs: $C_0, \alpha_0$ (Layer 0), $C_1, \alpha_1$ (Layer 1).
Parameters: $\alpha_x = \alpha_0$, $\alpha_y = \alpha_1$.
$$
C_{out} = C_1'(1 - \alpha_0) + C_0'\alpha_0
$$
$$
\alpha_{out} = \alpha_1 + \alpha_0(1 - \alpha_1) \quad \text{[G]}
$$

**Layer4:**
Inputs: $C_0, \alpha_0$; $C_1, \alpha_1$; $C_2, \alpha_2$; $C_3, \alpha_3$.
$$
C_{out} = \text{lerp}(\text{lerp}(\text{lerp}(C_3', C_2', \alpha_2), C_1', \alpha_1), C_0', \alpha_0)
$$
$$
\alpha_{out} = 1 - (1-\alpha_0)(1-\alpha_1)(1-\alpha_2)(1-\alpha_3) \quad \text{[G]}
$$
Final Color:
$$
C_{final} = \frac{C_{out}}{\alpha_{out}}
$$

**Parameters:**
Not given in the sources.

**Edge Cases:**
- Division by zero: If `alpha_out` is 0, the color is undefined [G].
- Precision: Premultiplication can lose precision if alphas are very small [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def layered_sdf_compositing(layers, num_layers):
    """
    layers: list of tuples (color: list[float], alpha: float)
    num_layers: int (1, 2, or 4)
    Returns: (final_color: list[float], final_alpha: float)
    """
    # Premultiply colors
    premultiplied = []
    for i in range(num_layers):
        c, a = layers[i]
        premultiplied.append(([c[j] * a for j in range(3)], a))
    
    if num_layers == 1:
        c0_p, a0 = premultiplied[0]
        # Layer1: Multiply color0.a by alpha; set outColor = color0
        c_out = c0_p
        alpha_out = a0
        if alpha_out > 0:
            c_final = [c_out[j] / alpha_out for j in range(3)]
        else:
            c_final = [0.0, 0.0, 0.0]
        return c_final, alpha_out

    elif num_layers == 2:
        c0_p, a0 = premultiplied[0]
        c1_p, a1 = premultiplied[1]
        
        # Layer2: Multiply color1.a by alpha.y; compute outColor = lerp(color1, color0, alpha.x)
        c_out = [c1_p[j] * (1.0 - a0) + c0_p[j] * a0 for j in range(3)]
        
        # Alpha accumulation (Standard)
        alpha_out = a1 + a0 * (1.0 - a1)
        
        if alpha_out > 0:
            c_final = [c_out[j] / alpha_out for j in range(3)]
        else:
            c_final = [0.0, 0.0, 0.0]
        return c_final, alpha_out

    elif num_layers == 4:
        c0_p, a0 = premultiplied[0]
        c1_p, a1 = premultiplied[1]
        c2_p, a2 = premultiplied[2]
        c3_p, a3 = premultiplied[3]
        
        # Layer4: Multiply color3.a by alpha.w; compute outColor = lerp(lerp(lerp(color3, color2, alpha.z), color1, alpha.y), color0, alpha.x)
        c_temp1 = [c3_p[j] * (1.0 - a2) + c2_p[j] * a2 for j in range(3)]
        c_temp2 = [c_temp1[j] * (1.0 - a1) + c1_p[j] * a1 for j in range(3)]
        c_out = [c_temp2[j] * (1.0 - a0) + c0_p[j] * a0 for j in range(3)]
        
        # Alpha accumulation (Standard)
        transmittance = (1.0 - a0) * (1.0 - a1) * (1.0 - a2) * (1.0 - a3)
        alpha_out = 1.0 - transmittance
        
        if alpha_out > 0:
            c_final = [c_out[j] / alpha_out for j in range(3)]
        else:
            c_final = [0.0, 0.0, 0.0]
        return c_final, alpha_out
    else:
        raise ValueError("Only 1, 2, or 4 layers are supported")
```

## Subtopics

### [SDF Underlay & Inner Underlay](5612-sdf-underlay-inner-underlay.md)
Renders a blurred, colored border either behind (underlay) or inside (inner underlay) the primary glyph face. It differs from standard outline methods by allowing the border to be offset in UV space independently of the glyph geometry and by supporting "inner" rendering where the border appears within the filled region of the character. Choose this when you need decorative or depth-indicating borders that are not strictly part of the glyph's stroke geometry.

### Multi-Smoke Layer Compositing
A compositing technique that blends up to 8 smoke layers by iteratively selecting the nearest smoke layer based on depth texture and blending it with the accumulated color [S2, unofficial]. It differs from standard layered compositing by dynamically resolving layer order via depth comparison rather than fixed layer indices [S2, unofficial]. Choose this when rendering volumetric smoke with multiple overlapping density layers where depth ordering is critical [S2, unofficial].

## Operating characteristics
Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] andersblomqvist/unity-nanovdb-renderer, https://github.com/andersblomqvist/unity-nanovdb-renderer, fetched 2026-10-27 (unofficial)
[S2] Voltonik/VolumetricSmoke, https://github.com/Voltonik/VolumetricSmoke, fetched 2026-10-28 (unofficial)
