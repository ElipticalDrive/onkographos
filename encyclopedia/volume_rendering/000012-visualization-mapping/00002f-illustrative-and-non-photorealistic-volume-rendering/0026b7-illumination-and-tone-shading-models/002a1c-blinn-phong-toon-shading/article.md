# Blinn-Phong Toon Shading

Also called: Discrete Shading, Toon Blinn-Phong, Toon Shading

## Overview
Blinn-Phong Toon Shading is a non-photorealistic shading technique that applies stylized lighting by posterizing the diffuse component and applying a harsh cutoff to the specular component of the Blinn-Phong model [S1, unofficial]. It reduces continuous lighting gradients into distinct bands, thereby enhancing feature abstraction and stylistic clarity [S2, unofficial]. Unlike standard Blinn-Phong shading which produces smooth gradients, this method creates a "cartoon-like" appearance by discretizing intensity values, setting it apart from siblings like [Lit Sphere Shading](785-lit-sphere-shading.md) which preserves continuous curvature cues, and [Volume Illustration Tone Shading](805-volume-illustration-tone-shading.md) which may use more complex feature-based color mapping [G].

## How it works
The method operates on fragment-level data, utilizing the volume sample gradient as a proxy for the surface normal orientation [G]. It combines a base color derived from transfer functions with directed illumination effects modulated by discrete intensity scales [G].

**Inputs and Outputs:**
*   **Inputs:** Normalized gradient $\nabla f_n$ (used as normal $N$), light direction vector $L$, view direction vector $V$, base color $C_{base}$, shininess exponent $s$, and discrete shading thresholds [G].
*   **Outputs:** Final fragment color $C_{final}$ [G].

**Data Structures:**
No complex data structures are required beyond standard scalar and vector types [G]. The core logic relies on scalar thresholds for the diffuse component and a single threshold for the specular component [G].

**Parameters:**
*   Shininess $s$: Not given in the sources. [G]
*   Diffuse Thresholds: $A=0.1$, $B=0.3$, $C=0.6$, $D=1.0$ [S1, unofficial].
*   Specular Threshold: $T_{spec} = 0.2$ [S1, unofficial].

**Steps:**
1.  **Compute Diffuse Factor:** Calculate the dot product between the light direction $L$ and the normal $N$, clamped to $[0, 1]$ [S1, unofficial].
    $$ f_{diff} = \max(0, L \cdot N) $$
2.  **Posterize Diffuse Factor:** Map the continuous $f_{diff}$ to one of four discrete levels based on thresholds $A, B, C, D$ [S1, unofficial]:
    *   If $f_{diff} < 0.1$, set $f_{diff} = 0.0$ [S1, unofficial].
    *   If $0.1 \le f_{diff} < 0.3$, set $f_{diff} = 0.3$ [S1, unofficial].
    *   If $0.3 \le f_{diff} < 0.6$, set $f_{diff} = 0.6$ [S1, unofficial].
    *   If $f_{diff} \ge 0.6$, set $f_{diff} = 1.0$ [S1, unofficial].
3.  **Compute Specular Factor:** Calculate the dot product between the half-vector $H$ (where $H = \text{normalize}(L + V)$) and the normal $N$, clamped to $[0, 1]$, raised to the shininess power [S1, unofficial].
    $$ f_{spec} = \max(0, H \cdot N)^s $$
4.  **Apply Specular Cutoff:** Apply a binary step function to the specular factor using threshold $0.2$ [S1, unofficial].
    $$ f_{spec} = \begin{cases} 1.0 & \text{if } f_{spec} \ge 0.2 \\ 0.0 & \text{otherwise} \end{cases} $$
5.  **Modulate Color:** Combine the ambient (or base) color with the diffuse and specular factors [S2, unofficial]. The sources indicate the result is modulated with the object's surface color to get the final effect [S2, unofficial]. A standard implementation combines these additively or multiplicatively [G]. Given the "toon" nature, a common formulation is:
    $$ C_{final} = C_{base} \cdot (C_{ambient} + f_{diff} \cdot C_{diffuse} + f_{spec} \cdot C_{specular}) $$
    Where $C_{ambient}$, $C_{diffuse}$, and $C_{specular}$ are color components [G]. The sources do not specify the exact combination formula (additive vs multiplicative) or ambient intensity, so the implementation must assume a standard lighting model structure [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def blinn_phong_toon_shading(N, L, V, C_base, shininess):
    # Normalize inputs if not already normalized
    N = normalize(N)
    L = normalize(L)
    V = normalize(V)
    
    # 1. Compute diffuse factor
    dot_ln = max(0.0, dot(L, N))
    
    # 2. Posterize diffuse factor
    # Thresholds: A=0.1, B=0.3, C=0.6, D=1.0 [S1, unofficial]
    if dot_ln < 0.1:
        diffuse_factor = 0.0
    elif dot_ln < 0.3:
        diffuse_factor = 0.3
    elif dot_ln < 0.6:
        diffuse_factor = 0.6
    else:
        diffuse_factor = 1.0
        
    # 3. Compute specular factor
    H = normalize(L + V)
    dot_hn = max(0.0, dot(H, N))
    specular_raw = pow(dot_hn, shininess)
    
    # 4. Apply harsh cut to specular (threshold 0.2) [S1, unofficial]
    if specular_raw >= 0.2:
        specular_factor = 1.0
    else:
        specular_factor = 0.0
        
    # 5. Modulate result with surface color [S2, unofficial]
    # The sources specify modulating the result with the object's surface color [S2, unofficial].
    # Ambient/diffuse/specular color splits are not defined in the sources [G].
    final_color = C_base * (diffuse_factor + specular_factor)
    
    return final_color
```

**Edge Cases and Pitfalls:**
*   **Precision:** The discrete thresholds are sensitive to floating-point precision near the boundaries (0.1, 0.3, 0.6). Consistent comparison operators are required to avoid flickering [G].
*   **Degenerate Input:** If $L$ or $N$ are zero vectors, the dot product is 0, resulting in the lowest diffuse band [G].
*   **View Dependence:** The specular component depends on $V$, making it view-dependent [G]. The diffuse component is view-independent [G].

## Subtopics

### Edge Enhancement Shading
A variant that enhances edges by darkening pixels where the surface normal is nearly perpendicular to the view direction [S1, unofficial]. It calculates an edge value $ev = (1.0 - |V \cdot N|)^{0.3}$ and mixes the color towards black if $ev \ge 0.1$ using the formula $\text{mix}(color, \vec{0}, ((ev - 0.1) / (1.0 - 0.1))^6)$ [S1, unofficial]. The edge threshold $et$ is 0.1 [S1, unofficial]. This is chosen when rim lighting or silhouette definition is required to separate overlapping structures [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per fragment, as it involves a constant number of arithmetic operations and comparisons [G].
*   **Memory Complexity:** $O(1)$, requiring only scalar storage for intermediate factors [G].
*   **Performance:** Extremely fast due to the lack of complex texture lookups or iterative solvers [G].
*   **Strengths:** High stylization, clear feature separation, low computational cost [G].
*   **Limitations:** Loss of fine shading detail, potential for banding artifacts if thresholds are not chosen carefully, view-dependent specular highlights may shift abruptly [G].
*   **When to use:** When a cartoon-like or illustrative style is desired, or when visual clutter from smooth gradients obscures anatomical or structural features [G].
*   **When not to use:** When photorealism or subtle tonal variations are required [G].

## Background
The concept of discrete shading is used to give a stronger impression of stylization [S2, unofficial]. The specific application of toon shading to the Blinn-Phong model, including the posterization of diffuse light and the binary cutoff of specular highlights, is documented in unofficial implementations and tutorials [S1, unofficial]. The technique builds on the general principles of illumination and tone shading models in volume rendering, which decouple illumination from physical light transport to enhance visualization [G].

## Sources
[S1] fargiolas/qvrc, https://github.com/fargiolas/qvrc, fetched 2026-10-26 (unofficial)
[S2] GMS | GMS Current Topics in Computer and Robot Assisted Surgery | Expressive anatomical illustrations based on scanned patien..., https://www.egms.de/static/de/journals/curac/2006-1/curac000009.shtml, fetched 2026-10-30 (unofficial)
