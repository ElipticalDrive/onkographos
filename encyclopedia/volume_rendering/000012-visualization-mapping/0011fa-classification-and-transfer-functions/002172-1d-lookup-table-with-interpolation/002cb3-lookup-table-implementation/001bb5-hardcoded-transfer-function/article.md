# Hardcoded Transfer Function

Also called: 1D Lookup Table with Interpolation, Fixed RGBA Array, Static 1D Lookup Table, 1D Transfer Function, 1D data-based TF, 1D data-based transfer function, 1dTF

## Overview
The Hardcoded Transfer Function (HTF) maps a single scalar input value directly to a 4-component RGBA output, serving as the foundational implementation for 1D data-based transfer functions [S2, S4]. It solves the problem of visualizing scalar volume data by assigning color and opacity based solely on intensity, without considering spatial context or gradient information [S2, S4]. Unlike sibling methods such as [2D Transfer Function Volume Rendering](1295-2d-transfer-function-volume-rendering.md) or [Oblivious Lookup Tables](15706-oblivious-lookup-tables.md), the HTF cannot distinguish between samples that share the same scalar value but differ in other attributes (e.g., boundaries vs. homogeneous regions) [S2, S4]. It is distinguished by its minimal computational overhead and lack of user interaction requirements compared to parametric or widget-based TFs [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar value $x$ from the volume dataset, typically within a domain $[x_{min}, x_{max}]$.
*   **Output:** A 4-component vector $(R, G, B, \alpha)$ where components are in $[0, 1]$ [S4].

**Data Structures:**
The transfer function is stored as a static 1D array of 4-component vectors.
*   **Layout:** Interleaved RGBA values. For an array of size $N$, the memory layout is $R_0, G_0, B_0, \alpha_0, R_1, G_1, B_1, \alpha_1, \dots$ [S1, unofficial].
*   **Resolution:** $N$ is typically a power of two (e.g., 256, 1024) to support hardware texture sampling and address modes [S1, unofficial]. While software implementations do not strictly require this, hardware-accelerated pipelines enforce it [S1, G, unofficial].
*   **Precision:** Components are typically floating-point values in $[0, 1]$ or 8-bit integers in $[0, 255]$ [S1, unofficial]. Some hardware implementations use 36-bit entries (8-bit RGB repeating-fraction + 12-bit alpha repeating-fraction) [S3, unofficial].

**Algorithm:**
The method consists of two phases: Initialization (CPU/GPU upload) and Sampling (GPU execution).

1.  **Initialization:**
    *   Define the scalar domain $[x_{min}, x_{max}]$ [S5, unofficial].
    *   Populate a host-side array `table` of size $N$ with hardcoded RGBA values [S1, unofficial].
    *   Allocate device memory for a raw array `m_device_table` of size $N \times 4$ floats [S5, unofficial].
    *   Copy `table` to `m_device_table` [S5, unofficial].
    *   Allocate a 1D CUDA array `m_array` with width $N$ and height 1, using a channel format descriptor for `float4` [S5, unofficial].
    *   Copy `table` to `m_array` with pitch $N \times 4$ floats [S5, unofficial].
    *   Create a texture object `m_tex` from `m_array` with the following settings:
        *   `resType`: `cudaResourceTypeArray`
        *   `normalizedCoords`: `1` (enable normalized coordinate sampling)
        *   `filterMode`: `cudaFilterModeLinear` (enable linear interpolation)
        *   `addressMode[0]`: `cudaAddressModeClamp` (clamp out-of-bounds coordinates)
        *   `readMode`: `cudaReadModeElementType` [S5, unofficial].

2.  **Sampling (Per Sample Point):**
    Given a scalar value $x$:
    *   **Normalization:** Compute the normalized coordinate $u$:
        $$ u = \frac{x - x_{min}}{x_{max} - x_{min}} $$
        Values outside $[0, 1]$ are clamped to $[0, 1]$ to prevent out-of-bounds access [G, S5, unofficial].
    *   **Lookup:**
        *   *Linear Interpolation (Texture):* Sample the texture object:
            $$ \text{result} = \text{tex1D}<float4>(m\_tex, u) $$
            This performs hardware-accelerated linear interpolation between adjacent entries [S5, unofficial].
        *   *Nearest-Neighbor (Direct Array):* Compute integer index:
            $$ idx = \min(\max(0, \lfloor u \cdot (N - 1) \rfloor), N - 1) $$
            Return `m_device_table[idx]` [S5, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def init_hardcoded_tf(x_min, x_max, table_data):
    """
    table_data: List of (r, g, b, a) tuples, length N (power of 2).
    """
    N = len(table_data)
    # 1. Allocate and copy raw device table for direct lookup
    m_device_table = [None] * (N * 4)
    for i in range(N):
        m_device_table[i*4:(i+1)*4] = list(table_data[i])
    # 2. Allocate and copy CUDA array for texture sampling
    m_array = [None] * (N * 4)
    for i in range(N):
        m_array[i*4:(i+1)*4] = list(table_data[i])
    # 3. Create texture object with sampling parameters
    m_tex = {
        'resType': 'array',
        'array': m_array,
        'normalizedCoords': True,
        'filterMode': 'linear',
        'addressMode': 'clamp',
        'readMode': 'element_type'
    }
    return {
        'm_domain': (x_min, x_max),
        'm_count': N,
        'm_device_table': m_device_table,
        'm_tex': m_tex
    }

def sample_hardcoded_tf(tf, x):
    """
    Sample the transfer function for scalar value x.
    Returns (r, g, b, a).
    """
    x_min, x_max = tf['m_domain']
    N = tf['m_count']
    # Normalize scalar value to [0, 1]
    u = (x - x_min) / (x_max - x_min)
    # Clamp to [0, 1] if address mode is clamp
    u = max(0.0, min(1.0, u))
    # Linear interpolation via texture
    idx_float = u * (N - 1)
    idx_low = int(idx_float)
    idx_high = min(idx_low + 1, N - 1)
    t = idx_float - idx_low
    rgba_low = tf['m_device_table'][idx_low*4:(idx_low+1)*4]
    rgba_high = tf['m_device_table'][idx_high*4:(idx_high+1)*4]
    rgba = [rgba_low[i] + t * (rgba_high[i] - rgba_low[i]) for i in range(4)]
    return rgba
```

**Parameters:**
*   $x_{min}, x_{max}$: The scalar range mapped to $[0, 1]$. Typical values depend on the dataset (e.g., Hounsfield units for CT) [S5, unofficial].
*   $N$: Table resolution. Typical values: 256, 1024, 4096 [S1, S3, unofficial].
*   *Note:* Some variants use parametric formulas instead of static arrays (see Subtopics).

**Edge Cases and Pitfalls:**
*   **Identical Values:** The HTF maps identical scalar values to identical RGBA outputs, regardless of their spatial context or gradient [S2, S4].
*   **Precision:** Hardware texture sampling may introduce interpolation artifacts if $N$ is too small [S1, unofficial].
*   **Out-of-Bounds:** Values outside $[x_{min}, x_{max}]$ are clamped to $[0, 1]$ by the texture address mode when `cudaAddressModeClamp` is used; otherwise, out-of-bounds access occurs without a defined fallback [G, S5, unofficial].
*   **Opacity Correction:** In some hardware pipelines (e.g., VolumePro), opacities are automatically corrected in software to adjust for non-unit sample spacing [S3, unofficial].

## Subtopics

### [2D Transfer Function Volume Rendering](1295-2d-transfer-function-volume-rendering.md)
Extends the 1D approach by mapping both scalar value $f$ and gradient magnitude $|\nabla f|$ to RGBA. It solves the ambiguity of 1D TFs where different materials share similar intensities. Choose this when boundary detection or tissue differentiation is critical. See [2D Transfer Function Volume Rendering](1295-2d-transfer-function-volume-rendering.md).

### [Exponential Color Transfer Function](2666-exponential-color-transfer-function.md)
A parametric hardcoded TF that computes color via linear interpolation between low/high colors and opacity via exponential decay: $\alpha = (\exp(k_i \cdot I) - 1) / (\exp(k_i) - 1)$. It avoids lookup tables entirely, computing RGBA directly from intensity $I$ and gradient. Choose for simple, real-time CT-like visualizations with minimal memory footprint. See [Exponential Color Transfer Function](2666-exponential-color-transfer-function.md).

### [Tent Alpha Transfer Function](3031-tent-alpha-transfer-function.md)
Generates a static 1D RGBA texture using a tent-shaped alpha curve centered on a user-defined peak, with gamma corrections for fluorescence microscopy. It provides a parametric opacity profile without manual LUT editing. Choose for microscopy data with a dominant intensity peak. See [Tent Alpha Transfer Function](3031-tent-alpha-transfer-function.md).

### Fire Color Palette
A piecewise linear color mapping for values in $[0, 1]$ to a gradient: gray $\to$ dark gray $\to$ red $\to$ orange $\to$ yellow.
*   **Steps:**
    1.  Clamp input $d \in [0.0, 1.0]$.
    2.  If $d < 0.25$: $c = \text{lerp}(\text{gray}, \text{darkgray}, d \cdot 4.0)$.
    3.  If $0.25 \le d < 0.5$: $c = \text{lerp}(\text{darkgray}, \text{red}, d \cdot 4.0 - 1.0)$.
    4.  If $0.5 \le d < 0.75$: $c = \text{lerp}(\text{red}, \text{orange}, d \cdot 4.0 - 2.0)$.
    5.  If $d \ge 0.75$: $c = \text{lerp}(\text{orange}, \text{yellow}, d \cdot 4.0 - 3.0)$.
*   **Colors:** Gray $(0.4, 0.4, 0.4)$, Dark Gray $(0.2, 0.2, 0.2)$, Red $(1.0, 0.0, 0.0)$, Orange $(1.0, 0.6, 0.0)$, Yellow $(1.7, 1.3, 1.0)$.
*   **Note:** Yellow components exceed 1.0, requiring HDR handling or clamping. See [Fire Color Palette](1295-2d-transfer-function-volume-rendering.md) (no separate article exists; this is a variant of hardcoded TF).

## Operating characteristics
*   **Time Complexity:** Constant time per sample for table lookup or interpolation, as the mapping depends only on the scalar value [G].
*   **Memory Complexity:** $O(N)$ for the LUT, where $N$ is the table size (typically 256–4096 entries) [S1, S3, unofficial]. This is the lowest memory footprint among TF types [S2].
*   **Performance:** Requires the lowest amount of computation power and memory among transfer function types [S2]. Suitable for real-time rendering on low-end hardware [S2].
*   **Strengths:** Minimal user interaction, high safety against misinterpretation errors, low computational cost [S2].
*   **Limitations:** Cannot distinguish features with identical scalar values but different contexts (e.g., boundaries vs. interiors) [S2, S4]. Not suitable for multi-channel data without extension [S4].
*   **When to Use:** Simple scalar visualization, real-time applications with limited resources, or as a baseline [S2].
*   **When Not to Use:** When boundary detection, texture differentiation, or multi-dimensional data analysis is required [S2, S4].

## Background
The 1D data-based transfer function (1dTF) is the earliest and most fundamental type of transfer function in volume rendering [S2]. It was formalized in early volume rendering literature as a direct mapping from intensity to RGBA [S4]. The "Hardcoded" implementation refers to the static storage of this mapping in a lookup table or array, as opposed to parametric functions or interactive widgets [S1, S5, unofficial]. It serves as a reference point for more complex TFs like gradient-based 2D TFs [S2].

## Sources
[S1] extrovert7986/Scientific-visualization-Ray-casting-volume-rendering, https://github.com/extrovert7986/Scientific-visualization-Ray-casting-volume-rendering, fetched 2026-10-26 (unofficial)
[S2] A Survey of Transfer Functions Suitable for Volume Rendering, https://doi.org/10.2312/vg/vg10/077-083, fetched 2026-10-26
[S3] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S4] PDF Dimensionality reduction on multi-dimensional transfer functions for ..., https://cseweb.ucsd.edu/~hskim/files/IVS_ivs20106.pdf, fetched 2026-10-27
[S5] Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, https://github.com/Loveof1ife7/cuVRender-A-CUDA-Accelerated-Volume-Rendering-Engine, fetched 2026-10-27 (unofficial)
[S6] GPU-accelerated single-pass volumetric raycasting in Qt ..., https://martinopilia.com/posts/2018/09/17/volume-raycasting.html, fetched 2026-10-27 (unofficial)
[S7] OmerNYU/Kaboom_Diffusion, https://github.com/OmerNYU/Kaboom_Diffusion, fetched 2026-10-26 (unofficial)
