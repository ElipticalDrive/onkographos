# Pre-integrated Volume Rendering

Also called: PIVR

## Overview
Pre-integrated Volume Rendering (PIVR) is a technique that accelerates direct volume rendering by pre-computing the volume rendering integral for ray segments and storing the results in a lookup table (LUT) or using closed-form approximations for fast retrieval [S1, S4, S12, unofficial]. It solves the problem of aliasing and performance loss caused by high-frequency, non-linear transfer functions when using standard point-sampling methods [S1, unofficial][S6][S11, unofficial]. Unlike standard ray casting which evaluates the integral on-the-fly per sample, PIVR decouples the integration of the transfer function contribution from the sampling process, allowing the sampling to focus only on volume reconstruction [S12, unofficial]. It sets itself apart from its siblings, such as [Pre-integration of Transfer Function Contribution](12225-pre-integration-of-transfer-function-contribution.md), by specifically addressing the general case of arbitrary scalar fields and segment lengths through analytical integration of the transfer function over linearly interpolated segments [S1, S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A scalar volume dataset $V$, a transfer function defining extinction density $\tau(s)$ and color density $\tilde{c}(s)$ as functions of scalar value $s$, and a viewing ray.
*   **Outputs:** Accumulated color $\tilde{C}_{acc}$ and opacity $\alpha_{acc}$ for the final pixel.

**Data Structures:**
1.  **1D Integral Table:** A table storing cumulative integrals of the transfer function.
    *   **Size:** 256 entries (assuming 8-bit scalar values $s \in [0, 255]$) [S4, unofficial].
    *   **Layout:** Each entry contains four 32-bit floating-point numbers: accumulated color components $(\tilde{R}_A, \tilde{G}_A, \tilde{B}_A)$ and accumulated opacity $(T_A)$ [S4, unofficial].
    *   **Total Size:** $256 \times 16$ bytes = 4 Kbytes [S4, unofficial].
    *   **Memory:** Contiguous in memory [S4, unofficial].
    *   *Note:* Some implementations use a 2D or 3D texture indexed by scalar values and segment length/distance [S5, S8, S12, unofficial]. The 1D table approach is optimized for CPU cache efficiency [S4, unofficial].

**Pre-computation:**
The cumulative integral functions are computed once from the user-supplied transfer functions:
$$ T(s) = \int_0^s \tau(s') ds' $$
$$ K(s) = \int_0^s \tilde{c}(s') ds' $$
where $\tau(s)$ is the extinction density and $\tilde{c}(s)$ is the color density [S4, S12, unofficial]. These values are stored in the 1D table [S4, unofficial].

**Rendering Steps:**
1.  **Sampling:** Sample the scalar field along the viewing ray [S1, unofficial].
2.  **Interpolation:** Interpolate voxel values $v_0$ and $v_1$ at the beginning and end of the current ray segment [S2, unofficial]. Let these scalar values be $s_{prev}$ and $s_{current}$ [S4, unofficial].
3.  **Ordering:** Determine $s_{max} = \max(s_{prev}, s_{current})$ and $s_{min} = \min(s_{prev}, s_{current})$ [S4, unofficial]. This ordering ensures positive denominators and simplifies thresholding logic [S4, unofficial].
4.  **Distance:** Determine the distance $d$ between the two sample points [S4, unofficial]. Typically assumed constant for all rays in a frame for optimization [S4, unofficial].
5.  **Lookup:** Retrieve $T(s_{max}), K(s_{max})$ and $T(s_{min}), K(s_{min})$ from the pre-computed table [S4, unofficial].
6.  **Compositing:** Compute the segment's opacity $\alpha$ and emitted light intensity $\tilde{C}$ using the analytical approximations [S4, unofficial]:
    $$ \alpha(s_f, s_b, d) \approx 1 - \exp\left( \frac{d}{s_b - s_f} \cdot (T(s_f) - T(s_b)) \right) $$
    $$ \tilde{C}(s_f, s_b, d) \approx \frac{d}{s_b - s_f} \cdot (K(s_b) - K(s_f)) $$
    where $s_f$ and $s_b$ correspond to the front and back scalar values of the segment (mapped to $s_{max}$ and $s_{min}$ appropriately) [S4, unofficial].
    *   *Note:* The formula for $\tilde{C}$ assumes simplified color emission without self-attenuation within the segment [S4, S12, unofficial]. The opacity formula accounts for attenuation [S4, unofficial].
7.  **Accumulation:** Composite the segment's $\alpha$ and $\tilde{C}$ into the accumulated color and opacity using front-to-back compositing [S12, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pre-computation (done once or when TF changes)
def precompute_transfer_function(tf_extinction, tf_color, num_bins=256):
    """
    Computes cumulative integrals T(s) and K(s) for scalar values s in [0, num_bins-1].
    tf_extinction(s) returns extinction density tau(s).
    tf_color(s) returns color density c(s) as a vector (R, G, B).
    """
    table_size = num_bins
    # Table entries: [R_A, G_A, B_A, T_A]
    table = [[0.0, 0.0, 0.0, 0.0] for _ in range(table_size)]
    
    acc_R = 0.0
    acc_G = 0.0
    acc_B = 0.0
    acc_T = 0.0
    
    for s in range(table_size):
        # Accumulate integrals
        # Assuming unit step for discrete integration approximation
        tau = tf_extinction(s)
        c = tf_color(s)
        
        acc_T += tau
        acc_R += c[0] * tau
        acc_G += c[1] * tau
        acc_B += c[2] * tau
        
        table[s] = [acc_R, acc_G, acc_B, acc_T]
        
    return table

def render_segment(s_prev, s_curr, d, table):
    """
    Computes opacity and color contribution for a segment.
    s_prev, s_curr: scalar values at segment endpoints.
    d: distance between endpoints.
    table: pre-computed 1D integral table.
    """
    # 1. Order values
    s_max = max(s_prev, s_curr)
    s_min = min(s_prev, s_curr)
    
    # 2. Handle degenerate case where s_max == s_min
    if s_max == s_min:
        return 0.0, [0.0, 0.0, 0.0]
        
    # 3. Lookup table values
    # Indices are typically quantized scalar values
    idx_max = int(round(s_max))
    idx_min = int(round(s_min))
    
    # Clamp indices to table bounds
    idx_max = max(0, min(idx_max, len(table) - 1))
    idx_min = max(0, min(idx_min, len(table) - 1))
    
    val_max = table[idx_max] # [R_A, G_A, B_A, T_A]
    val_min = table[idx_min]
    
    # 4. Compute differences
    delta_T = val_max[3] - val_min[3]
    delta_K_R = val_max[0] - val_min[0]
    delta_K_G = val_max[1] - val_min[1]
    delta_K_B = val_max[2] - val_min[2]
    
    # 5. Compute denominator factor
    diff = s_max - s_min
    inv_diff = 1.0 / diff
    
    # 6. Compute Opacity
    # alpha = 1 - exp( - (d / diff) * (T_max - T_min) )
    # Note: T(s) in the formula is the cumulative integral of tau.
    # In the table, T_A is the accumulated sum.
    # The term (T(s_f) - T(s_b)) in the source formula corresponds to delta_T.
    exponent_arg = (d * inv_diff) * delta_T
    
    # Approximate 1 - exp(-x)
    # Source [S4, unofficial] suggests a 4-segment linear approximation for 1 - exp(-x)
    # For implementation simplicity, we use standard exp if precision allows, 
    # or the 4-segment approx if strictly following CPU-optimized source.
    # Here we use standard math for clarity, noting the approximation exists.
    alpha = 1.0 - math.exp(-exponent_arg)
    
    # 7. Compute Color
    # C_tilde = (d / diff) * (K(s_b) - K(s_f))
    # Note: The source formula uses K(s_b) - K(s_f). 
    # Since s_b and s_f are just endpoints, and K is cumulative,
    # the difference K(s_max) - K(s_min) gives the integral over the segment.
    # The factor d/diff scales the integral to the actual segment length d.
    color_R = d * inv_diff * delta_K_R
    color_G = d * inv_diff * delta_K_G
    color_B = d * inv_diff * delta_K_B
    
    return alpha, [color_R, color_G, color_B]

def render_ray(ray_samples, table):
    """
    ray_samples: list of (scalar_value, distance_to_next) tuples.
    """
    acc_alpha = 0.0
    acc_color = [0.0, 0.0, 0.0]
    
    for i in range(len(ray_samples) - 1):
        s_prev, d = ray_samples[i]
        s_curr, _ = ray_samples[i+1]
        
        # Skip if both below threshold (optimization)
        # Thresholding logic: if s_max < threshold, skip [S4, unofficial]
        
        alpha, color = render_segment(s_prev, s_curr, d, table)
        
        # Front-to-back compositing
        # C_new = C_old + (1 - alpha_old) * color_new
        # alpha_new = alpha_old + (1 - alpha_old) * alpha_new
        weight = 1.0 - acc_alpha
        acc_color[0] += weight * color[0]
        acc_color[1] += weight * color[1]
        acc_color[2] += weight * color[2]
        acc_alpha += weight * alpha
        
        if acc_alpha >= 1.0:
            break
            
    return acc_color, acc_alpha
```

**Parameters:**
*   **Raypoint distance $d$:** Assumed constant for all rays during a frame for optimization [S4, unofficial]. Typical values tested: 0.45 and 0.9 grid units [S4, unofficial].
*   **Linear Approximation Parameters ($m_i, b_i$):** If using the 4-segment linear approximation for $1 - \exp(-x)$, these are pre-computed via brute-force to minimize error for $x \geq 0$ [S4, unofficial]. Specific numerical values are not provided in the sources [S4, unofficial].
*   **Threshold:** A user-supplied threshold for empty-space skipping [S4, unofficial].

**Edge Cases and Pitfalls:**
*   **Thresholding/Skipping:** Raypoints below a threshold should not be simply discarded if the previous point was above the threshold, as linear interpolation might exceed the threshold within the interval [S4, unofficial]. However, if $s_{max}$ is below the threshold, the entire interval is below the threshold (assuming clamped transfer functions) and can be safely skipped [S4, unofficial].
*   **Simplified Alpha Loss:** Using a simplified linear opacity formula instead of the exponential approximation results in a visible loss in contrast [S4, unofficial].
*   **Discretization Artifacts:** The method assumes a linear progression of scalar values between slices, which can introduce artifacts [S8, unofficial].
*   **Multi-channel Scenes:** This method is not applicable to multi-channel scenes or those using `color_by`/`absorb_by` parameters; it requires a single field channel where color and opacity are derived from one colormap [S7, unofficial].
*   **High-Dimensional TFs:** Pre-integration is not applicable without restrictions to transfer functions of dimension greater than one due to the large memory and processing time required to build tables with at least four dimensions (for 2D TFs) [S12, unofficial].

## Subtopics

### [Adaptive Pre-integration](8075-adaptive-pre-integration.md)
Adaptive Pre-integration is a technique applied to texture slicing that pre-computes optimal step sizes for each ray based on pre-integrated emission, opacity, and second-order gradients to guarantee error bounds on ray integration. It is an adaptive approach that overcomes pre-integration artifacts by using an adaptive sampling rate based on the actual information stored in the volume and the transfer function used. It builds on [Pre-integrated Volume Rendering](5327-pre-integrated-volume-rendering.md) by dynamically adjusting the discretization of the pre-integration integral rather than using a fixed slab thickness.

### [Direct Volume Rendering with Pre-integration](8968-direct-volume-rendering-with-pre-integration.md)
Direct Volume Rendering with Pre-integration renders adapted tetrahedral meshes using direct volume rendering, accelerated by pre-integration computed in shaders. It solves the performance bottleneck of evaluating the volume rendering integral per ray segment by precomputing all possible results from the integral and storing them in a lookup table. Unlike standard ray casting which evaluates the integral on-the-fly, this method extracts entry/exit scalar values and thickness to index a pre-computed table, enabling real-time rendering of unstructured volumetric data. It sets itself apart from its parent [Pre-integrated Volume Rendering](5327-pre-integrated-volume-rendering.md) by specifically extending the technique to unstructured tetrahedral meshes rather than regular grids, and from [Adaptive Pre-integration](8075-adaptive-pre-integration.md) by using a fixed pre-integration table indexed by scalar values and thickness rather than adaptive subdivision.

## Operating characteristics
*   **Time Complexity:** The rendering step is dominated by SIMD arithmetic operations (MULPS, ADDPS, SUBPS, MINPS, RCPPS) with latencies of 4-6 cycles per segment [S4, unofficial]. The pre-computation is done once or when the transfer function changes [S4, unofficial].
*   **Memory Complexity:** The 1D table approach uses 4 Kbytes, fitting in L1 cache, resulting in high hit ratios and avoiding cache misses associated with larger 2D tables (e.g., 512 Kbytes) [S4, unofficial].
*   **Measured Performance:** On a Pentium-4 2GHz, pre-integrated rendering (d=0.45) achieved 0.158s per frame (6.33 fps) compared to 0.295s for standard classification with ESS [S4, unofficial]. Performance of 4 fps for a 256x256 viewport was achieved on a 200 MHz CPU with an nVidia GeForce3 [S1, unofficial].
*   **Scaling:** Significantly reduces the required number of samples by approximately 50% [S5, unofficial]. Allows for comparable image quality with doubled raypoint distance [S4, unofficial].
*   **Strengths:** Reduces aliasing artifacts from high-frequency transfer functions [S4, unofficial][S6]. Ensures sharp transfer-function features are never missed between samples, resulting in smoother images at coarse step sizes [S7, unofficial]. High image quality for low-resolution volume data and non-linear transfer functions [S11, unofficial].
*   **Limitations:** Not applicable to multi-channel scenes or high-dimensional transfer functions [S7, S12, unofficial]. Discretization artifacts may occur due to linear assumption [S8, unofficial]. Construction of the color lookup table can be time-consuming [S6]. Simplified alpha approximation may cause contrast loss [S4, unofficial].

## Background
Pre-integrated Volume Rendering was introduced by Klaus Engel and colleagues in 2001 [S5, unofficial]. It was later combined with volumetric clipping and advanced lighting effects by Röttger et al. in 2003 [S1, unofficial]. The method was implemented in the UltraVis software system [S4, unofficial]. It addresses the limitations of standard texture-based slicing and point sampling, which suffer from aliasing when transfer functions have high frequencies [S1, S11, unofficial].

## Sources
[S1] Interactive volume ray tracing, https://doi.org/10.22028/d291-25931, fetched 2026-10-26 (unofficial)
[S2] Common Artifacts in Volume Rendering, https://doi.org/10.48550/arxiv.2109.13704, fetched 2026-10-26 (unofficial)
[S3] Real Time Rendering of Deformable and Semi-Transparent Objects by Volume Rendering, https://openalex.org/W2286863887, fetched 2026-10-26 (abstract only, unofficial)
[S4] Using pre-integrated Transfer Functions in an Interactive Software System for Volume, https://doi.org/10.2312/egs.20021047, fetched 2026-10-26 (unofficial)
[S5] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
[S6] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S7] feat(immersive): pre-integrated transfer function (single-field render_scene), https://github.com/ManuelBehrendt/Mera.jl/pull/269, fetched 2026-10-27 (unofficial)
[S8] PDF A Survey of GPU-Based Volume Rendering of Unstructured Grids, https://www.sci.utah.edu/~stevec/papers/gputet_survey.pdf, fetched 2026-10-27 (unofficial)
[S9] Qwen version of Ct Volume Rendering, https://www.flyriver.com/q/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S10] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
[S11] High-Quality Pre-Integrated Volume Rendering Using ... - ResearchGate, https://www.researchgate.net/publication/2878658_High-Quality_Pre-Integrated_Volume_Rendering_Using_Hardware-Accelerated_Pixel_Shading, fetched 2026-11-03 (unofficial)
[S12] Especificação de funções de transferência unidimensionais e multidimensionais para visualização volumétrica direta, http://hdl.handle.net/10183/12077, fetched 2026-10-30 (unofficial)
