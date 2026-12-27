# Partial Pre-Integration


## Overview
Partial Pre-Integration is a volume ray integration technique that improves ray integration approximation by pre-integrating part of the volume rendering integral into a 2D lookup table ($\Psi$ table) that is independent of the transfer function [S1, S2]. Unlike previous pre-integration approaches that rely on specific transfer function attributes (requiring table recomputation upon changes), this method allows interactive transfer function updates without recomputing the table, while avoiding the heavy computational overhead of direct integral calculation [S1, S2]. It provides superior accuracy compared to Average Color/Luminance approximations (eliminating artifacts like blue bleeding through yellow) and is visually indistinguishable from Linear Color/Luminance methods but an order of magnitude faster [S2].

## How it works
**Inputs and Outputs:**
*   **Input:** Scalar field samples $s(\bar{\rho})$ along a ray segment, a transfer function mapping scalar values to RGBA color $c$, and the ray segment thickness $l$ [S1, S2].
*   **Output:** Final fragment color $C_{frag}$ [S1].

**Data Structures:**
*   **2D $\Psi$ Table:** A pre-computed 2D texture or array indexed by $\gamma_b$ and $\gamma_f$ [S2].
    *   **Indices:** $\gamma_b, \gamma_f \in [0, 1)$ [S2].
    *   **Values:** $\Psi_{\gamma_b, \gamma_f}$, representing the pre-integrated transmittance contribution [S2].
    *   **Size:** Depends on resolution, not given in the sources [S2].

**Parameters:**
*   **$\gamma$ (Gamma):** A normalized optical thickness parameter defined as $\gamma \equiv \frac{\tau D}{\tau D + 1}$, where $\tau D$ is the optical thickness [S2].
*   **Optical Thickness ($\tau D$):** Recovered from $\gamma$ via $\tau D = \gamma / (1 - \gamma)$ [S2].

**Steps:**
1.  **Retrieve Colors:** For the current ray segment endpoints (scalar values $s_f$ and $s_b$), retrieve the RGBA colors $c_f, c_b$ from the transfer function [S1].
2.  **Compute $\gamma$ Indices:** Calculate the $\gamma$ values for the front and back of the segment using the thickness $l$ and the extinction coefficients $\tau_f, \tau_b$ derived from the transfer function:
    $$ \gamma_f = \frac{\tau_f l}{\tau_f l + 1} $$
    $$ \gamma_b = \frac{\tau_b l}{\tau_b l + 1} $$
    [S2].
3.  **Lookup $\Psi$:** Use $\gamma_b$ and $\gamma_f$ as indices to retrieve the value $\Psi_{\gamma_b, \gamma_f}$ from the pre-compiled 2D $\Psi$ table [S1].
4.  **Compute Final Color:** Use the retrieved $\Psi$ values, along with the colors $c_f, c_b$, to compute the final fragment color using the standard PT blend: $C_{frag} = c_f \Psi_{\gamma_f, 0} + c_b \Psi_{\gamma_b, \gamma_f}$ [S1, S2].

**Formula:**
The core function $\Psi_{\gamma_b, \gamma_f}$ is computed by integrating the transmittance over the interval $[0, 1]$, where the extinction coefficient varies linearly between boundary values $\gamma_b$ and $\gamma_f$:

$$ \Psi_{\gamma_b, \gamma_f} = \int_0^1 e^{-\int_s^1 \left( \frac{\gamma_b}{1-\gamma_b}(1-t) + \frac{\gamma_f}{1-\gamma_f}t \right) dt} ds $$

This integral represents the pre-integration of the transmittance term, assuming a linear variation of the optical thickness parameter $\gamma$ across the segment [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def partial_pre_integration_segment(s_f, s_b, l, transfer_function, psi_table):
    """
    Computes the fragment color contribution for a single ray segment.
    Args:
        s_f, s_b: Scalar values at the front and back of the ray segment.
        l: Thickness of the ray segment.
        transfer_function: Callable mapping scalar s to (color, extinction).
        psi_table: 2D lookup table indexed by (gamma_b, gamma_f).
    Returns:
        Tuple of (fragment_color, segment_transmittance).
    """
    # 1. Retrieve RGBA colors and extinction coefficients from transfer function [S1]
    c_f, tau_f = transfer_function(s_f)
    c_b, tau_b = transfer_function(s_b)
    
    # 2. Compute gamma indices [S2]
    # Handle zero extinction to avoid division by zero
    tau_f_l = tau_f * l
    tau_b_l = tau_b * l
    gamma_f = tau_f_l / (tau_f_l + 1.0) if tau_f_l > 0 else 0.0
    gamma_b = tau_b_l / (tau_b_l + 1.0) if tau_b_l > 0 else 0.0
    
    # 3. Lookup Psi values for front and back contributions [S1, S2]
    # psi_table indices are typically scaled to [0, 1] -> [0, N-1]
    w_f = psi_table.lookup(gamma_f, 0.0)
    w_b = psi_table.lookup(gamma_b, gamma_f)
    
    # 4. Compute final fragment color and transmittance [S1, S2]
    fragment_color = c_f * w_f + c_b * w_b
    segment_transmittance = w_b
    
    return fragment_color, segment_transmittance

def raycast_volume(origin, direction, step_size, volume_bounds, transfer_function, psi_table):
    """
    Full ray march using Partial Pre-Integration per segment.
    """
    # Initialize ray parameters [G]
    t = 0.0
    current_transmittance = 1.0
    accumulated_color = [0.0, 0.0, 0.0, 0.0]
    
    # Trace ray through volume bounds [G]
    while t < volume_bounds.max_dist and current_transmittance > 1e-4:
        # Sample scalar values at segment endpoints [G]
        s_f = volume_sample(origin + direction * t)
        s_b = volume_sample(origin + direction * (t + step_size))
        
        # Compute segment contribution
        seg_color, seg_T = partial_pre_integration_segment(s_f, s_b, step_size, transfer_function, psi_table)
        
        # Accumulate color and update transmittance [G]
        accumulated_color = accumulated_color + seg_color * current_transmittance
        current_transmittance *= seg_T
        
        t += step_size
        
    return accumulated_color
```

**Edge Cases and Pitfalls:**
*   **Table Construction:** The construction of the $\Psi$ table is very compute intensive and can take hours to perform [S2]. However, it is computed once and reused [S2].
*   **Precision:** The mapping from $\tau D$ to $\gamma$ handles the infinite domain of optical thickness by constraining indices to $[0, 1)$ [S2].
*   **Boundary Conditions:** The range of $\gamma$ is $[0, 1)$ [S2]. As $\tau D \to \infty$, $\gamma \to 1$, requiring the table to handle the boundary limit appropriately [S2].
*   **Zero Extinction:** When $\tau l = 0$, $\gamma$ must be explicitly set to $0.0$ to prevent division by zero and ensure correct table indexing [G].

## Subtopics

### [Hybrid Volume and Isosurface Rendering with Partial Pre-Integration](1311-hybrid-volume-and-isosurface-rendering-with-partial-pre-inte.md)
A GPU-accelerated cell projection method that combines direct volume rendering with multiple isosurfaces. It uses tetrahedral discretization and eliminates bus transfer overhead.

### [Semi-Analytical Fragment Shader Preintegration](1379-semi-analytical-fragment-shader-preintegration.md)
Improves accuracy by adaptively subdividing the ray integration interval based on local extrema of scalar and shading polynomials, using front- and back-weighted tables.

## Operating characteristics
*   **Time Complexity:** Per-fragment cost involves transfer function lookups, gamma calculations, and a 2D table lookup [S1]. It is slower than the simple average scalar method but less prone to under-sampling errors [S1]. Compared to Linear Color/Luminance methods, it is visually indistinguishable in quality but an order of magnitude faster [S2].
*   **Memory Complexity:** Requires storage for the 2D $\Psi$ table [S2]. Size depends on resolution, not given in the sources [S2].
*   **Performance:** Rendering speeds vary with the volume, classification, viewing projection, and image size [S2].
*   **Strengths:** Interactive transfer function changes without table recomputation; superior accuracy to Average Color/Luminance; applicable to any classification system including gradient shading, gradient opacity, boundary highlights, silhouettes, and multidimensional transfer functions [S1, S2].
*   **Limitations:** Slower than simple average scalar methods; table construction is computationally expensive (though one-time) [S1, S2].

## Background
The method decouples the integration table from the transfer function by using the $\gamma$ parameterization, allowing a single universal table to be used for any classification algorithm [S2]. It is used in fragment processors for volume ray integration [S2].

## Sources
[S1] GPU-Based Cell Projection for Interactive Volume Rendering, https://graphics.tudelft.nl/~marroquim/publications/pdfs/marroquim-sibgrapi2006.pdf, fetched 2026-10-27
[S2] A Fast High Accuracy Volume Renderer for Unstructured ..., https://www.kennethmoreland.com/partial-pre-integration/volvis04.pdf, fetched 2026-10-28
