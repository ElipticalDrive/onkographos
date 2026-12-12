# Illustrative Transparency

Also called: Curvature-Modulated Opacity

## Overview
Illustrative Transparency is a method for modulating sample opacity in volume rendering to enhance the clarity of complex 3D structures by simulating the "100-percent-rule" [S1]. It combines uniform opacity from a transfer function with directional opacity from a style map, further modulated by surface curvature and gradient magnitude to increase transparency near edges [S1]. It differs from standard opacity mapping by explicitly incorporating geometric cues (normal-view alignment and gradient magnitude) to create ghosting effects, and from pure contour line generation by modulating the alpha value itself rather than just coloring edges [S1, 11409-raycasting-with-style-transfer-and-contour-lines.md].

## How it works
**Inputs and Outputs:**
*   **Inputs:**
    *   $\alpha_u$: Uniform opacity value from the transfer function [S1].
    *   $\alpha_d$: Directional opacity tuple $(r, g, b, \alpha)$ retrieved from a lit sphere map (style map) based on the surface normal [S1].
    *   $\mathbf{n}$: Normalized surface normal vector at the sample point [S1].
    *   $\mathbf{v}$: Normalized view direction vector [S1].
    *   $g$: Gradient magnitude at the sample point [S1].
    *   $T\kappa_v$: Contour threshold parameter [S1].
*   **Outputs:**
    *   $\alpha$: Final sample opacity [S1].

**Data Structures:**
*   **Lit Sphere Map:** A 2D texture storing $(r, g, b, \alpha)$ tuples. Indexed by 2D coordinates $\mathbf{uv}$ derived from the normal $\mathbf{n}$ and view $\mathbf{v}$ via Litsphere Mapping (see [Style Transfer and Illustrative Rendering](13031-style-transfer-and-illustrative-rendering.md)) [S1, G].

**Algorithm:**
1.  **Check Uniform Opacity:**
    *   If $\alpha_u = 0$, set $\alpha = 0$ and terminate [S1].
    *   If $\alpha_u = 1$, the opacity is solely determined by $\alpha_d$ and the geometric modulation (see step 2) [S1].
2.  **Compute Contour Term:**
    Calculate the term representing distance from the contour:
    $$ \text{contour\_term} = \max(0, |\mathbf{n} \cdot \mathbf{v}| - \sqrt{T\kappa_v (2 - T\kappa_v)}) $$
    This term is zero when the sample is on the contour (where $|\mathbf{n} \cdot \mathbf{v}| \approx \sqrt{T\kappa_v (2 - T\kappa_v)}$) and increases as points move away from the contour [S1].
3.  **Compute Gradient Weight:**
    Calculate the gradient magnitude weight:
    $$ \text{grad\_weight} = 1 - |g| $$
    This ranges from 0 to 1. It prevents opacity enhancement in nearly homogeneous regions where noise causes rapid normal direction variation [S1].
4.  **Calculate Final Opacity:**
    Combine the components:
    $$ \alpha = \alpha_d \cdot \alpha_u \cdot \frac{0.5 + \text{contour\_term} \cdot \text{grad\_weight}}{1} $$
    The constant $0.5$ restricts the maximum opacity enhancement [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_illustrative_transparency(alpha_u, alpha_d, n, v, g, T_kappa_v):
    """
    Computes illustrative transparency opacity.
    
    Args:
        alpha_u (float): Uniform opacity from transfer function.
        alpha_d (float): Directional opacity from lit sphere map.
        n (vec3): Normalized surface normal.
        v (vec3): Normalized view direction.
        g (float): Gradient magnitude.
        T_kappa_v (float): Contour threshold parameter.
        
    Returns:
        float: Final opacity alpha.
    """
    # Edge case: completely transparent if uniform opacity is zero
    if alpha_u == 0.0:
        return 0.0
    
    # Compute the dot product term
    dot_nv = abs(dot(n, v))
    
    # Compute the contour threshold term
    # sqrt(T_kappa_v * (2 - T_kappa_v))
    threshold = sqrt(T_kappa_v * (2.0 - T_kappa_v))
    
    # Compute contour term: zero on contour, increases away from it
    contour_term = max(0.0, dot_nv - threshold)
    
    # Compute gradient weight: prevents enhancement in homogeneous/noisy regions
    grad_weight = 1.0 - abs(g)
    
    # Combine components
    # 0.5 is an empirically determined constant restricting max enhancement
    numerator = 0.5 + (contour_term * grad_weight)
    
    alpha = alpha_d * alpha_u * numerator
    
    return alpha
```

**Parameters:**
*   $T\kappa_v$: Contour threshold. Determines the width of the contour region where opacity is modulated [S1].
*   $0.5$: Constant restricting maximum opacity enhancement. Empirically determined to be effective for test datasets [S1].

**Edge Cases and Pitfalls:**
*   **Homogeneous Regions:** If the gradient magnitude $g$ is high due to noise in a homogeneous region, the term $(1 - |g|)$ becomes small, preventing unwanted opacity enhancement [S1].
*   **Uniform Opacity Zero:** If $\alpha_u = 0$, the sample is completely transparent regardless of other factors [S1].
*   **Uniform Opacity One:** If $\alpha_u = 1$, the base opacity is fully modulated by the directional and geometric terms [S1].

## Subtopics

### Dynamic Transparency Weighting
A simplified model of Bruckner et al. [1] for ghosted illustration, dynamically determining surface transparency based on normal vectors and view direction [S2]. It uses the formula $\alpha = \alpha_{model} \cdot (1 - \kappa_t) \cdot (1 - \frac{\hat{n} \cdot \hat{v}}{2})^{\kappa_s}$ [S2]. Here, $\alpha_{model}$ is the base opacity, $\hat{n}$ is the normalized normal, $\hat{v}$ is the normalized view direction, $\kappa_t$ is the global transparency weight, and $\kappa_s$ is the shading weight exponent [S2]. Unlike Bruckner et al., this model omits the depth normalization factor because the depth-based blending model already provides depth-based ghosting effects [S2].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per sample, involving basic arithmetic operations and a texture lookup for $\alpha_d$ [S1].
*   **Memory Complexity:** Requires storage for the lit sphere map (style map) and the gradient magnitude at each sample point [S1].
*   **Strengths:** Enhances clarity of transparent structures by simulating the 100-percent-rule; allows independent control of style (via $\alpha_d$) and overall density (via $\alpha_u$) [S1].
*   **Limitations:** Requires computation of surface normals and gradient magnitudes, which can be expensive in volume ray casting [S1]. The empirical constant $0.5$ may not be optimal for all datasets [S1].
*   **When to use:** When illustrative clarity and ghosting effects are desired for transparent structures [S1].
*   **When not to use:** When photorealistic rendering is required without stylistic modulation [S1].

## Background
The method was introduced by S. Bruckner and M. E. Gröller in their 2007 paper "Style Transfer Functions for Illustrative Volume Rendering" [S1]. It builds upon the concept of style transfer functions, where opacity is controlled not just by data values but by geometric properties like surface normals [S1]. The approach adheres to the "100-percent-rule" from illustration, where transparency falls off near edges to improve visibility of internal structures [S1].

## Sources
[S1] Style Transfer Functions for Illustrative Volume Rendering, https://doi.org/10.1111/j.1467-8659.2007.01095.x, fetched 2026-10-26
[S2] Ghosted Illustration Rendering using Depth-based Blending Techniques, https://doi.org/10.15701/kcgs.2020.26.3.1, fetched 2026-10-29
