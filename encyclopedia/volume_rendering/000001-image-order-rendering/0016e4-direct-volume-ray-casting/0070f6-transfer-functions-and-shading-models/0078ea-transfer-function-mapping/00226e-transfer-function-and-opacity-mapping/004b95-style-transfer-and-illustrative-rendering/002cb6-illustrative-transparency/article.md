# Illustrative Transparency

Also called: Curvature-Modulated Opacity

## Overview
Illustrative Transparency is a non-photorealistic rendering technique that modulates sample opacity to simulate the "100-percent-rule," where transparency falls off near object edges and increases with distance from them, thereby clarifying complex 3D structures [S1]. It combines uniform opacity from a transfer function with directional opacity from a style map, using curvature and gradient magnitude to control visibility [S1]. Unlike its sibling [Raycasting with Style Transfer and Contour Lines](11409-raycasting-with-style-transfer-and-contour-lines.md) which focuses on contour lines, this method specifically addresses opacity modulation for ghosted illustration [S1].

## How it works
**Inputs:**
- Scalar data value at sample point (used to lookup $\alpha_u$) [S1].
- Normal vector $\mathbf{n}$ at sample point [S1].
- View vector $\mathbf{v}$ from camera to sample point [S1].
- Gradient magnitude $|g|$ at sample point [S1].
- Contour threshold parameter $T\kappa_v$ (derived from curvature analysis) [S1].
- Directional opacity tuple $\alpha_d$ from a lit sphere map (style transfer function) [S1].

**Outputs:**
- Final sample opacity $\alpha$ [S1].

**Data Structures:**
- **Lit Sphere Map:** A 1D texture or lookup table where each entry corresponds to a normal direction and stores an $(r, g, b, \alpha)$ tuple [S1].
- **Transfer Function:** A 1D texture mapping scalar values to uniform opacity $\alpha_u$ [S1].

**Parameters:**
- $\alpha_u$: Uniform opacity from the transfer function, controlling overall opacity independent of normal direction [S1].
- $\alpha_d$: Directional opacity from the lit sphere map, varying opacity based on normal direction [S1].
- $T\kappa_v$: Contour threshold term used in the curvature measure [S1].
- Constant $0.5$: Empirically determined constant restricting maximum opacity enhancement [S1].
- Typical values: Not given in the sources.

**Algorithm:**
1. Retrieve $\alpha_u$ from the transfer function based on the scalar data value [S1].
2. If $\alpha_u = 0$, the sample is completely transparent [S1].
3. Retrieve $\alpha_d$ from the lit sphere map based on the normal direction $\mathbf{n}$ [S1].
4. If $\alpha_u = 1$, the opacity is solely determined by $\alpha_d$ [S1].
5. Compute the contour distance term: $\max(0, |\mathbf{n} \cdot \mathbf{v}| - \sqrt{T\kappa_v (2 - T\kappa_v)})$, which is zero on the contour and increases as points move away from it [S1].
6. Compute the gradient suppression term: $1 - |g|$, which ranges from zero to one and prevents enhancement in nearly homogeneous regions where noise causes rapid gradient direction variation [S1].
7. Compute the final opacity: $\alpha = \alpha_d \cdot \alpha_u \cdot (0.5 + \text{contour\_term} \cdot \text{grad\_term})$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def compute_illustrative_transparency(alpha_u, alpha_d, n, v, gradient_magnitude, T_kappa_v):
    if alpha_u == 0.0:
        return 0.0
    if alpha_u == 1.0:
        return alpha_d
    contour_threshold = (T_kappa_v * (2.0 - T_kappa_v)) ** 0.5
    contour_term = max(0.0, abs(dot(n, v)) - contour_threshold)
    grad_term = 1.0 - gradient_magnitude
    return alpha_d * alpha_u * (0.5 + contour_term * grad_term)
```

**Edge Cases and Pitfalls:**
- **Homogeneous Regions:** The term $(1 - |g|)$ prevents opacity enhancement in regions with high gradient magnitude (noise), which would otherwise cause rapid direction variation [S1].
- **Opacity Enhancement Limit:** The constant $0.5$ ensures that the opacity enhancement does not exceed a certain limit, and has proven to be effective for all test data sets [S1].

## Subtopics

### Dynamic Transparency Weighting
A simplified non-photorealistic rendering technique for ghosted illustration that dynamically determines surface transparency based on normal vectors and view direction [S2]. It uses a global transparency weight and a shading weight exponent instead of curvature and gradient magnitude [S2]. It is chosen when a simpler model is sufficient and depth-based blending already provides depth-based ghosting effects, eliminating the need for a depth normalization factor present in the original Bruckner et al. model [S2].

**Formula:**
$$ \alpha = \alpha_{model} \cdot (1 - \kappa_t) \cdot \left(1 - \frac{\hat{n} \cdot \hat{v}}{2}\right)^{\kappa_s} $$
Where:
- $\alpha_{model}$: Base opacity of the object [S2].
- $\hat{n}$: Normalized normal vector [S2].
- $\hat{v}$: Normalized view direction [S2].
- $\kappa_t$: Transparency Weight, a global parameter in screen space adjusting transparency weighting for all objects [S2].
- $\kappa_s$: Shading Weight, a global parameter in screen space adjusting the exponent for shading-based transparency weighting [S2].

**Comparison:**
Unlike Bruckner et al. [1], this model does not include a depth normalization factor because the depth-based blending model already provides depth-based ghosting effects [S2].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G]. The method involves basic arithmetic operations and texture lookups, which are generally efficient on GPU-based ray casting approaches [S1].
- **Memory Complexity:** Requires storage for the transfer function as a 1D texture and the lit sphere map as a lookup table storing $(r, g, b, \alpha)$ tuples [S1].
- **Strengths:** Provides a clearer depiction of transparent structures while enabling the viewer to see through them, simulating the 100-percent-rule [S1]. It allows for non-uniform opacity decrease, enhancing visual clarity [S1].
- **Limitations:** The effectiveness of the contour threshold term $T\kappa_v$ depends on accurate curvature estimation [S1]. The constant $0.5$ is empirically determined and has proven to be effective for all test data sets [S1].
- **When to use:** When illustrating complex 3D structures where transparency needs to fall off near edges and increase away from them [S1].
- **When not to use:** When photorealistic rendering is required, or when depth-based blending is already handling ghosting effects and a simpler model is preferred [S2].

## Background
Originated in the paper "Style Transfer Functions for Illustrative Volume Rendering" by S. Bruckner and M. E. Gröller [S1]. The technique is part of a broader framework for illustrative volume rendering that uses style transfer functions to control visual properties like color and opacity [S1]. The 100-percent-rule, which this method simulates, is a common technique in illustrations where transparency falls off close to the edges of transparent objects and increases with the distance to edges [S1]. The implementation was described for a GPU-based ray casting approach using Shader Model 3.0 [S1].

## Sources
[S1] Style Transfer Functions for Illustrative Volume Rendering, https://doi.org/10.1111/j.1467-8659.2007.01095.x, fetched 2026-10-26
[S2] Ghosted Illustration Rendering using Depth-based Blending Techniques, https://doi.org/10.15701/kcgs.2020.26.3.1, fetched 2026-10-29
