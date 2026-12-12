# Dual-Lobe Henyey-Greenstein Phase Function

Also called: Double Henyey-Greenstein Phase Function, Dual Phase Function, Dual-Lobe Henyey-Greenstein Scattering, Dual-lobe HG, Dual-lobe angular phase function, MHG phase function, Multi-Henyey-Greenstein Phase Function, forward/backward lobe scattering

## Overview
The Dual-Lobe Henyey-Greenstein (DLHG) phase function is a composite scattering model that linearly combines two Henyey-Greenstein (HG) lobes—one with a positive asymmetry parameter for forward scattering and one with a negative or reduced asymmetry parameter for backward scattering [S1, S3, S5, unofficial]. It is used for solid and liquid materials (jade, milk, wax, pulp) and human skin, which adopt a bimodal phase function [S1, unofficial], and in volumetric fog and clouds [S2, S3, unofficial]. It preserves directional shafts while adding natural fill lighting [S2, S3, unofficial]. The model is noted as not scientifically correct but used for visual aesthetics [S5, unofficial]. It is a specific instance of the [Multiple Octaves Phase Function](4939-multiple-octaves-phase-function.md) with exactly two lobes, distinct from the general [Weighted Sum of Phase Functions](6650-weighted-sum-of-phase-functions.md) by its fixed reliance on the HG functional form for both components [S1, S3, unofficial].

## How it works
### Inputs and Outputs
**Inputs:**
- $\theta$: The scattering angle between the incident light direction and the outgoing view direction.
- $g_{\text{forward}}$: The asymmetry parameter for the forward lobe ($0 \le g_{\text{forward}} < 1$).
- $g_{\text{backward}}$: The asymmetry parameter for the backward lobe ($-1 < g_{\text{backward}} \le 0$).
- $w$: The blend weight for the forward lobe ($0 \le w \le 1$).

**Output:**
- $P(\theta)$: The normalized phase function value for the given scattering angle.

### Data Structures
No complex data structures are required. The method operates on scalar values [G].

### Formulas
The base Henyey-Greenstein phase function is defined as [S3, unofficial]:

$$
p_{\text{HG}}(\theta, g) = \frac{1}{4\pi} \frac{1 - g^2}{(1 + g^2 - 2g \cos\theta)^{3/2}}
$$

The Dual-Lobe phase function is the weighted sum of two such functions [S1, S3, unofficial]:

$$
P(\theta) = w \cdot p_{\text{HG}}(\theta, g_{\text{forward}}) + (1 - w) \cdot p_{\text{HG}}(\theta, g_{\text{backward}})
$$

Where:
- $w$ is the weight of the forward lobe [S3, unofficial].
- $1-w$ is the weight of the backward lobe [S3, unofficial].
- $\sum \lambda_j = 1$ is satisfied by $w + (1-w) = 1$ [S1, unofficial].

### Parameters
Typical parameter values found in sources for specific applications [S3, unofficial]:
- **Clouds/Atmosphere:**
  - $g_{\text{forward}} \approx 0.82$
  - $g_{\text{backward}} \approx -0.22$
  - $w \approx 0.75$
- **General Solid/Liquid (Bimodal):** $N=2$ lobes [S1, unofficial].
- **Human Skin (Multimodal):** $N=3$ lobes are sometimes used, but the dual-lobe is a common simplification or component [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def henyey_greenstein(cos_theta: float, g: float) -> float:
    g_sq = g * g
    denom = 1.0 + g_sq - 2.0 * g * cos_theta
    if denom < 1e-8:
        denom = 1e-8
    return (1.0 / (4.0 * math.pi)) * ((1.0 - g_sq) / math.pow(denom, 1.5))

def dual_lobe_henyey_greenstein(cos_theta: float, 
                                g_forward: float, 
                                g_backward: float, 
                                w: float) -> float:
    p_fwd = henyey_greenstein(cos_theta, g_forward)
    p_bwd = henyey_greenstein(cos_theta, g_backward)
    return w * p_fwd + (1.0 - w) * p_bwd
```

### Edge Cases and Pitfalls
1. **Singularity at $g=1$ or $g=-1$:** If $g$ approaches $\pm 1$, the denominator $1 + g^2 - 2g \cos\theta$ approaches 0 when $\cos\theta$ approaches $\pm 1$. Implementation must clamp the denominator to a small epsilon to prevent NaN or infinity [G].
2. **Normalization:** The standard HG function is normalized to $4\pi$ [G]. The weighted sum preserves this normalization only if $\sum w_i = 1$ [S1, unofficial].
3. **Sampling Difficulty:** The dual-lobe structure creates a bimodal distribution [S5, unofficial]. Simple rejection sampling or single-direction sampling may be inefficient [G].
4. **Visual vs. Physical Accuracy:** While useful for aesthetics (e.g., skin, clouds), the dual-lobe model is not always physically correct for all materials [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per evaluation [G]. It involves double the heavy calculations for sampling phase functions and PDFs compared to a single Henyey-Greenstein [S5, unofficial].
- **Memory Complexity:** $O(1)$ if computed analytically [G].
- **Strengths:**
  - Captures both strong forward scattering (light shafts) and softer backscattering (fill light) in a single analytic function [S2, S3, unofficial].
  - Simple to implement and integrate into existing ray marchers or path tracers that already support HG [S2, unofficial].
  - Provides better visual fidelity for materials like skin and clouds than a single HG lobe [S1, S3, unofficial].
- **Limitations:**
  - Computationally more expensive than single-lobe HG [S5, unofficial].
  - Not physically rigorous for all media; parameters are often tuned for aesthetics rather than derived from first principles [S5, unofficial].
- **When to use:** Volumetric rendering of clouds, fog, skin, and translucent materials where a single HG lobe produces overly harsh or unnatural scattering patterns [S1, S2, S3, unofficial].
- **When not to use:** Not given in the sources.

## Background
The Henyey-Greenstein phase function was originally developed to describe the scattering of light by particles in the atmosphere [S3, unofficial]. The dual-lobe variant is used to model complex scattering behaviors in participating media [S1, S3, unofficial]. It is widely used in real-time graphics for volumetric clouds and atmospheric effects, as seen in implementations like the WebGPU volumetric clouds engine [S3, unofficial]. It is used for solid and liquid materials (jade, milk, wax, pulp) and human skin, which adopt a bimodal phase function [S1, unofficial]. The approach is noted as a visual aesthetic tool rather than a strictly physical model in some contexts [S5, unofficial].

## Sources
[S1] A real-time rendering method for high albedo anisotropic materials with multiple scattering, https://doi.org/10.48550/arxiv.2401.14051, fetched 2026-10-26 (unofficial)
[S2] Improve volumetric lighting and emissive glow proxies, https://github.com/EVEngine/EVEngine/pull/462, fetched 2026-10-26 (unofficial)
[S3] nff747/volumetric-clouds-wgsl, https://github.com/nff747/volumetric-clouds-wgsl, fetched 2026-10-27 (unofficial)
[S4] Scattering Phase Function, https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/Optis_UG_LAB/Optis/UG_Lab/scattering_phase_function_162669.html, fetched 2026-10-28
[S5] Lighting And Transmittance, https://sergeneren.com/2019/04/26/lighting-and-transmittance/, fetched 2026-10-30 (unofficial)
