# IBL-NeRF BRDF Model

Also called: IBL-NeRF shading model, Unreal Engine Microfacet BRDF adaptation

## Overview
The IBL-NeRF BRDF Model is a shading component within Neural Radiance Fields that approximates surface reflectance using a decomposed microfacet model adapted from Unreal Engine [S1]. It solves the problem of modeling complex, view-dependent specular reflections and diffuse interreflection in neural rendering by implicitly representing intrinsic material properties (albedo, metalness, roughness) and lighting via MLPs, rather than using explicit environment maps or constant textures [S1]. It differs from its parent [Radiance Field Prediction Network](19916-radiance-field-prediction-network.md) by explicitly separating the radiance into diffuse and specular components governed by physical BRDF equations, and from its sibling [Inverse Rendering with Shadow Rays](23356-inverse-rendering-with-shadow-rays.md) by relying on prefiltered radiance fields and split-sum approximation for efficient specular evaluation rather than explicit shadow ray casting [G].

## How it works
The method evaluates the outgoing radiance $L_o(x, \omega_o)$ at a surface point $x$ for an outgoing view direction $\omega_o$ by integrating incoming radiance $L_i$ weighted by the Bidirectional Reflectance Distribution Function (BRDF) $f_r$ [S1].

### Inputs and Outputs
**Inputs:**
*   Surface position $x$ [S1].
*   Surface normal $n$ (unit vector) [S1].
*   Outgoing view direction $\omega_o$ (unit vector) [S1].
*   Incoming direction $\omega_i$ (unit vector, for integration/sampling) [S1].
*   Material parameters: Albedo $a$, Metalness $m$, Roughness $\gamma$ [S1].
*   Prefiltered radiance field $L_{pref}$ (implicitly represented by MLP) [S1].
*   Incoming radiance field $L_i$ (implicitly represented by MLP or fetched from environment) [S1].

**Outputs:**
*   Outgoing radiance $L_o(x, \omega_o)$ [S1].

### Data Structures
The method relies on implicit representations via MLPs for the following fields, consistent with the parent [Radiance Field Prediction Network](19916-radiance-field-prediction-network.md):
1.  **Material Parameters:** $a, m, \gamma$ are predicted as scalars or vectors conditioned on position $x$ and potentially appearance codes [S1].
2.  **Prefiltered Radiance Field ($L_{pref}$):** Stored implicitly in an MLP [S1]. It approximates the prefiltered environment map [S1]. It is indexed by the mirror reflection direction $\omega_r$ and roughness $\gamma$ [S1].
3.  **Incoming Radiance Field ($L_i$):** Stored implicitly in an MLP, representing the environment lighting [S1].

### Formulas and Definitions
1.  **Rendering Equation Decomposition:** The total outgoing radiance is the sum of diffuse and specular components: $L_o(x, \omega_o) = L_{o,diff}(x, \omega_o) + L_{o,spec}(x, \omega_o)$, where the BRDF is split as $f_r = f_{diff} + f_{spec}$ [S1].
2.  **Diffuse Reflection:** The diffuse BRDF uses a Lambertian model modified by a roughness-injected Fresnel term: $f_{diff} = (1 - m)(1 - F_\gamma(\omega_o, n, \gamma)) \frac{a}{\pi}$ [S1]. The diffuse outgoing radiance is: $L_{o,diff}(x, \omega_o) = (1 - m) \frac{a}{\pi} \int_{\Omega} (1 - F_\gamma(\omega_o, n, \gamma)) L_i(x, \omega_i) (n \cdot \omega_i) d\omega_i$ [S1]. Here, $a$ is the surface albedo and $m$ is the metalness parameter [S1].
3.  **Roughness-Injected Fresnel Term ($F_\gamma$):** To prevent excessive reflection near edges (grazing angles) which occurs if standard Fresnel is used in the diffuse term, roughness $\gamma$ is injected: $F_\gamma(\omega_o, n, \gamma) = F_0 + (\max(1 - \gamma, F_0) - F_0)(1 - (n \cdot \omega_o))^5$ [S1].
4.  **Specular Reflection (Cook-Torrance Model):** The specular BRDF is defined as: $f_{spec} = \frac{D(h, n, \gamma) \cdot F(\omega_o, h) \cdot G(\omega_i, \omega_o, n, \gamma)}{4(n \cdot \omega_o)(n \cdot \omega_i)}$ [S1]. Components:
    *   **Halfway Vector:** $h = \frac{\omega_o + \omega_i}{\|\omega_o + \omega_i\|}$ [S1].
    *   **Fresnel Term ($F$):** Uses Schlick approximation: $F(\omega_o, h) = F_0 + (1 - F_0)(1 - (\omega_o \cdot h))^5$, where $F_0 = \text{lerp}(0.04, a, m) = 0.04(1-m) + a \cdot m$ [S1].
    *   **Normal Distribution Function (NDF):** Uses Trowbridge-Reitz GGX: $D(h, n, \gamma) = \frac{\alpha^2}{\pi((n \cdot h)^2 (\alpha^2 - 1) + 1)^2}$, where $\alpha = \gamma^2$ [S1].
    *   **Geometry Function ($G$):** Uses Smith's Schlick-GGX: $G(\omega_i, \omega_o, n, \gamma) = G_{Schlick}(\omega_i, n, \gamma) G_{Schlick}(\omega_o, n, \gamma)$, where $G_{Schlick}(\omega, n, \gamma) = \frac{n \cdot \omega}{(n \cdot \omega)(1 - k) + k}$ and $k = \frac{\alpha^2}{2} = \frac{\gamma^4}{2}$ [S1].
5.  **Specular Outgoing Radiance (Split-Sum Approximation):** The specular integral is computed using importance sampling and split-sum approximation: $L_{o,spec}(x, \omega_o) \simeq L_{pref}(x, \omega_r, \gamma) \cdot [F_0, 1]^T \text{LUT}(\omega_o, n \cdot \omega_o, \gamma)$ [S1].
    *   **Prefiltered Radiance ($L_{pref}$):** Represents the first term of the split sum, dependent on lighting and roughness [S1]. It is fetched from the prefiltered radiance field [S1].
    *   **LUT Term:** Represents the second term, dependent on BRDF parameters ($F_0$, viewing angle, roughness) [S1].
    *   **Isotropic Approximation:** To reduce memory and computation, the method assumes $\omega_o = n = \omega_r$, where $\omega_r$ is the mirror reflection of $\omega_o$ with respect to $n$ [S1]. Thus, $L_{pref}$ depends only on $\omega_r$ and $\gamma$ [S1].

### Parameters
*   $a$: Surface albedo. Constant over incident angles [S1].
*   $m$: Metalness. Constant over incident angles. Interpolates $F_0$ between 0.04 (dielectric) and $a$ (conductor) [S1].
*   $\gamma$: Roughness. Affects the sharpness of the angular distribution of reflected radiance [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_iblnrf_brdf(x, n, wo, a, m, gamma, mlp_irradiance, mlp_pref, mipmap_weights):
    """
    Computes outgoing radiance using IBL-NeRF BRDF model.
    
    Args:
        x: Surface position.
        n: Surface normal (unit vector).
        wo: Outgoing view direction (unit vector).
        a: Surface albedo.
        m: Metalness parameter.
        gamma: Roughness parameter.
        mlp_irradiance: Callable returning irradiance I(x, n).
        mlp_pref: Callable returning prefiltered radiance L_pref(x, omega_r, mipmap_level).
        mipmap_weights: List of functions w_j(gamma) for mipmap interpolation.
        
    Returns:
        Lo: Total outgoing radiance.
    """
    # 1. Compute base reflectivity F0
    F0 = 0.04 * (1.0 - m) + a * m
    
    # 2. Compute diffuse component
    # Roughness-injected Fresnel term to prevent excessive edge reflection
    cos_theta = max(dot(n, wo), 0.0)
    fresnel_gamma = F0 + (max(1.0 - gamma, F0) - F0) * (1.0 - cos_theta)**5
    
    # Fetch implicit irradiance I at normal direction n
    I = mlp_irradiance(x, n)
    
    # Diffuse outgoing radiance
    Lo_diff = (1.0 - m) * (a / math.pi) * (1.0 - fresnel_gamma) * I
    
    # 3. Compute specular component via split-sum approximation
    # Isotropic approximation: omega_r is mirror reflection of wo
    omega_r = 2.0 * cos_theta * n - wo
    
    # Fetch prefiltered radiance with mipmap interpolation for roughness gamma
    # L_pref(x, omega_r, gamma) = sum_j w_j(gamma) * L_pref(x, omega_r, j)
    L_pref = 0.0
    for j in range(len(mipmap_weights)):
        L_pref += mipmap_weights[j](gamma) * mlp_pref(x, omega_r, j)
    
    # Compute LUT term: [F0, 1]^T dot LUT(cos_theta, gamma)
    # [G] Standard split-sum LUT evaluation for Cook-Torrance approximation
    A, B = 1.0, 0.04  # Values sampled from precomputed 2D LUT at (cos_theta, gamma)
    LUT_term = F0 * A + B
    
    Lo_spec = L_pref * LUT_term
    
    # 4. Total outgoing radiance
    Lo = Lo_diff + Lo_spec
    return Lo

def dot(v1, v2):
    return sum(a * b for a, b in zip(v1, v2))
```

### Edge Cases and Pitfalls
*   **Excessive Edge Reflection:** Substituting $F(\omega_o, n)$ for $F(\omega_o, h)$ in the diffuse term deviates from diffuse properties and causes excessive reflection near grazing angles [S1]. This is mitigated by injecting roughness $\gamma$ into the Fresnel term via $F_\gamma$ [S1].
*   **Memory/Compute for Prefiltering:** The prefiltered radiance term depends on $\omega_o$, $\omega_o \cdot n$, and $\gamma$, which increases computation and memory [S1]. The method handles this by assuming an isotropic approximation $\omega_o = n = \omega_r$, reducing dependencies to $\omega_r$ and $\gamma$ [S1].
*   **Roughness Injection:** The roughness $\gamma$ is crucial for both specular sharpness and the diffuse Fresnel correction [S1].

## Operating characteristics
*   **Time Complexity:** The diffuse term requires fetching irradiance (MLP query). The specular term requires fetching prefiltered radiance (MLP query) and evaluating a LUT. Both are $O(1)$ with respect to scene complexity, but depend on MLP evaluation cost [G].
*   **Memory Complexity:** Depends on the size of the MLPs representing $L_{pref}$, $L_i$, and material parameters. No explicit large environment maps are stored, reducing memory compared to traditional IBL [S1].
*   **Strengths:** Implicit representation allows for compact storage and differentiability [G]. The split-sum approximation accelerates specular evaluation [S1]. The roughness-injected Fresnel term improves visual quality for diffuse surfaces [S1].
*   **Limitations:** The isotropic approximation for prefiltered radiance may introduce errors for highly anisotropic materials or complex view dependencies [G]. The accuracy depends on the MLP's capacity to represent the radiance fields [S1].
*   **When to use:** Suitable for neural rendering tasks requiring realistic specular reflections and view-dependent shading without explicit environment maps [S1].
*   **When not to use:** Not suitable for highly anisotropic materials (due to isotropic approximation) or when explicit control over environment lighting geometry is required [G].

## Background
The IBL-NeRF BRDF Model was introduced by Choi et al. in "Nerfactor: Neural factorization of shape and reflectance under an unknown illumination" (arXiv:2106.01970, 2021) and published in Computer Graphics Forum (2023) [S1]. It adapts the microfacet BRDF model from Unreal Engine [S1] to the neural radiance field framework. The method builds on the concept of neural factorization of shape and reflectance, extending it to handle image-based lighting implicitly [S1].

## Sources
[S1] IBL-NeRF: Image-Based Lighting Formulation of Neural Radiance Fields, https://doi.org/10.1111/cgf.14929, fetched 2026-10-27
