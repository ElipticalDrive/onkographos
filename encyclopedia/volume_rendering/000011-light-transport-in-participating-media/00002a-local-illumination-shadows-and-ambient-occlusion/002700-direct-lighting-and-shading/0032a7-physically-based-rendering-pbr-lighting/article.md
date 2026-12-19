# Physically-Based Rendering (PBR) Lighting

Also called: Disney PBR, Disney PBR Lighting, Disney-GGX BRDF Model, Burley BRDF, Metallic-Roughness PBR

## Overview
Physically-Based Rendering (PBR) Lighting is a shading model that computes direct illumination on surfaces using a microfacet-based Bidirectional Reflectance Distribution Function (BRDF) driven by metallic-roughness material parameters [S1][S3, unofficial][S4]. It separates the surface response into a diffuse component and a specular component, ensuring energy conservation and handling view-dependent Fresnel effects [S1][S4]. Unlike simpler models like Blinn-Phong, it accounts for geometric shadowing and masking, providing realistic material appearance across a wide range of lighting conditions [S1, S4].

## How it works
The method evaluates the surface rendering integral over the upper hemisphere $\Omega$ to compute the shading color $C_{PB}(\hat{x}, d)$ [S2]:

$$C_{PB}(\hat{x}, d) = \int_{\Omega} L_i(\hat{x}, \omega_i) f_r(\hat{x}, \omega_i, d, \beta) (\omega_i \cdot n) d\omega_i$$

where $L_i$ is incident illumination, $f_r$ is the BRDF, $n$ is the surface normal, and $\beta$ are spatially varying material parameters (albedo, metalness, roughness) [S2, S4]. The BRDF is decomposed into diffuse and specular terms [S4]:

$$f(\mathbf{d}_{\text{in}}, \mathbf{d}_{\text{out}}, \mathbf{x}_{\text{pos}}) = f_{\text{diffuse}}(\mathbf{x}_{\text{pos}}) + f_{\text{specular}}(\mathbf{d}_{\text{in}}, \mathbf{d}_{\text{out}}, \mathbf{x}_{\text{pos}})$$

The specular term follows the microfacet theory [S1]:

$$f_{\text{specular}} = \frac{D(\omega_h) G(\omega_i, \omega_o) F(\omega_o)}{4 (\mathbf{n} \cdot \mathbf{d}_{\text{in}}) (\mathbf{n} \cdot \mathbf{d}_{\text{out}})}$$

where $D$ is the Normal Distribution Function (NDF), $G$ is the geometry term, and $F$ is the Fresnel term [S1, S4].

### Inputs and Outputs
**Inputs:**
- `baseColor`: RGB vector, the albedo of the material [S3, unofficial][S4].
- `metallic`: Float in $[0, 1]$, determines the mix between dielectric and conductor behavior [S3, unofficial][S4].
- `perceptualRoughness`: Float in $[0, 1]$, the perceptual roughness parameter [S3, unofficial].
- `n`: Surface normal vector [S3, unofficial].
- `v`: View direction vector [S3, unofficial].
- `l`: Light direction vector [S3, unofficial].
- `h`: Half vector between `v` and `l` [G].

**Outputs:**
- `brdfValue`: RGB vector representing the computed BRDF reflectance [S3, unofficial][S4].

### Data Structures
The method populates a `PBRInfo` struct with precomputed dot products and material properties to optimize shader execution [S3, unofficial]:

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class PBRInfo:
    NdotL: float      # dot(n, l)
    NdotV: float      # dot(n, v)
    NdotH: float      # dot(n, h)
    LdotH: float      # dot(l, h)
    VdotH: float      # dot(v, h)
    perceptualRoughness: float
    reflectance0: vec3 # Specular reflectance at normal incidence
    reflectance90: vec3 # Specular reflectance at grazing angle
    alphaRoughness: float # alphaRoughness = perceptualRoughness^2
    diffuseColor: vec3
    specularColor: vec3
    n: vec3
    v: vec3
```

### Parameters
- `c_MinRoughness`: Constant $0.04$. Used to clamp the minimum roughness to prevent numerical instability and represent the typical Fresnel reflectance of dielectrics [S3, unofficial].
- `M_PI`: Constant $3.141592653589793$ [S3, unofficial].
- `f0`: Base reflectance for dielectrics, `vec3(0.04)` [S3, unofficial].

### Steps
1. **Extract and Clamp Inputs:** Extract `metallic` and `perceptualRoughness` from material samples. Clamp `perceptualRoughness` to $[c\_MinRoughness, 1.0]$ and `metallic` to $[0.0, 1.0]$ [S3, unofficial].
2. **Calculate Alpha Roughness:** Square the perceptual roughness to obtain the alpha roughness used in the NDF [S3, unofficial]:
   $$\alpha_{roughness} = \text{perceptualRoughness}^2$$
3. **Calculate Diffuse Color:** Compute the diffuse color by attenuating the base color by the Fresnel reflectance at normal incidence and the metallic value [S3, unofficial]:
   $$f_0 = \text{vec3}(0.04)$$
   $$\text{diffuseColor} = \text{baseColor} \cdot (1.0 - f_0) \cdot (1.0 - \text{metallic})$$
4. **Calculate Specular Color:** Mix the base reflectance $f_0$ with the base color based on metallic [S3, unofficial]:
   $$\text{specularColor} = \text{mix}(f_0, \text{baseColor}, \text{metallic})$$
5. **Compute the reflectance at grazing angles:** Compute the reflectance at grazing angles. This is an approximation for the Fresnel term's behavior at high angles [S3, unofficial]:
   $$\text{reflectance} = \max(\text{specularColor}.r, \text{specularColor}.g, \text{specularColor}.b)$$
   $$\text{reflectance90} = \text{clamp}(\text{reflectance} \cdot 25.0, 0.0, 1.0)$$
   Set `reflectance0` to `specularColor` [S3, unofficial].
6. **Calculate $N \cdot L$, $N \cdot V$, and $N \cdot H$:** Calculate $N \cdot L$, $N \cdot V$, and $N \cdot H$. Clamp $N \cdot V$ and $N \cdot L$ to $[0.001, 1.0]$ to avoid division by zero and handle grazing angles [S3, unofficial]. Populate the `PBRInfo` struct.
7. **Calculate Diffuse Contribution (Burley Model):** The diffuse term uses a modified Lambertian model with a view-angle dependent correction [S3, unofficial]:
   $$f_{90} = 2.0 \cdot \text{LdotH}^2 \cdot \alpha_{roughness} - 0.5$$
   $$f_{\text{diffuse}} = \frac{\text{diffuseColor}}{\pi} \cdot (1.0 + f_{90} \cdot (1.0 - N \cdot L)^5) \cdot (1.0 + f_{90} \cdot (1.0 - N \cdot V)^5)$$
   Note: The standard diffuse term in [S4] is $\frac{(1-m)a}{\pi}$. The implementation in [S3, unofficial] adds the $f_{90}$ correction for better energy conservation at grazing angles.
8. **Calculate Specular Fresnel Term:** Use a Schlick-like approximation for the Fresnel term [S3, unofficial]:
   $$F = \text{reflectance0} + (\text{reflectance90} - \text{reflectance0}) \cdot (1.0 - V \cdot H)^5$$
9. **Calculate Geometric Attenuation (Smith Geometry):** Compute the shadowing/masking term $G$ using the Smith method with the geometric term approximation [S3, unofficial]:
   $$r^2 = \alpha_{roughness}^2$$
   $$G_L = \frac{2 \cdot N \cdot L}{N \cdot L + \sqrt{r^2 + (1 - r^2)(N \cdot L)^2}}$$
   $$G_V = \frac{2 \cdot N \cdot V}{N \cdot V + \sqrt{r^2 + (1 - r^2)(N \cdot V)^2}}$$
   $$G = G_L \cdot G_V$$
10. **Calculate Microfacet Distribution (Trowbridge-Reitz):** Compute the NDF $D$ using the Trowbridge-Reitz distribution [S3, unofficial][S4]:
    $$\text{roughnessSq} = \alpha_{roughness}^2$$
    $$f = (N \cdot H \cdot \text{roughnessSq} - N \cdot H) \cdot N \cdot H + 1.0$$
    $$D = \frac{\text{roughnessSq}}{\pi \cdot f^2}$$
11. **Combine and Return:** The final specular contribution is:
    $$f_{\text{specular}} = \frac{D \cdot G \cdot F}{4 \cdot (N \cdot L) \cdot (N \cdot V)}$$
    The method returns the sum of the diffuse and specular BRDF terms, which are subsequently integrated with incident light $L_i$ over the hemisphere to produce the final color [S2, S4].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_pbr(base_color, metallic, perceptual_roughness, n, v, l, h):
    # 1. Clamp inputs
    perceptual_roughness = max(0.04, min(perceptual_roughness, 1.0))
    metallic = max(0.0, min(metallic, 1.0))

    # 2. Alpha roughness
    alpha_roughness = perceptual_roughness ** 2

    # 3 & 4. Diffuse & Specular colors
    f0 = 0.04
    diffuse_color = base_color * (1.0 - f0) * (1.0 - metallic)
    specular_color = mix(f0, base_color, metallic)

    # 5. Grazing reflectance
    reflectance = max(specular_color.r, specular_color.g, specular_color.b)
    reflectance90 = clamp(reflectance * 25.0, 0.0, 1.0)
    reflectance0 = specular_color

    # 6. Dot products
    NdotL = clamp(dot(n, l), 0.001, 1.0)
    NdotV = clamp(dot(n, v), 0.001, 1.0)
    NdotH = dot(n, h)
    LdotH = dot(l, h)
    VdotH = dot(v, h)

    # 7. Diffuse contribution (Burley)
    f90 = 2.0 * LdotH * LdotH * alpha_roughness - 0.5
    diffuse_term = (diffuse_color / PI) * (1.0 + f90 * (1.0 - NdotL)**5) * (1.0 + f90 * (1.0 - NdotV)**5)

    # 8. Fresnel term
    F = reflectance0 + (reflectance90 - reflectance0) * (1.0 - VdotH)**5

    # 9. Geometry term
    rSqr = alpha_roughness * alpha_roughness
    G_L = 2.0 * NdotL / (NdotL + sqrt(rSqr + (1.0 - rSqr) * NdotL * NdotL))
    G_V = 2.0 * NdotV / (NdotV + sqrt(rSqr + (1.0 - rSqr) * NdotV * NdotV))
    G = G_L * G_V

    # 10. NDF (Trowbridge-Reitz)
    roughnessSq = alpha_roughness * alpha_roughness
    f = (NdotH * roughnessSq - NdotH) * NdotH + 1.0
    D = roughnessSq / (PI * f * f)

    # 11. Specular term & return
    specular_term = (D * G * F) / (4.0 * NdotL * NdotV)
    return diffuse_term + specular_term
```

### Edge Cases and Pitfalls
- **Grazing Angles:** Clamping $N \cdot V$ and $N \cdot L$ to $0.001$ prevents division by zero in the denominator of the specular term and the geometric term [S3, unofficial].
- **Roughness Minimum:** Clamping roughness to $0.04$ prevents the NDF from becoming singular and ensures dielectric materials have a minimum base reflectance [S3, unofficial].
- **Metallic Transition:** The mix between $f_0$ and `baseColor` for specular reflectance ensures that dielectrics ($m=0$) reflect only $4\%$ of light at normal incidence, while metals ($m=1$) reflect their base color [S3, unofficial].

## Subtopics

### Physically-Based Shading Model
This variant extends the direct lighting model to include indirect lighting estimation via BRDF sampling [S5, unofficial]. It uses next event estimation for direct lighting (connecting scattering points to random points on random area or background lights) and importance sampling of the BRDF for indirect lighting [S5, unofficial]. The two sampling strategies are combined using multiple importance sampling with the power heuristic to reduce variance [S5, unofficial]. This approach is used in tile-based volume rendering to estimate lighting at scattering points within participating media [S5, unofficial].

## Operating characteristics
- **Time Complexity:** The shading evaluation is $O(1)$ per surface point per light, but accurate evaluation of the integral requires sampling [S2][S5, unofficial].
- **Memory Complexity:** $O(1)$ for the shading model itself, storing only the `PBRInfo` struct and material parameters per surface point [S3, unofficial].
- **Performance:** The model is computationally more expensive than Blinn-Phong due to the square roots and power functions in the geometric and Fresnel terms, but it provides physically accurate results [S1].
- **Strengths:** Energy conservation, realistic material appearance, wide range of supported materials [S1][S3, unofficial].
- **Limitations:** Requires accurate normal and roughness maps; can appear too dark if indirect lighting is not accounted for; computationally intensive for real-time rendering with many lights [S2][S5, unofficial].
- **When to Use:** When physically accurate material appearance is required, especially for metals and rough dielectrics [S1, S4].
- **When Not to Use:** When performance is critical and artistic control is preferred over physical accuracy, or when the scene lacks sufficient lighting information for indirect contributions [S2][S5, unofficial].

## Background
The Disney PBR model is based on microfacet theory, specifically using the Trowbridge-Reitz distribution for the NDF and a Schlick-like approximation for the Fresnel term [S1, S4]. It has become a standard in real-time and offline rendering pipelines [S1, S4].

## Sources
[S1] Jrender: An efficient differentiable rendering library based on Jittor, https://doi.org/10.1016/j.gmod.2023.101202, fetched 2026-10-27
[S2] TensoIR: Tensorial Inverse Rendering, https://doi.org/10.1109/cvpr52729.2023.00024, fetched 2026-10-26
[S3] Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, https://github.com/Masdaofdisasda/Vis1_Direct_Volume_Rendering_2022W, fetched 2026-10-26 (unofficial)
[S4] Flash Cache: Reducing Bias in Radiance Cache Based Inverse Rendering, https://doi.org/10.1007/978-3-031-73390-1_2, fetched 2026-10-27
[S5] A Tile-Based Approach for Photo-Realistic Volume Rendering, http://hdl.handle.net/1794/23836, fetched 2026-10-26 (unofficial)
