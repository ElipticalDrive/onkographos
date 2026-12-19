# GGX Microfacet BRDF

Also called: GGX BRDF, GGX Microfacet BRDF Model, GGX Microfacet Model, GGX Microfacet Specular Model, GGX Shading, Metal/Plastic Material (GGX NDF), Walter et al. Specular

## Overview

The GGX Microfacet BRDF is a physically-based specular reflection model that approximates surface roughness using the Generalized Trowbridge-Reitz (GGX) Normal Distribution Function (NDF) combined with the Schlick Fresnel approximation and a geometry function [S1, unofficial][S2, unofficial][S3]. It solves the problem of realistically rendering metallic and plastic surfaces by decomposing reflectance into diffuse and specular components, where the specular lobe's shape is controlled by a roughness parameter [S4]. It sets itself apart from simpler models like [Blinn-Phong with Metallic Reflections](4252-blinn-phong-with-metallic-reflections.md) by providing a physically grounded energy distribution that handles grazing angles more accurately, and from [Microfacet BRDF with Simplified GGX and Schlick Fresnel](10259-microfacet-brdf-with-simplified-ggx-and-schlick-fresnel.md) by using the standard Cook-Torrance formulation without embedding specific engine simplifications [S1, unofficial][S4].

## How it works

**Inputs and Outputs:**
*   **Inputs:** Surface normal $\mathbf{n}$, view direction $\mathbf{v}$ (pointing from surface to camera), light direction $\mathbf{l}$ (pointing from surface to light), roughness $\rho$, diffuse albedo $K_d$, specular albedo $K_s$ (or base reflectance $F_0$), and light color/intensity [S1, unofficial][S2, unofficial][S4].
*   **Outputs:** Specular radiance contribution $L_s$ [S2, unofficial].

**Data Structures:**
Not given in the sources.

**Parameters:**
*   `roughness` ($\rho$): Controls the spread of the specular lobe. In [S1, unofficial], a default of 0.54 is used. In [S4], it is denoted as $\rho$.
*   `F0`: Specular reflectance at normal incidence. For dielectrics, typically ~0.04. In [S1, unofficial], 0.14 is used. For metals, it is determined from measured refractive indices $n, k$ (often combined with an edge tint parameter) [S5, unofficial].
*   `alpha` ($\alpha$): The squared roughness, $\alpha = \rho^2$ [S1, unofficial][S4].

**Steps:**

1.  **Compute Half Vector:** Calculate the half vector $\mathbf{h}$ between the view direction $\mathbf{v}$ and light direction $\mathbf{l}$:
    $$ \mathbf{h} = \frac{\mathbf{v} + \mathbf{l}}{\|\mathbf{v} + \mathbf{l}\|} $$
    [G: Ensure $\mathbf{v}$ and $\mathbf{l}$ are normalized. In ray marching contexts, $\mathbf{v}$ is often the negative of the ray direction.]

2.  **Compute Dot Products:** Calculate the necessary dot products, clamping to zero to handle back-facing microfacets:
    $$ N \cdot H = \max(\mathbf{n} \cdot \mathbf{h}, 0.0) $$
    $$ N \cdot V = \max(\mathbf{n} \cdot \mathbf{v}, 0.0) $$
    $$ N \cdot L = \max(\mathbf{n} \cdot \mathbf{l}, 0.0) $$
    $$ L \cdot H = \max(\mathbf{l} \cdot \mathbf{h}, 0.0) $$
    [S1, unofficial][S2, unofficial][S4]

3.  **Compute Alpha:** Square the roughness parameter:
    $$ \alpha = \rho^2 $$
    [S1, unofficial][S4]

4.  **Compute Normal Distribution Function (D):** Using the GGX distribution:
    $$ D(\mathbf{n}, \mathbf{h}, \alpha) = \frac{\alpha^2}{\pi \left( (N \cdot H)^2 (\alpha^2 - 1) + 1 \right)^2} $$
    [S2, unofficial][S4]
    *Note: [S1, unofficial] adds an epsilon to the denominator: $D = \frac{\alpha^2}{\pi (N \cdot H^2 (\alpha^2 - 1) + 1)^2 + 10^{-6}}$ to prevent division by zero [S1, unofficial].*

5.  **Compute Geometry Function (G):** Using the Smith geometry function with Schlick-GGX approximation [S1, unofficial][S4]. First, compute the roughness parameter $k$:
    $$ k = \frac{(\rho + 1)^2}{8} $$
    [S2, unofficial]
    Then, compute the visibility for view and light:
    $$ G_1(\mathbf{n}, \mathbf{v}, \alpha) = \frac{N \cdot V}{\max(N \cdot V (1 - k) + k, \epsilon)} $$
    $$ G_1(\mathbf{n}, \mathbf{l}, \alpha) = \frac{N \cdot L}{\max(N \cdot L (1 - k) + k, \epsilon)} $$
    [S2, unofficial]
    The total geometry term is:
    $$ G(\mathbf{n}, \mathbf{v}, \mathbf{l}, \alpha) = G_1(\mathbf{n}, \mathbf{v}, \alpha) \cdot G_1(\mathbf{n}, \mathbf{l}, \alpha) $$
    [S2, unofficial]
    *Note: [S4] uses a different $G_2$ formulation: $G_2 = \frac{1}{2(S(\alpha, \mathbf{n}, \mathbf{v}, \mathbf{l}) + S(\alpha, \mathbf{n}, \mathbf{l}, \mathbf{v}))}$ where $S = (N \cdot d)\sqrt{\alpha^2 + (N \cdot v)^2(1-\alpha^2)}$ [S4].*

6.  **Compute Fresnel Function (F):** Using the Schlick approximation [S1, unofficial]:
    $$ F(\mathbf{l}, \mathbf{h}, F_0) = F_0 + (1 - F_0)(1 - L \cdot H)^5 $$
    [S1, unofficial]
    *Note: [S4] uses a more complex Fresnel for metals: $F(K_s, \mathbf{n}, \mathbf{l}) = K_s + (F_{90}(K_s) - K_s)(1 - (N \cdot \mathbf{l}))^5$, where $F_{90}(K_s) = \min(\frac{\text{lum}(K_s)}{0.04}, 1)$ and $\text{lum}(C) = 0.213 C.r + 0.715 C.g + 0.072 C.b$ [S4].*

7.  **Compute Specular BRDF:** Combine the terms:
    $$ f_r(\mathbf{v}, \mathbf{l}) = \frac{D(\mathbf{n}, \mathbf{h}, \alpha) G(\mathbf{n}, \mathbf{v}, \mathbf{l}, \alpha) F(\mathbf{l}, \mathbf{h}, F_0)}{4 (N \cdot V) (N \cdot L)} $$
    [S2, unofficial]
    *Note: [S1, unofficial] uses a simplified denominator in its shading loop: $\max(10^{-6}, (L \cdot H)^2 (1 - k^2)) + k^2$ [S1, unofficial].*

8.  **Compute Radiance Contribution:** Multiply by the light intensity and cosine term:
    $$ L_s = f_r(\mathbf{v}, \mathbf{l}) \cdot L_i \cdot (N \cdot L) $$
    [S2, unofficial]
    *Note: In [S1, unofficial], the specular contribution is added directly to the lit color buffer: `lit += shadow * (dotNL * D * F / (max(1e-6, dotLH * dotLH * (1.0 - k2)) + k2)) * absorpColor * lit;` [S1, unofficial].*

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def ggx_microfacet_brdf(n, v, l, roughness, F0, light_color):
    """
    Computes the specular reflection using GGX microfacet model.
    
    Args:
        n: Surface normal (vec3)
        v: View direction (vec3, pointing from surface to camera)
        l: Light direction (vec3, pointing from surface to light)
        roughness: Surface roughness (float, 0.0 to 1.0)
        F0: Specular reflectance at normal incidence (float)
        light_color: Incident light radiance (vec3)
        
    Returns:
        specular_radiance: Reflected radiance (vec3)
    """
    # 1. Compute Half Vector
    h = (v[0] + l[0], v[1] + l[1], v[2] + l[2])
    h_len = math.sqrt(h[0]**2 + h[1]**2 + h[2]**2)
    if h_len < 1e-6:
        return (0.0, 0.0, 0.0) # Degenerate case
    h = (h[0] / h_len, h[1] / h_len, h[2] / h_len)
    
    # 2. Compute Dot Products
    nh = max(n[0]*h[0] + n[1]*h[1] + n[2]*h[2], 0.0)
    nv = max(n[0]*v[0] + n[1]*v[1] + n[2]*v[2], 0.0)
    nl = max(n[0]*l[0] + n[1]*l[1] + n[2]*l[2], 0.0)
    lh = max(l[0]*h[0] + l[1]*h[1] + l[2]*h[2], 0.0)
    
    # 3. Compute Alpha
    alpha = roughness * roughness
    alpha_sqr = alpha * alpha
    
    # 4. Compute D (GGX NDF)
    denom = (nh * nh) * (alpha_sqr - 1.0) + 1.0
    D = alpha_sqr / (math.pi * denom * denom + 1e-6) # Epsilon for stability [S1, unofficial]
    
    # 5. Compute G (Smith Geometry)
    k = ((roughness + 1.0) ** 2) / 8.0
    
    g1_v = nv / max(nv * (1.0 - k) + k, 1e-6)
    g1_l = nl / max(nl * (1.0 - k) + k, 1e-6)
    
    G = g1_v * g1_l
    
    # 6. Compute F (Schlick Fresnel)
    F = F0 + (1.0 - F0) * ((1.0 - lh) ** 5)
    
    # 7. Compute Specular BRDF
    denominator = 4.0 * nv * nl
    fr = (D * G * F) / max(denominator, 1e-4) # Avoid division by zero [S2, unofficial]
    
    # 8. Compute Radiance
    specular_radiance = (fr * light_color[0] * nl, 
                         fr * light_color[1] * nl, 
                         fr * light_color[2] * nl)
                         
    return specular_radiance
```

## Subtopics

### [Specular Reflection](5690-specular-reflection.md)
Specular reflection models perfectly smooth surfaces where outgoing radiance is not scattered but mirrors the incident trajectory across the surface normal. The method concentrates all reflected energy into a single geometric direction, requiring exact alignment between the incident light direction and the view vector relative to the surface normal [G].

### [Microfacet BRDF with Simplified GGX and Schlick Fresnel](10259-microfacet-brdf-with-simplified-ggx-and-schlick-fresnel.md)
This method defines a surface reflectance function $R(\mathbf{x}, \boldsymbol{\omega}_i, \boldsymbol{\omega}_o)$ that combines a specular microfacet term with a diffuse Lambertian term, incorporating specific simplifications from the Filament and Unreal Engine renderers. It sets itself apart from the parent [GGX Microfacet BRDF](3715-ggx-microfacet-brdf.md) by using a specific analytical form for the geometry function $G$ and embedding the incoming cosine term $(\mathbf{n} \cdot \boldsymbol{\omega}_i)$ directly into the diffuse term to simplify equations in the main paper.

### [Ward Anisotropic BRDF](19058-ward-anisotropic-brdf.md)
The Ward Anisotropic BRDF is a microfacet specular reflection model that modifies the Beckmann distribution factor to simulate surface roughness varying in two orthogonal directions relative to the tangent space. It is distinguished from its siblings by its specific parameterization of anisotropy via the ratio of eigenvalues from a covariance matrix, allowing for position-dependent control of highlight stretching. Unlike the isotropic GGX model, it explicitly decouples roughness along the tangent and bitangent axes. The method maps global glossiness and anisotropy controls to position-dependent BRDF parameters using eigenvalue ratios. It allows artists to control the "stretch" of highlights globally while respecting local surface structure.

### [GGX Specular Shading](21197-ggx-specular-shading.md)
GGX Specular Shading is a path-tracing shading method for voxel-based volume rendering that combines a Cook-Torrance microfacet model with GGX specular reflection, Lambertian diffuse shading from an irradiance cache, and dielectric transmission handling. It differs from its parent [GGX Microfacet BRDF](3715-ggx-microfacet-brdf.md) by providing the complete shading loop (emission, reflection, refraction, and diffuse accumulation) rather than just the BRDF components. It is distinct from [Specular Reflection](5690-specular-reflection.md) by including transmission and diffuse GI, and from [Microfacet BRDF with Simplified GGX and Schlick Fresnel](10259-microfacet-brdf-with-simplified-ggx-and-schlick-fresnel.md) by using the full Cook-Torrance formulation with explicit transmission logic.

### Multi-Scattering Energy Compensation for Rough Metals
A method to ensure energy conservation for rough metals by compensating for energy lost in single-scattering GGX specular lobes, using a precomputed directional albedo table [S5, unofficial]. It uses a precomputed 32x32 directional albedo table $E(\mu, \alpha)$, where $\mu$ is cosine and $\alpha$ is roughness [S5, unofficial]. This ensures white rough metal reflects ~100% at every roughness, correcting the energy loss inherent in single-scattering approximations [S5, unofficial].

### GGX Microfacet Distribution Sampling
Sampling a GGX distribution for rough surfaces to determine the microfacet normal for metallic reflections [S6, unofficial]. Generate two random numbers $r_0, r_1$. Calculate $\cos \theta$ using the formula above. Sample $\phi = r_1 \cdot 2\pi$. Construct the tangent space vector using `align_to_direction` with the surface normal, $\cos \theta$, and $\phi$ [S6, unofficial]. The formula is $\cos \theta = \sqrt{\frac{1 - r_0}{r_0 (\alpha^2 - 1) + 1}}$, where $r_0$ is a uniform random number in [0,1] and $\alpha^2$ is the squared roughness [S6, unofficial]. The squared roughness value is calculated as `material.fuzz * material.fuzz` [S6, unofficial].

## Operating characteristics

*   **Strengths:** Physically plausible, handles roughness well, energy conserving (with multi-scattering correction) [S5, unofficial].
*   **Limitations:** Single-scattering approximation loses energy for rough metals [S5, unofficial].
*   **Time and Memory Complexity:** Not given in the sources.
*   **Scaling:** Not given in the sources.

## Background

The GGX Microfacet BRDF is based on the work of Walter et al. in "Microfacet Models for Refraction through Rough Surfaces" (2007) [S1, unofficial][S4]. The model is used in implementations such as Unreal Engine [S4].

## Sources

[S1] GitHub - razzle-reinizu/Voxel-World-Shader: A GLSL voxel-world shader ..., https://github.com/razzle-reinizu/Voxel-World-Shader, fetched 2026-10-25 (unofficial)
[S2] TeoGrajqevci/RayMarching_tool, https://github.com/TeoGrajqevci/RayMarching_tool, fetched 2026-10-26 (unofficial)
[S3] MagicaVoxel .vox, https://ephtracy.github.io/, fetched 2026-10-26
[S4] I 2 -SDF: Intrinsic Indoor Scene Reconstruction and Editing via Raytracing in Neural SDFs, https://doi.org/10.1109/cvpr52729.2023.01202, fetched 2026-11-01
[S5] Add volumetric rendering, advanced materials, and imager effects, https://github.com/MihrimatriX/photon-engine/pull/3, fetched 2026-10-28 (unofficial)
[S6] Holodome/voxel-water, https://github.com/Holodome/voxel-water, fetched 2026-10-24 (unofficial)
