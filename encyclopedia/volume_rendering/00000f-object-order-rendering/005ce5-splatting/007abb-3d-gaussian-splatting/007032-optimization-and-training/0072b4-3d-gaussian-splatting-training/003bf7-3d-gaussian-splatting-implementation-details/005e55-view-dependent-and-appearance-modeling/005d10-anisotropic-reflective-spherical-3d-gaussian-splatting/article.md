# Anisotropic Reflective Spherical 3D Gaussian Splatting

Also called: ARS-GS, Anisotropic Spherical Gaussians for 3DGS

## Overview
Anisotropic Reflective Spherical 3D Gaussian Splatting (ARS-GS) is a method that embeds Anisotropic Spherical Gaussians (ASG) within a Physically Based Rendering (PBR) pipeline, aligning them with GGX microfacet models to model environmental illumination and enable accurate mesh reconstruction via light-transport simulation [S1]. Unlike Spec-Gaussian, which uses ASG primarily for appearance fitting, ARS-GS strictly embeds ASG within a PBR framework to provide physical constraints during training [S1]. It solves the problem of vanishing gradients in highly reflective regions by introducing a skip connection mechanism that links spatial coordinates directly to ASG color attributes [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of images $X_i$ ($i \in \{1, \dots, N\}$) with known camera poses [S1].
*   **Outputs:** Optimized 3D Gaussian primitives with geometric attributes (position, covariance, opacity) and appearance parameters (diffuse SH coefficients, anisotropic Gaussian parameters for specular BRDF) [S1]. Final rendered images and a mesh derived from zero-value surface identification [S1].

**Data Structures:**
Each Gaussian primitive $G_k$ stores:
*   $\alpha_k \in [0, 1]$: Opacity [S1].
*   $p_k \in \mathbb{R}^{3 \times 1}$: Center position [S1].
*   $\Sigma_k \in \mathbb{R}^{3 \times 3}$: Covariance matrix [S1].
*   $F_{SH}$: Spherical Harmonic coefficients for diffuse color [S1].
*   $F_{ASG}$: Material attribute features for anisotropic Gaussian parameters (roughness $\rho$, metallic $m$, albedo $a$, and anisotropy bandwidths $\lambda, \mu$) [S1].

**Numbered Steps:**

1.  **Initialization:** Initialize Gaussian primitives from the input images. Each primitive comprises geometric attributes and appearance characteristics: spherical harmonics $F_{SH}$ for diffuse characteristics and material attribute features $F_{ASG}$ for anisotropic Gaussian parameters [S1].

2.  **Spatial Evaluation:** Compute the spatial probability density function for each primitive $G_k$ at a point $x$:
    $$ G_k(x) = \alpha_k e^{-\frac{1}{2}(x-p_k)^T \Sigma_k^{-1} (x-p_k)} $$
    where $G_k(x)$ is the spatial PDF, $\alpha_k$ is opacity, $p_k$ is the center, and $\Sigma_k$ is the covariance matrix [S1].

3.  **Ray Intersection:** For a camera ray $r(t) = o + tv$, determine the intersection evaluation $E(G_j, o, r)$:
    $$ E(G_j, o, r) = G_j^{1D}(t^*) $$
    where $t^*$ is the parameter at which the 1D Gaussian distribution reaches its maximum along the ray [S1].

4.  **BRDF Modeling (ASG Integration):**
    *   **Anisotropic Spherical Gaussian (ASG) Definition:** Define the ASG lobe $\Phi$ using an orthonormal frame $[x, y, z]$ (lobe, tangent, bitangent), bandwidths $\lambda, \mu > 0$, and amplitude $A$:
        $$ \Phi(v; [x,y,z], [\lambda,\mu], A) = A \cdot S(v;z) \cdot e^{-\lambda(v \cdot x)^2 - \mu(v \cdot y)^2} $$
        where $S(v;z) = \max(v \cdot z, 0)$ is the attenuation term [S1].
    *   **Distribution Term ($D_{ASG}$):** Approximate the GGX microfacet distribution $D(h)$ using a second-order Taylor expansion for smooth surfaces where the half-way vector $h$ aligns with the normal $z$:
        $$ h \cdot z \approx 1 - \frac{1}{2}[(h \cdot x)^2 + (h \cdot y)^2] $$
        Substituting this into the GGX distribution yields:
        $$ D_{ASG}(h) \approx \frac{\lambda \mu \pi}{\lambda(h \cdot x)^2 + \mu(h \cdot y)^2 + 2} \approx \Phi(h; [x,y,z], [\lambda,\mu]) $$
        with bandwidths matched to roughness $\rho$ via $\lambda = \mu = \frac{1-\rho^2}{\rho^2}$ [S1].
    *   **Geometry Term ($G_{ASG}$):** Reparameterize the Schlick-GGX masking function $G_1(\omega)$ to share anisotropy with the distribution:
        $$ G_1(\omega) = \frac{2(n \cdot \omega)}{(n \cdot \omega) + \lambda(h \cdot x)^2 + \mu(h \cdot y)^2 + (n \cdot \omega)^2} $$
        The total geometry term is $G_{ASG}(\omega_i, \omega_o) = G_1(\omega_i) \cdot G_1(\omega_o)$ [S1].
    *   **Specular Component:** Combine $D_{ASG}$, Fresnel $F$, and $G_{ASG}$:
        $$ f(\omega_i, \omega_o)_{ASG} = \frac{D_{ASG} \cdot F \cdot G_{ASG}}{4(\omega_i \cdot n)(\omega_o \cdot n)} $$

5.  **Color Calculation (Split-Sum Approximation):**
    Compute the specular color $c_{specular, j}$ for the $j$-th Gaussian using the split-sum approximation [S1]:
    $$ c_{specular, j} \approx \underbrace{\int_{\Omega} L(\omega_i) D_{ASG}(\rho, t) d\omega_i}_{\text{Lighting Integral}} \cdot \underbrace{\int_{\Omega} \frac{D_{ASG} F G_{ASG}}{4(\omega_o \cdot n)} d\omega_i}_{\text{BRDF Integral}} $$
    *   **Lighting Integral:** If incident light $L$ is encoded in Spherical Harmonics ($L_{SH}$), compute:
        $$ \int_{\Omega} L_{SH}(\omega_i) D_{ASG}(\rho, t) d\omega_i = \sum_{\ell, m} A_\ell\left(\frac{1}{\rho}\right) c_{\ell m} Y_{\ell m}(t) $$
        where $A_\ell(1/\rho) \approx \exp(-2\rho\sqrt{\ell(\ell+1)})$ is the attenuation factor, $c_{\ell m}$ are SH coefficients, and $Y_{\ell m}(t)$ is the SH basis at reflection direction $t$ [S1].
    *   **BRDF Integral:** Compute using precomputed lookup tables $F_1, F_2$ parameterized by roughness:
        $$ \text{Result} = ((1-m) \cdot 0.04 + m \cdot a) \cdot F_1 + F_2 $$
        where $m$ is metallic and $a$ is albedo [S1].
    *   **Diffuse Component:** Compute diffuse color using the clamped-cosine kernel:
        $$ c_{diffuse, j} = a_j (1-m_j) \int_{\Omega} L_{SH}(\omega_i) \frac{\omega_i \cdot n}{\pi} d\omega_i $$
    *   **Total Color:**
        $$ c_j = c_{diffuse, j} + c_{specular, j} $$

6.  **Rendering:** Integrate optimized color values with Gaussian opacities through alpha compositing:
    $$ C(o, r) = \sum_{j=1}^{J} c_j \alpha_j E(G_j, o, r) \prod_{q=1}^{j-1} (1 - \alpha_q E(G_q, o, r)) $$
    where $J$ is the number of contributing primitives [S1].

7.  **Optimization with Skip Connection:**
    To mitigate vanishing gradients in dense specular regions, implement a shortcut connection linking spatial coordinates $p_w$ directly to ASG color attributes [S1]. This enables direct gradient propagation:
    $$ \frac{\partial L}{\partial p_w} = \frac{\partial L}{\partial c_{specular}} \frac{\partial c_{specular}}{\partial p_w} $$
    This bypasses the conventional path through viewing direction $v_g$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_asg_brdf_color(gaussian, light_sh_coeffs, roughness, metallic, albedo, normal, view_dir):
    """
    Computes the PBR color for a single Gaussian primitive using ASG approximation.
    """
    rho = roughness
    lam = (1 - rho**2) / rho**2
    mu = lam # ARS-GS supports anisotropic lambda/mu via F_ASG [S1]

    # Diffuse component: c_diffuse,j = a_j(1-m_j) * integral(L_SH * (w_i.n)/pi) d omega_i [S1]
    # Standard SH convolution with cosine lobe [G]
    diffuse_irradiance = [0.0, 0.0, 0.0]
    for l in range(0, max_sh_degree + 1):
        for m in range(-l, l + 1):
            diffuse_irradiance += cosine_conv_weights[l][m] * light_sh_coeffs[l][m]

    c_diffuse = albedo * (1 - metallic) * diffuse_irradiance

    # Specular component via split-sum approximation [S1]
    t = reflect(-view_dir, normal)

    # Lighting integral: sum_{l,m} A_l(1/rho) * c_lm * Y_lm(t) [S1]
    # A_l(1/rho) approx exp(-2*rho*sqrt(l*(l+1))) [S1]
    lighting_integral = [0.0, 0.0, 0.0]
    for l in range(0, max_sh_degree + 1):
        for m in range(-l, l + 1):
            attenuation = math.exp(-2 * rho * math.sqrt(l * (l + 1)))
            sh_val = evaluate_sh_basis(light_sh_coeffs, l, m, t)
            lighting_integral += attenuation * sh_val

    # BRDF integral: ((1-m)*0.04 + m*a) * F1 + F2 [S1]
    # F1, F2 are precomputed lookup tables parameterized by roughness [G]
    f1 = lookup_table_f1(roughness)
    f2 = lookup_table_f2(roughness)
    brdf_integral = ((1 - metallic) * 0.04 + metallic * albedo) * f1 + f2

    c_specular = lighting_integral * brdf_integral
    return c_diffuse + c_specular

def render_gaussians(gaussians, camera, light_sh_coeffs):
    """
    Renders the scene using Gaussian Splatting with ARS-GS appearance.
    """
    # Standard 3DGS depth sort and projection [G]
    sorted_gaussians = sort_by_depth(gaussians, camera)
    image = zeros_like(screen)
    accumulated_transmittance = 1.0

    for gaussian in sorted_gaussians:
        proj = project_gaussian(gaussian, camera)
        if not intersects_pixel(proj):
            continue
            
        v = normalize(camera.position - gaussian.position)
        n = compute_normal(gaussian)
        
        color = compute_asg_brdf_color(
            gaussian, light_sh_coeffs, gaussian.roughness, 
            gaussian.metallic, gaussian.albedo, n, v
        )
        
        weight = evaluate_1d_gaussian(gaussian, camera.ray_origin, camera.ray_direction)
        alpha = gaussian.opacity * weight
        
        image += color * alpha * accumulated_transmittance
        accumulated_transmittance *= (1 - alpha)
        
    return image
```

**Parameters:**
*   $\rho$ (Roughness): Controls the spread of the ASG lobe. Typical values $[0, 1]$ [S1].
*   $m$ (Metallic): Controls the mix between diffuse and specular. Typical values $[0, 1]$ [S1].
*   $a$ (Albedo): Base color. Typical values $[0, 1]^3$ [S1].
*   $\lambda, \mu$ (Bandwidths): Anisotropy controls. Derived from $\rho$ or optimized [S1].

**Edge Cases and Pitfalls:**
*   **Vanishing Gradients:** In scenes with dense specular reflections, traditional gradient paths from reflectance color loss to Gaussian positions can lead to vanishing gradients [S1]. The skip connection mechanism is required to mitigate this [S1].
*   **Approximation Validity:** The approximation $D_{ASG} \approx \Phi$ relies on a second-order Taylor expansion valid for smooth surfaces where $h$ aligns with $z$. It is a practical approximation, not an exact equivalence [S1].

## Operating characteristics
*   **Time Complexity:** Rendering is $O(N)$ per pixel where $N$ is the number of splats, similar to standard 3DGS [S1]. The color computation involves SH evaluation and lookup tables, which are constant time relative to scene size but depend on SH degree [S1].
*   **Memory Complexity:** Higher than standard 3DGS due to additional parameters for PBR ($\rho, m, a$) and potentially larger SH coefficients for lighting integration [S1].
*   **Performance:** Evaluated on Ref-NeRF, NeRF-Synthetic, Shiny Blender, and Mip-NeRF-360 datasets [S1]. The method enables accurate mesh reconstruction through light-transport simulation [S1].
*   **Strengths:** Physically based appearance modeling; accurate specular reflections; improved geometric fidelity in reflective regions via skip connections [S1].
*   **Limitations:** Computational overhead of PBR integration; reliance on approximations for GGX alignment [S1].

## Background
ARS-GS was introduced to address the limitations of standard Gaussian Splatting in rendering highly reflective surfaces [S1]. It builds on the Gaussian Splatting framework [S1]. The method was developed to embed Anisotropic Spherical Gaussians within a PBR pipeline, aligning them with GGX microfacet models [S1]. It was evaluated on real-world and synthetic datasets featuring complex specular reflections [S1].

## Sources
[S1] ARS-GS: Anisotropic Reflective Spherical 3D Gaussian Splatting., https://doi.org/10.3390/jimaging12040170, fetched 2026-10-26
