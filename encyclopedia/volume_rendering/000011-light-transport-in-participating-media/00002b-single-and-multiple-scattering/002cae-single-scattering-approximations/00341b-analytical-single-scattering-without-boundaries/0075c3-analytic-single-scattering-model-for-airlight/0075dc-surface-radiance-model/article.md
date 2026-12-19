# Surface Radiance Model

Also called: Surface Radiance Single Scattering Model

## Overview
The Surface Radiance Model computes the outgoing radiance from a surface point immersed in a participating medium by summing the direct transmission from a light source and the single-scattered airlight reflected from that surface [S1]. It solves the problem of real-time surface shading in volumetric environments by reducing the complex integral of scattered light into analytic evaluations and 2D texture lookups for Lambertian and Phong BRDFs [S1]. Unlike the parent [Analytic Single Scattering Model for Airlight](23327-analytic-single-scattering-model-for-airlight.md), which computes radiance arriving at the viewer from the medium itself, this model computes radiance leaving the surface, which is then attenuated by the viewer-to-surface optical thickness to determine final appearance [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   $I_0$: Light source intensity [S1].
*   $D_{sp}$: Euclidean distance from light source to surface point $p$ [S1].
*   $T_{sp}$: Optical thickness between light source and surface point $p$ [S1].
*   $T_{vp}$: Optical thickness between viewer and surface point $p$ [S1].
*   $\beta$: Scattering coefficient of the medium [S1].
*   Surface geometry: Normal $\mathbf{n}$, viewing direction $\mathbf{v}$, light direction $\mathbf{l}$ [S1].
*   BRDF parameters: Diffuse coefficient $k_d$, specular coefficient $k_s$, Phong exponent $n$ [S1].
*   Precomputed textures: $G_0$ (Lambertian), $G_n$ (Phong) [S1].

**Outputs:**
*   $L_{final}$: Final radiance at the viewer [S1].

### Data Structures
*   **$G_0$ Texture**: A 2D floating-point texture of size $64 \times 64$ storing values for the function $G_0(T_{sp}, \theta_s)$ [S1].
*   **$G_n$ Texture**: A 2D floating-point texture of size $64 \times 64$ storing values for the function $G_n(T_{sp}, \theta'_s)$, where $n$ is the Phong exponent [S1].

### Definitions and Formulas

**1. Direct Transmission ($L_{p,d}$)**
The direct light attenuated by the medium:
$$ L_{p,d} = \frac{I_0 e^{-T_{sp}}}{D_{sp}^2} f_r(\theta_s, \phi_s, \theta_v, \phi_v) \cos \theta_s $$
Where:
*   $f_r$ is the BRDF [S1].
*   $\theta_s$ is the angle between the light direction and the surface normal [S1].
*   $\phi_s$ is the azimuthal angle of the light relative to the surface normal [S1].
*   $\theta_v, \phi_v$ are the viewing angles [S1].

**2. Single-Scattered Surface Radiance ($L_{p,a}$)**
The integral of airlight over the hemisphere, weighted by the BRDF:
$$ L_{p,a} = \int_{\Omega_{2\pi}} L_a(\gamma'(\theta_s, \omega_i), T_{sp}, \infty, \beta) f_r(\theta_i, \phi_i, \theta_v, \phi_v) \cos \theta_i d\omega_i $$
Where $L_a$ is the airlight radiance from the parent article, evaluated with viewer distance $\infty$ and optical thickness $T_{sp}$ [S1]. The angle $\gamma'$ is the angle between the incident direction $\omega_i$ and the source direction [S1].

**3. Special Functions for BRDFs**
To solve the integral analytically, 2D functions are defined [S1].

*   **Lambertian ($f_r = k_d$):**
    The integral reduces to a function $G_0(T_{sp}, \theta_s)$ [S1]:
    $$ L_{p,a} = k_d \beta^2 \frac{G_0(T_{sp}, \theta_s)}{2\pi T_{sp}} $$
    The total Lambertian radiance is:
    $$ L_P = I_0 k_d \left[ \frac{e^{-T_{sp}}}{D_{sp}^2} \cos \theta_s + \beta^2 \frac{G_0(T_{sp}, \theta_s)}{2\pi T_{sp}} \right] $$
    *Note: The source text [S1] Eq. 17 uses $D_p$ in the denominator; this is treated as a typo for $D_{sp}$ consistent with Eq. 14 [S1].*

*   **Phong ($f_r$ depends on $n$):**
    Using the reparameterization method [Ramamoorthi and Hanrahan 2002], angles are measured from the reflection of the viewing direction [S1]. Let $\theta'_s$ be the angle between the source direction and the reflected view direction [S1].
    The function $G_n$ is defined as:
    $$ G_n(T_{sp}, \theta'_s) = \int_{\Omega_{2\pi}} \frac{e^{-T_{sp} \cos \gamma}}{\sin \gamma'} \left[ F(A_1, \frac{\pi}{2}) - F(A_1, \frac{\gamma'}{2}) \right] \cos^n \theta_i d\omega_i $$
    Where $\gamma'$ and $A_1$ are functions of $\theta'_s$ and $\omega_i$ [S1].
    The total Phong radiance is:
    $$ L_P = I_0 k_s \left[ \frac{e^{-T_{sp}}}{D_{sp}^2} \cos^n \theta'_s + \beta^2 \frac{G_n(T_{sp}, \theta'_s)}{2\pi T_{sp}} \right] $$

**4. Final Radiance**
The computed surface radiance is attenuated by the viewer-to-surface optical thickness:
$$ L_{final} = (L_{p,d} + L_{p,a}) e^{-T_{vp}} $$

### Parameters
*   **Texture Resolution**: $64 \times 64$ for $G_0$ and $G_n$ [S1].
*   **Range**: The functions are precomputed for $0 \le T_{sp} \le 10$ and $0 \le \theta_s \le 2$ [S1].
*   **Phong Exponent $n$**: The texture $G_n$ must be precomputed for the specific $n$ used in the material [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def clamp(val, min_val, max_val):
    return max(min_val, min(val, max_val))

def texture_lookup(tex, u, v, u_min, u_max, v_min, v_max):
    # Simulates hardware texture sampling with clamping
    u_idx = clamp(u, u_min, u_max)
    v_idx = clamp(v, v_min, v_max)
    # Assuming tex is a 2D array indexed by (u, v)
    return tex[u_idx][v_idx]

def compute_surface_radiance(I0, Tsp, Dsp, Tvp, beta, kd, ks, n, cos_theta_s, cos_theta_0s, G0, Gn):
    # 1. Diffuse component
    # Direct transmission
    d1 = kd * math.exp(-Tsp) * cos_theta_s * I0 / (Dsp * Dsp)
    # Single-scattered airlight
    theta_s = math.acos(clamp(cos_theta_s, -1.0, 1.0))
    d2 = (kd * I0 * beta * beta) / (2.0 * math.pi * Tsp) * texture_lookup(G0, Tsp, theta_s, 0, 10, 0, 2)
    diffuse = d1 + d2

    # 2. Specular component
    # Direct transmission
    s1 = ks * math.exp(-Tsp) * (cos_theta_0s ** n) * I0 / (Dsp * Dsp)
    # Single-scattered airlight
    theta_0s = math.acos(clamp(cos_theta_0s, -1.0, 1.0))
    s2 = (ks * I0 * beta * beta) / (2.0 * math.pi * Tsp) * texture_lookup(Gn, Tsp, theta_0s, 0, 10, 0, 2)
    specular = s1 + s2

    # 3. Final attenuation
    final_radiance = (diffuse + specular) * math.exp(-Tvp)
    return final_radiance
```

### Edge Cases and Pitfalls
*   **Division by Zero**: The term $\frac{1}{T_{sp}}$ appears in the airlight component [S1]. If $T_{sp} \to 0$, this term diverges. However, $G_0(0, \theta_s)$ also approaches 0, and the functions are described as well-defined and smooth with a peak at $T_{sp} = \theta_s = 0$ [S1]. The limit must be handled or the texture precomputation must handle the singularity [G]. In implementation, a small epsilon or limit evaluation should be used if $T_{sp} < \epsilon$ [G].
*   **Texture Coordinates**: The texture coordinates for $G_0$ and $G_n$ are $(T_{sp}, \theta)$ [S1]. Ensure $\theta$ is within the precomputed range $[0, 2]$ [S1]. Clamping or wrapping may be necessary if inputs exceed precomputed bounds [G].
*   **$D_p$ vs $D_{sp}$**: The source text [S1] Eq. 17 uses $D_p$ in the denominator for the direct term. Given Eq. 14 uses $D_{sp}$, and $D_p$ is not defined elsewhere, it is treated as a typo for $D_{sp}$ in the pseudocode [S1].

## Operating characteristics

*   **Time Complexity**: $O(1)$ per surface point per light source. The computation involves a constant number of arithmetic operations and two 2D texture lookups [S1].
*   **Memory Complexity**: $O(1)$ additional memory for the two $64 \times 64$ floating-point textures ($G_0$ and $G_n$) [S1].
*   **Performance**: The method is designed for real-time hardware implementation. On an NVIDIA GeForce 6800, the authors achieved real-time rates for scenes with ~40k vertices and 4 light sources [S1].
*   **Strengths**: Reduces complex integrals to simple lookups; enables real-time rendering of single scattering effects on surfaces; handles varying viewpoint and lighting [S1].
*   **Limitations**: Only models single scattering; assumes isotropic scattering for the airlight component derivation; limited to Lambertian and Phong BRDFs (though the framework could be extended); requires precomputation of textures for different Phong exponents [S1].

## Background

The Surface Radiance Model was introduced by Ramamoorthi and Hanrahan in their 2004 paper "A Practical Analytic Single Scattering Model for Real Time Rendering" [S1]. It extends the analytic single scattering model for airlight to include surface reflections [S1]. The method relies on the reparameterization technique for Phong BRDFs introduced by Ramamoorthi and Hanrahan in 2002 [S1]. It is used in real-time graphics to simulate the appearance of objects in fog or smoke [S1].

## Sources

[S1] A Practical Analytic Single Scattering Model for Real Time Rendering, https://cseweb.ucsd.edu/~ravir/papers/singlescat/scattering.pdf, fetched 2026-10-29
