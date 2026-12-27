# Complete Model Hardware Implementation

Also called: Combined Airlight and Surface Radiance Shader

## Overview
This method implements the full analytic single scattering model for real-time hardware rendering, combining the surface radiance and airlight components into a single fragment shader pass [S1]. It solves the problem of efficiently computing the appearance of surfaces immersed in a participating medium with a point light source, addressing the computational cost of precomputed radiance transfer or Monte Carlo integration [S1]. It sets itself apart from sibling methods by integrating direct surface reflection and airlight into one unified shader, requiring only four texture lookups per pixel to achieve real-time performance on programmable graphics hardware [S1].

## How it works
The method computes the final radiance $L$ at a pixel by summing the attenuated exitant surface radiance $L_p$ and the airlight $L_a$ [S1].

**Inputs and Outputs:**
*   **Inputs:** Geometric data (viewer position, surface point, light source position, surface normal), medium scattering coefficient $\beta$, light intensity $I_0$, surface material properties (diffuse reflectance $k_d$, specular exponent $n$, specular reflectance $k_s$), and precomputed texture maps for special functions $F$, $G_0$, and $G_n$ [S1].
*   **Outputs:** Final fragment color $L$ [S1].

**Data Structures:**
*   **Textures:** Three 64×64 floating-point textures are used: $F$ stores the integral of the single scattering phase function terms, $G_0$ stores the diffuse surface scattering integral term, and $G_n$ stores the specular surface scattering integral term [S1]. These textures are precomputed once and stored in GPU memory to minimize data transfer [S1].

**Formulas and Parameters:**
The final color is calculated as [S1]:
$$L = e^{-T_{vp}} L_p + L_a \quad (19)$$

Where:
*   $T_{vp}$ is the optical thickness between the viewer and the surface point [S1].
*   $L_p$ is the exitant surface radiance, composed of diffuse and specular components [S1].
*   $L_a$ is the airlight radiance [S1].

The specific terms are defined as follows [S1]:

1.  **Airlight ($L_a$):**
    $$A_0 = \frac{\beta I_0 e^{-T_{sv} \cos \gamma}}{2\pi D_{sv} \sin \gamma}$$
    $$A_1 = T_{sv} \sin \gamma$$
    $$v = \frac{\pi}{4} + \frac{1}{2} \arctan\left(\frac{T_{vp} - T_{sv} \cos \gamma}{T_{sv} \sin \gamma}\right)$$
    $$L_a = A_0 \left( F(A_1, v) - F(A_1, \gamma/2) \right)$$
    Here, $T_{sv}$ is the optical thickness between the source and viewer, $D_{sv}$ is the distance between source and viewer, and $\gamma$ is the angle between the viewer-source vector and the viewer-surface vector [S1].

2.  **Diffuse Surface Radiance ($L_{diffuse}$):**
    $$d_1 = \frac{k_d e^{-T_{sp}} \cos \theta_s I_0}{D_{sp}^2}$$
    $$d_2 = \frac{k_d I_0 \beta^2}{2\pi T_{sp}} G_0(T_{sp}, \theta_s)$$
    $$L_{diffuse} = d_1 + d_2$$
    Here, $T_{sp}$ is the optical thickness between source and surface, $D_{sp}$ is the distance between source and surface, and $\theta_s$ is the angle of incidence [S1].

3.  **Specular Surface Radiance ($L_{specular}$):**
    $$s_1 = \frac{k_s e^{-T_{sp}} \cos^n \theta_{0s} I_0}{D_{sp}^2}$$
    $$s_2 = \frac{k_s I_0 \beta^2}{2\pi T_{sp}} G_n(T_{sp}, \theta_{0s})$$
    $$L_{specular} = s_1 + s_2$$
    Here, $\theta_{0s}$ is the half-vector angle [S1].

**Pseudocode:**
The following Python-like pseudocode implements the fragment shader logic described in the source [S1]. Standard vector and mathematical operations are assumed available [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_texture(tex, u, v):
    """Standard texture lookup [G]."""
    return tex[u, v]

def compute_fragment_color(F_tex, G0_tex, Gn_tex, 
                           viewer_pos, surface_pos, light_pos, surface_normal,
                           beta, kd, ks, n, I0):
    # Calculate geometric distances
    D_sv = math.sqrt(sum((l - v)**2 for l, v in zip(light_pos, viewer_pos)))
    D_sp = math.sqrt(sum((l - s)**2 for l, s in zip(light_pos, surface_pos)))
    D_vp = math.sqrt(sum((s - v)**2 for s, v in zip(surface_pos, viewer_pos)))
    
    # Optical thicknesses: T = beta * distance
    T_sv = beta * D_sv
    T_sp = beta * D_sp
    T_vp = beta * D_vp
    
    # Angles
    # gamma: angle between viewer-light vector and viewer-surface vector
    V_L = [l - v for l, v in zip(light_pos, viewer_pos)]
    V_S = [s - v for s, v in zip(surface_pos, viewer_pos)]
    norm_V_L = math.sqrt(sum(x**2 for x in V_L))
    norm_V_S = math.sqrt(sum(x**2 for x in V_S))
    gamma = math.acos(sum(x*y for x, y in zip(V_L, V_S)) / (norm_V_L * norm_V_S))
    
    # theta_s: angle of incidence (between surface normal and light direction)
    L_dir = [l - s for l, s in zip(light_pos, surface_pos)]
    norm_L_dir = math.sqrt(sum(x**2 for x in L_dir))
    theta_s = math.acos(sum(x*y for x, y in zip(L_dir, surface_normal)) / (norm_L_dir * math.sqrt(sum(x**2 for x in surface_normal))))
    
    # theta_0s: half-vector angle for specular
    V_dir = [v - s for v, s in zip(viewer_pos, surface_pos)]
    norm_V_dir = math.sqrt(sum(x**2 for x in V_dir))
    half_vec = [(x/norm_V_dir + y/norm_L_dir) for x, y in zip(V_dir, L_dir)]
    norm_half = math.sqrt(sum(x**2 for x in half_vec))
    theta_0s = math.acos(sum(x*y for x, y in zip(L_dir, half_vec)) / (norm_L_dir * norm_half))
    
    # --- Airlight Calculation ---
    A0 = (beta * I0 * math.exp(-T_sv * math.cos(gamma))) / (2.0 * math.pi * D_sv * math.sin(gamma))
    A1 = T_sv * math.sin(gamma)
    v_param = (math.pi / 4.0) + 0.5 * math.atan((T_vp - T_sv * math.cos(gamma)) / (T_sv * math.sin(gamma)))
    
    f1 = sample_texture(F_tex, A1, v_param)
    f2 = sample_texture(F_tex, A1, gamma / 2.0)
    airlight = A0 * (f1 - f2)

    # --- Diffuse Calculation ---
    d1 = (kd * math.exp(-T_sp) * math.cos(theta_s) * I0) / (D_sp * D_sp)
    g0_val = sample_texture(G0_tex, T_sp, theta_s)
    d2 = (kd * I0 * beta * beta) / (2.0 * math.pi * T_sp) * g0_val
    diffuse = d1 + d2

    # --- Specular Calculation ---
    s1 = (ks * math.exp(-T_sp) * (math.cos(theta_0s) ** n) * I0) / (D_sp * D_sp)
    gn_val = sample_texture(Gn_tex, T_sp, theta_0s)
    s2 = (ks * I0 * beta * beta) / (2.0 * math.pi * T_sp) * gn_val
    specular = s1 + s2

    # --- Final Color ---
    final_color = airlight + (diffuse + specular) * math.exp(-T_vp)
    
    return final_color
```

**Edge Cases and Pitfalls:**
*   **Division by Zero:** The airlight calculation involves division by $\sin \gamma$ and $D_{sv}$ [S1]. If the viewer and light are aligned with the surface normal or each other such that $\gamma \approx 0$ or $\pi$, or if distances are zero, numerical instability occurs [G].
*   **Optical Thickness Range:** The model is highly accurate for optically thin media ($T_{sv} \le 2$) with less than 4% relative RMS error [S1]. For greater optical thicknesses ($T_{sv} > 2$), the error increases slowly but remains viable for real-time scenarios [S1].
*   **Texture Precision:** The use of 64×64 floating-point textures limits the precision of the precomputed integrals [S1].

## Operating characteristics
*   **Time Complexity:** Real-time interactive performance in a single rendering pass on modern programmable graphics cards [S1]. The computational cost is dominated by four texture lookups and basic arithmetic operations per pixel or vertex [S1].
*   **Memory Complexity:** Requires storage for three 64×64 floating-point textures ($F, G_0, G_n$) [S1]. Since these are precomputed once, memory bandwidth usage is minimized [S1].
*   **Measured Performance:** Implemented on an NVidia GeForce 6800 using Cg [S1]. Achieved real-time rates for complex scenes (e.g., 39,999 vertices) with multiple light sources [S1]. Rendering time is linear with the number of light sources [S1].
*   **Strengths:** Significantly faster than Monte Carlo simulations (which took approximately two hours per glow) while maintaining visual accuracy for real-time applications like games [S1].
*   **Limitations:** Accuracy degrades slightly for very optically thick media ($T_{sv} > 2$), though it remains a viable approximation [S1]. Relies on precomputed textures which may not adapt dynamically to changing medium properties without regeneration [S1].

## Background
The method originates from the paper "A Practical Analytic Single Scattering Model for Real Time Rendering" by Ramamoorthi et al. [S1]. It was developed to address the limitations of previous methods that either ignored scattering or relied on expensive Monte Carlo simulations [S1]. The model leverages the analytic solution for single scattering in a homogeneous medium to provide a practical, hardware-accelerated approach for real-time graphics [S1].

## Sources
[S1] A Practical Analytic Single Scattering Model for Real Time Rendering, https://cseweb.ucsd.edu/~ravir/papers/singlescat/scattering.pdf, fetched 2026-10-29
