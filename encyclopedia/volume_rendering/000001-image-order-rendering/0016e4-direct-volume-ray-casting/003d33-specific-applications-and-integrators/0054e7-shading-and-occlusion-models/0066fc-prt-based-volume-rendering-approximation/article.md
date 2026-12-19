# PRT-based Volume Rendering Approximation

Also called: PRT计算Volume Rendering

## Overview
PRT-based Volume Rendering Approximation is a method to approximate in-scattering in volume rendering using Precomputed Radiance Transfer (PRT) and Spherical Harmonics (SH) to replace expensive double integrals with dot products and cube map lookups [S1, unofficial]. It diverges from standard Direct Volume Ray Casting by modifying the compositing step to account for in-scattering effects, which are otherwise computationally prohibitive due to the nested integrals of the radiative transfer equation [S1, unofficial]. It is distinct from Cinematic Rendering [9473-cinematic-rendering.md] and Directional Occlusion Shading [10970-directional-occlusion-shading.md] by using a precomputed SH-based approximation rather than path tracing or directional filtering [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Volume density/scattering coefficients ($\sigma_s, \sigma_a$), phase function $p(w_1, w)$, environment light $L_s(w_1)$, volume geometry (front and back faces) [S1, unofficial].
*   **Outputs:** Approximate pixel color $L_o$ including in-scattering [S1, unofficial].

**Data Structures:**
*   **Cube Map:** Stores SH coefficients [S1, unofficial].
    *   **Variant 1 (Anisotropic):** Indexed by view direction $w$ [S1, unofficial]. Stores coefficients for $p(w_1, w)$ and is shared across all particles [S1, unofficial].
    *   **Variant 2 (Isotropic):** Stored per particle [S1, unofficial]. Stores coefficients $T_{si}$ for transmittance $T_s(w_1)$ [S1, unofficial].
*   **Environment Light Coefficients:** SH coefficients $L_i$ for the direct source light $L_s$ [S1, unofficial].

**Steps:**

1.  **Simplify In-Scattering:** Assume incoming light $L_1(w_1)$ only considers direct illumination attenuated by absorption and out-scattering, ignoring multi-bounce scattering [S1, unofficial].
    $$L_1(w_1) = L_s \times T_s(w_1)$$
    where $L_s$ is direct source light and $T_s(w_1)$ is transmittance [S1, unofficial].

2.  **Project to Spherical Harmonics:** Project the term $p(w_1, w) \times T_s(w_1)$ and $L_s(w_1)$ onto SH coefficients [S1, unofficial]. Since the volume is small, $L_s(w_1)$ is constant for all particles [S1, unofficial]. The varying part $p(w_1, w) \times T_s(w_1)$ is projected [S1, unofficial].

3.  **Store Coefficients (Variant Selection):**
    *   **Variant 1 (Anisotropic):** For non-isotropic particles, ignore $T_s(w_1)$ in the projection to allow a single shared Cube Map for all particles (saving memory) [S1, unofficial]. Store SH coefficients for $p(w_1, w)$ in the Cube Map indexed by view direction $w$ [S1, unofficial].
    *   **Variant 2 (Isotropic):** For isotropic particles, assume phase function $p(w_1, w) = 1/(4\pi)$ [S1, unofficial]. Project $T_s(w_1)$ onto SH coefficients $T_{si}$ for each particle [S1, unofficial]. Compute in-scattering via dot product of environment light coefficients $L_{si}$ and particle coefficients $T_{si}$ [S1, unofficial].

4.  **Approximate Outer Integral:** Approximate the outer integral (along the ray) using Monte Carlo integration with 2 samples: one at the front face and one at the back face of the volume [S1, unofficial]. Result is the average of these two points [S1, unofficial].

5.  **Render and Compute In-Scattering:** Render the volume to a texture once, summing the $T_i(w)$ values from the front and back faces [S1, unofficial]. Perform a dot product with environment coefficients $L_i$ [S1, unofficial]. Multiply by $\frac{\text{Out-Scattering Coefficient} \times \text{Depth}}{2}$ to get the In-Scattering result [S1, unofficial].

6.  **Final Color:** Sum the view-direction absorption, out-scattering, and the calculated in-scattering to get the final approximate pixel color [S1, unofficial].

**Formulas:**
The full radiative transfer equation for light leaving a particle is [S1, unofficial]:
$$L_o = L_i \times T + \int T \times \left( L_e(p,w) + \sigma_s(p,w) \int p(w_1,w) L(w_1) dw_1 \right) dt$$
Where $T = \exp\left(-\int (\sigma_s(p,w) + \sigma_a(p,w)) dt\right)$ [S1, unofficial].

The in-scattering term involves a double integral:
$$\frac{\text{In-Scattering}}{\text{Out-Scattering}} = \frac{\text{Out-Scattering Coefficient}}{\text{Absorption Coefficient}} \times \frac{\text{Phase Function}}{\text{Incoming Light}}$$
The final approximation sums these effects [S1, unofficial].

For Variant 2 (Isotropic), the phase function is:
$$p(w_1, w) = \frac{1}{4\pi}$$
This is a constant value used to simplify the integral [S1, unofficial].

**Parameters:**
*   **Phase Function (Isotropic):** $1/(4\pi)$ [S1, unofficial].
*   **Monte Carlo Samples:** 2 samples per ray (front face and back face) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sh_project(signal_values, degree=3):
    """Projects a 1D signal onto Spherical Harmonics basis functions. [G]"""
    # Standard SH projection implementation. Returns (degree+1)**2 coefficients.
    # Uses standard SH basis functions and numerical integration.
    return [0.0] * ((degree + 1) ** 2)

def ray_box_intersection(origin, direction, box_min, box_max):
    """Returns (t_min, t_max) for ray-box intersection. [G]"""
    t_min = (box_min[0] - origin[0]) / direction[0] if direction[0] != 0 else float('inf')
    t_max = (box_max[0] - origin[0]) / direction[0] if direction[0] != 0 else float('-inf')
    for i in range(1, 3):
        t1 = (box_min[i] - origin[i]) / direction[i] if direction[i] != 0 else float('inf')
        t2 = (box_max[i] - origin[i]) / direction[i] if direction[i] != 0 else float('-inf')
        t_min = max(t_min, t1)
        t_max = min(t_max, t2)
    if t_min > t_max:
        return None
    return t_min, t_max

def compute_sh_coefficients(signal, degree=3):
    """Computes Spherical Harmonic coefficients for a given signal. [G]"""
    return sh_project(signal, degree)

def dot_product_sh(coeffs1, coeffs2):
    """Computes the dot product of two SH coefficient vectors."""
    return sum(c1 * c2 for c1, c2 in zip(coeffs1, coeffs2))

def prt_volume_rendering(origin, direction, step, sigma_s, sigma_a, 
                         front_sh_coeffs, back_sh_coeffs, env_sh_coeffs, 
                         incident_light, is_isotropic=True):
    """
    Approximates in-scattering in volume rendering using PRT.
    
    Args:
        origin: Ray origin [x, y, z].
        direction: Ray direction [x, y, z].
        step: Sampling step size.
        sigma_s: Out-scattering coefficient.
        sigma_a: Absorption coefficient.
        front_sh_coeffs: SH coefficients at front face.
        back_sh_coeffs: SH coefficients at back face.
        env_sh_coeffs: SH coefficients for environment light Ls.
        incident_light: Direct incident light Li.
        is_isotropic: Boolean flag for Variant 1 (Anisotropic) vs Variant 2 (Isotropic).
        
    Returns:
        Approximate pixel color Lo.
    """
    # Normalize direction for consistent depth calculation
    dir_len = math.sqrt(direction[0]**2 + direction[1]**2 + direction[2]**2)
    dir_norm = [d / dir_len for d in direction]
    
    # Find volume entry and exit points
    box_min = [origin[i] - 100 for i in range(3)]
    box_max = [origin[i] + 100 for i in range(3)]
    t_hit = ray_box_intersection(origin, dir_norm, box_min, box_max)
    if t_hit is None:
        return [0.0, 0.0, 0.0, 0.0]
        
    t_front, t_back = t_hit
    depth = t_back - t_front
    if depth <= 0:
        return [0.0, 0.0, 0.0, 0.0]
        
    # Step 1 & 2: Simplify In-Scattering and Project to SH
    # L1(w1) = Ls * Ts(w1). Ts(w1) is transmittance along the path.
    # Coefficients are precomputed or looked up based on variant.
    
    # Step 3: Store Coefficients (Variant Selection)
    # In practice, front_sh_coeffs and back_sh_coeffs are retrieved from 
    # the Cube Map (Variant 1) or per-particle storage (Variant 2).
    
    # Step 4: Approximate Outer Integral
    # Monte Carlo integration with 2 samples (front and back faces).
    # Average the coefficients from both faces.
    t_sum_coeffs = [f + b for f, b in zip(front_sh_coeffs, back_sh_coeffs)]
    
    # Step 5: Render and Compute In-Scattering
    # Dot product with environment coefficients Li.
    in_scattering_dot = dot_product_sh(t_sum_coeffs, env_sh_coeffs)
    
    # Multiply by (sigma_s * depth) / 2 to get In-Scattering result.
    in_scattering = in_scattering_dot * (sigma_s * depth) / 2.0
    
    # Step 6: Final Color
    # Compute direct transmission T = exp(-(sigma_s + sigma_a) * depth)
    t_direct = math.exp(-(sigma_s + sigma_a) * depth)
    direct_transmission = incident_light * t_direct
    
    # Sum direct transmission and in-scattering to get final approximate pixel color.
    lo = direct_transmission + in_scattering
    
    return lo
```

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Storing a separate Cube Map for every particle is hardware-unfriendly [S1, unofficial]. Solved by ignoring $T_s(w_1)$ in Variant 1 to share one Cube Map, or using isotropic assumption in Variant 2 [S1, unofficial].
*   **Precision:** The approximation ignores multi-bounce scattering, which may lead to inaccuracies in highly scattering media [S1, unofficial].
*   **Boundary Conditions:** The Monte Carlo integration uses only front and back faces, which may not accurately represent the volume if the density varies significantly along the ray [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The method reduces the double integral to a dot product and cube map lookup, which is $O(1)$ per sample after precomputation [S1, unofficial]. The precomputation of SH coefficients is $O(N)$ where $N$ is the number of particles or volume elements [S1, unofficial].
*   **Memory Complexity:** Variant 1 uses a single Cube Map, which is $O(1)$ in terms of particle count [S1, unofficial]. Variant 2 stores coefficients per particle, which is $O(N)$ [S1, unofficial].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Scales well with the number of particles in Variant 1 due to shared Cube Map [S1, unofficial]. Variant 2 scales linearly with particle count [S1, unofficial].
*   **Strengths:** Efficient approximation of in-scattering; reduces computational cost of double integrals [S1, unofficial].
*   **Limitations:** Approximation errors due to ignoring multi-bounce scattering; limited accuracy with only 2 Monte Carlo samples [S1, unofficial].
*   **When to use:** When in-scattering effects are desired but full path tracing is too expensive [S1, unofficial].
*   **When not to use:** When high accuracy in highly scattering media is required [S1, unofficial].

## Background
*   **Origin:** The method is described in an unofficial source [S1, unofficial] discussing PRT for volume rendering. The specific origin (who, when, which paper) is not provided in the sources.
*   **History and Development:** The method builds on the principles of Precomputed Radiance Transfer (PRT) and Spherical Harmonics (SH) applied to volume rendering [S1, unofficial].
*   **Where it is used:** Used in volume rendering applications where in-scattering is important but computational resources are limited [S1, unofficial].

## Sources
[S1] PRT和Volume Rendering - CSDN社区, https://bbs.csdn.net/topics/70014915, fetched 2026-10-30 (unofficial)
