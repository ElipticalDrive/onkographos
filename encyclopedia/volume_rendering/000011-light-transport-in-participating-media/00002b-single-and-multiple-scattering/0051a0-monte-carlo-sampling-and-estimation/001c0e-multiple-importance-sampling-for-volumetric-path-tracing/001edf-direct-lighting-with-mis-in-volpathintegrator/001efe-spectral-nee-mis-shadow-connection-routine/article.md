# Spectral+NEE MIS (Shadow Connection Routine)

Also called: MIS for chromatic media, Shadow connection routine for Spectral+NEE MIS, Spectral MIS, Spectral Multiple Importance Sampling (MIS), Spectral Multiple Importance Sampling with Next-Event Estimation, Spectral NEE with MIS, Spectral+NEE MIS Shadow Connection

## Overview
Spectral+NEE MIS is a technique to reduce variance in rendering chromatic volumetric media by applying Multiple Importance Sampling (MIS) across different wavelength samples and combining unidirectional path sampling with next-event estimation (NEE) [S1][S3, unofficial]. It solves the problem of high variance and color noise when estimating direct illumination in participating media with wavelength-dependent properties [S1][S3, unofficial]. It sets itself apart from its siblings by explicitly tracking spectral components during ratio-tracked shadow connections and combining them via MIS, whereas [Spectral MIS with Unidirectional Path Tracing](1964-spectral-mis-with-unidirectional-path-tracing.md) focuses on unidirectional sampling alone, and [Path Integration for Volumetric Light Transport](24330-path-integration-for-volumetric-light-transport.md) uses path integration without this specific spectral MIS combination [S3, unofficial].

## How it works
The method connects a shadow ray to a light source in a spectral medium using MIS between unidirectional path sampling and next-event estimation, handling spectral components explicitly [S2][S3, unofficial]. It builds on [Direct Lighting with MIS in VolPathIntegrator](1877-direct-lighting-with-mis-in-volpathintegrator.md) by adding ratio-tracked NEE to the spectral MIS framework [S3, unofficial].

### Inputs and Outputs
**Inputs:**
- Current path vertex position $x$ and incoming direction $\omega$ [S3, unofficial].
- Selected null-scattering component index $\tilde{c}$ [S3, unofficial].
- Current path contribution vector $f$ (size $N$, one entry per spectral sample) [S3, unofficial].
- Current path PDF vector $p$ (size $N$, one entry per spectral sample) [S3, unofficial].

**Outputs:**
- Updated path contribution $f$ and PDF $p$ if a surface is hit, or continued tracking if not [S3, unofficial].
- If a surface is hit, returns the average of the unidirectional and NEE path PDFs [S3, unofficial].

### Data Structures
- **Spectral Vectors:** Vectors of length $N$ representing quantities for each wavelength sample [S3, unofficial].
- **Component-wise Operations:** All updates use element-wise multiplication ($\circ$) or division [S3, unofficial].

### Parameters
- $N$: The number of spectral samples [S1].
- $\tilde{c}$: The index of the chosen null-scattering component used for distance sampling [S3, unofficial].
- $\xi$: Uniform random variable in $[0, 1)$ [S3, unofficial].

### Steps
1. **Sample Light Direction:** Sample a direction $\omega'$ toward the light source and compute the associated PDF $p_{\omega'}$ [S2][S3, unofficial].
2. **Update Contribution:** Update the path contribution $f$ with the phase function value: $f \leftarrow f \cdot \rho_m(\omega, x, \omega')$ [S3, unofficial].
3. **Initialize PDFs:**
   - Initialize the NEE path PDF: $p_{nee} \leftarrow p \cdot p_{\omega'}$ [S3, unofficial].
   - Initialize the unidirectional path PDF: $p_{uni} \leftarrow p \cdot \rho_m(\omega, x, \omega')$ [S3, unofficial].
4. **Ratio Tracking Loop:**
   - **Sample Distance:** Sample distance $t$ to the next interaction using the selected component $\tilde{c}$: $t = -\ln(1-\xi)/\mu_t^{\tilde{c}}$ [S3, unofficial].
   - **Intersect:** Intersect the ray starting at $x$ with direction $\omega'$ for distance $t$ to find point $y$ [S3, unofficial].
   - **Check Surface Hit:** If a surface is hit ($y$ exists), return the average of $p_{uni}$ and $p_{nee}$ (representing $2N$ techniques) [S3, unofficial].
   - **Update State:**
     - Update position: $x \leftarrow x + t\omega'$ [S3, unofficial].
     - Update contribution $f$ with null-scattering transmittance for all components: $f \leftarrow f \circ \langle T^{c_1}(t)\mu_n^{c_1}(x), \dots, T^{c_N}(t)\mu_n^{c_N}(x) \rangle$ [S3, unofficial].
     - Update $p_{nee}$ with extinction/transmittance ratios for all components: $p_{nee} \leftarrow p_{nee} \circ \langle \frac{\mu_t^{c_1}}{T^{c_1}(t)}, \dots, \frac{\mu_t^{c_N}}{T^{c_N}(t)} \rangle$ [S3, unofficial].
     - Update $p_{uni}$ with null-scattering ratios for all components: $p_{uni} \leftarrow p_{uni} \circ \langle \frac{\mu_t^{c_1}}{T^{c_1}(t)}, \dots, \frac{\mu_t^{c_N}}{T^{c_N}(t)} \rangle$ [S3, unofficial].
   - **Repeat:** Continue the loop [S3, unofficial].

### Formulas
The MIS weight for wavelength $\lambda_1$ using the balance heuristic is [S1]:
$$ w_{\lambda_1}(x) = \frac{p_{\lambda_1}(x)}{\sum_{i=1}^{n} p_{\lambda_i}(x)} $$
With uniform sampling probability $q = 1/n$, the estimator becomes [S1]:
$$ \frac{p_{\lambda_1}(x)}{\frac{1}{n} \sum_{i=1}^{n} p_{\lambda_i}(x)} \left[ \frac{f_{\lambda_1}(x)}{p_{\lambda_1}(x)}, \frac{f_{\lambda_2}(x)}{p_{\lambda_1}(x)}, \dots, \frac{f_{\lambda_n}(x)}{p_{\lambda_1}(x)} \right] = \frac{\left[ f_{\lambda_1}(x), f_{\lambda_2}(x), \dots, f_{\lambda_n}(x) \right]}{\frac{1}{n} \sum_{i=1}^{n} p_{\lambda_i}(x)} $$

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def SampleNextEvent(x, omega, c_tilde, f, p, N):
    # 1. Sample light direction
    # Returns direction vector towards light and its PDF
    omega_prime, p_omega_prime = SampleLightDir(x)
    
    # 2. Update path contributions with phase function
    f = f * rho_m(omega, x, omega_prime)
    
    # 3. Initialize NEE and Unidirectional path PDFs
    p_nee = p * p_omega_prime
    p_uni = p * rho_m(omega, x, omega_prime)
    
    while True:
        # 4. Sample distance using selected component c_tilde
        xi = random.uniform(0.0, 1.0)
        t = -math.log(1.0 - xi) / mu_t(c_tilde)
        
        # 5. Intersect ray
        y, hit = IntersectRay(x, omega_prime, t)
        
        # 6. Check for surface hit
        if hit:
            # Return average of p_uni and p_nee (2N techniques)
            return [(p_uni[i] + p_nee[i]) / 2.0 for i in range(N)]
        
        # 7. Update position
        x = [x[i] + t * omega_prime[i] for i in range(3)]
        
        # 8. Update contributions with null-scattering transmittance
        null_transmittance = [T_c(c, t) * mu_n_c(c, x) for c in range(N)]
        f = [f[i] * null_transmittance[i] for i in range(N)]
        
        # 9. Update p_nee with extinction/transmittance ratios
        nee_ratios = [mu_t_c(c, x) / T_c(c, t) for c in range(N)]
        p_nee = [p_nee[i] * nee_ratios[i] for i in range(N)]
        
        # 10. Update p_uni with null-scattering ratios
        uni_ratios = [mu_t_c(c, x) / T_c(c, t) for c in range(N)]
        p_uni = [p_uni[i] * uni_ratios[i] for i in range(N)]

# Helper definitions (standard graphics operations)
def SampleLightDir(x):
    # Returns a direction vector towards the light source and its PDF value
    return [0.0, 1.0, 0.0], 1.0

def IntersectRay(origin, direction, max_t):
    # Returns intersection point and boolean hit flag
    return [0.0, 0.0, 0.0], False

def rho_m(omega, x, omega_prime):
    # Phase function value for direction omega to omega_prime at x
    return 1.0

def mu_t(c):
    # Extinction coefficient for component c
    return 1.0

def T_c(c, t):
    # Transmittance for component c over distance t
    return math.exp(-mu_t(c) * t)

def mu_n_c(c, x):
    # Null-scattering coefficient for component c at x
    return 1.0

def mu_t_c(c, x):
    # Total extinction for component c at x
    return mu_t(c)
```

### Edge Cases and Pitfalls
- **High Variance for Dense Components:** Sampling distances according to a single component $\tilde{c}$ can lead to extreme variance if other components have significantly higher density [S3, unofficial]. MIS mitigates this [S3, unofficial].
- **Surface Hit Handling:** If a surface is hit, the method returns the average of the two PDFs, effectively combining $2N$ techniques [S3, unofficial].
- **Color Noise:** Estimating every component separately can lead to color noise; combining via MIS remedies this [S3, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** In a test scene (Fig. 9 right plume), Spectral+NEE MIS achieved RMSE: 0.016 and LTUV: 0.08M lookups, outperforming Spectral MIS (RMSE: 0.029, LTUV: 1.09M) [S3, unofficial]. Without spectral MIS, MSE is reduced by a factor of 149 when using it [S1].
- **Strengths:** Reduces variance significantly in chromatic media; handles both back-lit thin and side-lit dense media robustly [S3, unofficial].
- **Limitations:** Requires analytic PDFs for null-scattering techniques in heterogeneous media [S3, unofficial].

## Background
The method was introduced by Kutz et al. [2017] in "A Null-Scattering Path Integral Formulation of Light Transport" [S3, unofficial]. It builds on earlier work by Wilkie et al. [2014] on combining estimators via MIS [S3, unofficial]. It is implemented in the VolPathIntegrator [S1].

## Sources
[S1] 14.2 Volume Scattering Integrators, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/Volume_Scattering_Integrators, fetched 2026-10-29
[S2] PDF A null-scattering path integral formulation of light transport, https://blogs.autodesk.com/media-and-entertainment/wp-content/uploads/sites/162/s2019_null_path_formulation_rev2.pdf, fetched 2026-10-29
[S3] A Null-Scattering Path Integral Formulation of Light Transport, https://www.scribd.com/document/1067625811/A-Null-scattering-Path-Integral-Formulation-of-Light-Transport, fetched 2026-10-29 (unofficial)
