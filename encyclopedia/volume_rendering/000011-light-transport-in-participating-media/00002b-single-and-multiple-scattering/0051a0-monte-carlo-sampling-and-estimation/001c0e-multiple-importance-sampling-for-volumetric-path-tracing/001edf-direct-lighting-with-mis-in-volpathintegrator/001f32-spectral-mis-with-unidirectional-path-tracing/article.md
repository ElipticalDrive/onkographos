# Spectral MIS with Unidirectional Path Tracing

Also called: Spectral MIS, Spectral tracking MIS, Unidirectional Spectral MIS

## Overview
Spectral MIS with Unidirectional Path Tracing is a volumetric path tracing method that renders spectrally varying media by combining per-channel sampling strategies via Multiple Importance Sampling (MIS) [S2]. It solves the problem of high computational cost and color noise inherent in previous methods: independent tracking suffers from color noise, while spectral tracking requires a conservative global majorant that leads to excessive medium lookups [S2]. Unlike its siblings, it avoids the global bounding majorant by using unidirectional path construction with per-component MIS weights, reducing the number of expensive medium lookups while maintaining low color noise [S3, unofficial].

## How it works
**Inputs:**
- Volume density grid (e.g., OpenVDB) with scalar density values [S1, unofficial].
- Spectral extinction coefficients $\mu_t^c(x)$ for each color component $c \in \{1, \dots, N\}$ (typically RGB, so $N=3$) [S3, unofficial].
- Spectral absorption $\mu_a^c(x)$, scattering $\mu_s^c(x)$, and null $\mu_n^c(x)$ coefficients [S3, unofficial].
- Maximum density of the volume `max_density` [S1, unofficial].
- Inverse maximum density `imax_density` [S1, unofficial].
- Phase function $\rho_m(\omega)$ [S3, unofficial].
- Emission $L_e$ [S3, unofficial].

**Outputs:**
- Per-component path contributions and final radiance estimate for the pixel sample [S3, unofficial].

**Data Structures:**
- Path contribution vector $f \in \mathbb{R}^N$, initialized to $\langle 1, \dots, 1 \rangle$ [S3, unofficial].
- Path PDF vector $p \in \mathbb{R}^N$, initialized to $\langle 1, \dots, 1 \rangle$ [S3, unofficial].
- Selected color component index $\tilde{c} \in \{1, \dots, N\}$ [S3, unofficial].

**Parameters:**
- `max_density`: Computed as `density_vol->max_voxel * object->density_mult` [S1, unofficial].
- `imax_density`: `1.0f / max_density` [S1, unofficial].
- Per-channel sampling majorants can be set arbitrarily; spectral tracking is the special case where all components use the same bounding majorant [S2].

**Steps:**
1. Initialize per-component path contributions $f$ and path PDFs $p$ to vectors of ones of size $N$ [S3, unofficial].
2. Select a random color component $\tilde{c}$ uniformly from $\{1, \dots, N\}$ [S3, unofficial].
3. Sample a medium interaction distance $t$ using the extinction coefficient of the selected component $\tilde{c}$:
   $$ t = -\frac{\ln(1-\xi)}{\mu_t^{\tilde{c}}(x)} $$
   where $\xi \in [0, 1)$ is a uniform random number [S3, unofficial].
4. If $t$ exceeds the distance to the volume edge, exit the loop [S1, unofficial].
5. Advance the ray: $x \leftarrow x + t\omega$ [S3, unofficial].
6. Compute the event type $e \in \{a, s, n\}$ (absorption, scattering, null) using `SampleEvent` with probabilities normalized by the total extinction $\mu_t^{\tilde{c}}(x)$:
   $$ P(e=a) = \frac{\mu_a^{\tilde{c}}(x)}{\mu_t^{\tilde{c}}(x)}, \quad P(e=s) = \frac{\mu_s^{\tilde{c}}(x)}{\mu_t^{\tilde{c}}(x)}, \quad P(e=n) = \frac{\mu_n^{\tilde{c}}(x)}{\mu_t^{\tilde{c}}(x)} $$
   [S3, unofficial].
7. Update the path contribution vector $f$ component-wise:
   $$ f \leftarrow f \circ \langle T(t)\mu_e^{c_1}(x), \dots, T(t)\mu_e^{c_N}(x) \rangle $$
   where $\circ$ denotes component-wise multiplication and $T(t)$ is the transmittance along the sampled distance for each channel [S3, unofficial].
8. Update the path PDF vector $p$. The source indicates updating $p$ by multiplying with the ratio of the true PDF to the sampled PDF for each component:
   $$ p \leftarrow p \circ \left\langle \frac{\mu_t^{\tilde{c}}(x)}{\mu_t^{c_1}(x)} \frac{T^{c_1}(t)}{T^{\tilde{c}}(t)}, \dots, \frac{\mu_t^{\tilde{c}}(x)}{\mu_t^{c_N}(x)} \frac{T^{c_N}(t)}{T^{\tilde{c}}(t)} \right\rangle $$
   [S3, unofficial]. For the selected component $\tilde{c}$, the PDF ratio is $1$ [S3, unofficial].
9. If $e = a$ (absorption):
   - Return the average of the path contributions divided by the mean of the PDFs across all $N$ components using the balance heuristic:
     $$ \text{Result} = \frac{1}{N} \sum_{c=1}^N \frac{f_c}{p_c} $$
     [S3, unofficial]. If emission is present, multiply by $L_e(x, -\omega)$ [S3, unofficial].
10. If $e = s$ (scattering):
    - Sample a new direction $\omega$ from the phase function $\rho_m(\omega)$ and continue the path loop [S3, unofficial].
11. If $e = n$ (null):
    - Continue the path loop, advancing the position to $x$ [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def spectral_mis_unidirectional(x, omega, max_density, imax_density, density_vol, emission_vol, phase_function):
    N = 3  # Number of color components (e.g., RGB)
    f = [1.0] * N
    p = [1.0] * N
    
    c_tilde = random.randint(0, N - 1)
    
    while True:
        mu_t_ct = density_vol.get_extinction(x, c_tilde)
        xi = random.uniform(0, 1)
        t = -math.log(1 - xi) / mu_t_ct
        
        t_max = compute_distance_to_boundary(x, omega)
        if t >= t_max:
            break
            
        x_new = x + t * omega
        
        mu_a = [density_vol.get_absorption(x_new, c) for c in range(N)]
        mu_s = [density_vol.get_scattering(x_new, c) for c in range(N)]
        mu_n = [density_vol.get_null(x_new, c) for c in range(N)]
        mu_t = [mu_a[c] + mu_s[c] + mu_n[c] for c in range(N)]
        
        r = random.uniform(0, 1)
        if r < mu_a[c_tilde] / mu_t[c_tilde]:
            event = 'absorption'
            mu_e = mu_a
        elif r < (mu_a[c_tilde] + mu_s[c_tilde]) / mu_t[c_tilde]:
            event = 'scattering'
            mu_e = mu_s
        else:
            event = 'null'
            mu_e = mu_n
            
        T = [math.exp(-mu_t[c] * t) for c in range(N)]
        T_ct = T[c_tilde]
        
        for c in range(N):
            f[c] *= T[c] * mu_e[c]
            
        for c in range(N):
            if c == c_tilde:
                p[c] *= 1.0
            else:
                p[c] *= (mu_t[c_tilde] / mu_t[c]) * (T[c] / T_ct)
                
        if event == 'absorption':
            result = [f[c] / p[c] for c in range(N)]
            if emission_vol:
                L_e = emission_vol.get_emission(x_new, -omega)
                result = [r_val * L_e for r_val in result]
            return result + [1.0]
            
        elif event == 'scattering':
            omega = phase_function.sample(omega)
            x = x_new
        else: # null
            x = x_new

def compute_distance_to_boundary(origin, direction):
    # Simplified ray-box intersection returning distance to exit
    # Assumes a unit cube centered at origin for demonstration
    t_min = float('inf')
    for i in range(3):
        if abs(direction[i]) > 1e-8:
            t1 = (-0.5 - origin[i]) / direction[i]
            t2 = (0.5 - origin[i]) / direction[i]
            t_min = min(t_min, max(t1, t2))
        else:
            if origin[i] < -0.5 or origin[i] > 0.5:
                return float('inf')
    return t_min
```

**Edge Cases and Pitfalls:**
- Convergence or accuracy problems may occur in certain scenarios, leading the authors to use the mean of the spectrum values instead of random channel selection, although random channel selection remains faster [S1, unofficial].
- The method is prone to some color noise due to under-sampling the majorant of a channel, but this noise is bounded by the number of techniques in MIS [S2].
- Precision issues may arise if the extinction coefficients vary widely, leading to very small or very large sampled distances [G].

## Operating characteristics
- **Time Complexity:** $O(S \cdot L \cdot N)$, where $S$ is the number of samples, $L$ is the average path length, and $N$ is the number of color components. The method reduces the number of medium lookups compared to spectral tracking by avoiding the global majorant [S3, unofficial].
- **Memory Complexity:** $O(N)$ per path for storing contributions and PDFs [S3, unofficial].
- **Measured Performance:**
  - In the left plume (high density, low albedo green channel), Spectral MIS achieved RMSE: 0.047 and LTUV: 4.12M lookups, outperforming Spectral tracking (RMSE: 0.055, LTUV: 5.82M) and Independent tracking (RMSE: 0.077, LTUV: 11.5M) [S3, unofficial].
  - In the right plume (similar spectral variation), Spectral MIS achieved RMSE: 0.029 and LTUV: 1.09M lookups, outperforming Spectral tracking (RMSE: 0.035, LTUV: 1.51M) [S3, unofficial].
  - In the malachite material, Spectral MIS achieved RMSE: 0.032 and LTUV: 0.56M lookups, outperforming Spectral tracking (RMSE: 0.042, LTUV: 2.85M) [S3, unofficial].
- **Strengths:** Reduces color noise compared to independent tracking and reduces computational cost (medium lookups) compared to spectral tracking [S3, unofficial].
- **Limitations:** Prone to some color noise due to under-sampling the majorant of a channel [S2]. May have convergence issues in certain scenarios [S1, unofficial].
- **When to use:** When rendering spectrally varying media with significant spectral variation, such as plumes or translucent stone, and when computational efficiency is a concern [S2].
- **When not to use:** When the media is homogeneous or has minimal spectral variation, simpler methods may be sufficient [G]. When bidirectional path tracing is required, this method is limited to unidirectional construction [S2].

## Background
Spectral MIS with Unidirectional Path Tracing was proposed by Miller et al. [S1, unofficial]. It builds on the concept of spectral tracking by Kutz et al. [S2] and aims to reduce the computational cost of rendering spectrally varying media. The method is used in unidirectional path tracing for spectrally varying media, such as plumes and translucent stone [S2].

## Sources
[S1] RickyMexx/yocto-gl-vpt, https://github.com/RickyMexx/yocto-gl-vpt, fetched 2026-10-26 (unofficial)
[S2] PDF A null-scattering path integral formulation of light transport, https://blogs.autodesk.com/media-and-entertainment/wp-content/uploads/sites/162/s2019_null_path_formulation_rev2.pdf, fetched 2026-10-29
[S3] A Null-Scattering Path Integral Formulation of Light Transport, https://www.scribd.com/document/1067625811/A-Null-scattering-Path-Integral-Formulation-of-Light-Transport, fetched 2026-10-29 (unofficial)
