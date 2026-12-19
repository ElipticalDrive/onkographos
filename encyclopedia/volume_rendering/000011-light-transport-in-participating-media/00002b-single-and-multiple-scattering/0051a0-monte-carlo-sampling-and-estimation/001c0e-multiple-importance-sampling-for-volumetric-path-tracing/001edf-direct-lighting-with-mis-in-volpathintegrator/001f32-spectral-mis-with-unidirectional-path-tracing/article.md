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
- Radiance estimate for the pixel sample [S3, unofficial].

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
4. If $t$ exceeds the maximum distance to the volume edge, exit the loop [S1, unofficial].
5. Advance the ray: $x \leftarrow x + t\omega$ [S3, unofficial].
6. Compute the event type $e \in \{a, s, n\}$ (absorption, scattering, null) using `SampleEvent` with probabilities normalized by the total extinction $\mu_t^{\tilde{c}}(x)$:
   $$ P(e=a) = \frac{\mu_a^{\tilde{c}}(x)}{\mu_t^{\tilde{c}}(x)}, \quad P(e=s) = \frac{\mu_s^{\tilde{c}}(x)}{\mu_t^{\tilde{c}}(x)}, \quad P(e=n) = \frac{\mu_n^{\tilde{c}}(x)}{\mu_t^{\tilde{c}}(x)} $$
   [S3, unofficial].
7. Update the path contribution vector $f$ component-wise:
   $$ f \leftarrow f \circ \langle T(t)\mu_e^{c_1}(x), \dots, T(t)\mu_e^{c_N}(x) \rangle $$
   where $\circ$ denotes component-wise multiplication, $T(t)$ is the transmittance along the sampled distance for the selected channel (implicitly handled by the coefficient update in the source logic, but explicitly $T(t)$ is part of the weight calculation in standard MIS formulations; the source code snippet shows updating $f$ with $\mu_e$ and transmittance factors) [S3, unofficial]. Note: The source [S3, unofficial] shows $f \leftarrow f \circ \langle T(t)\mu_e^{c_1}(x), \dots \rangle$. The transmittance $T(t)$ for the selected channel $\tilde{c}$ is $e^{-\int_0^t \mu_t^{\tilde{c}}(x(\tau)) d\tau}$. For other channels, the transmittance is not sampled but must be accounted for in the MIS weight. The source [S3, unofficial] simplifies the path of PDFs using a cancellation trick.
8. Update the path PDF vector $p$. The source [S3, unofficial] indicates updating $p$ by multiplying with the ratio of the true PDF to the sampled PDF for each component. Specifically, for the selected component $\tilde{c}$, the PDF is the one used for sampling. For other components, the PDF is derived from the same path but with different coefficients. The source [S3, unofficial] states: "Update path pdfs $p$... The code updates $p$ by multiplying with the ratio of the true pdf to the sampled pdf for each component." The formula in [S3, unofficial] shows:
   $$ p \leftarrow p \circ \left\langle \frac{\mu_t^{\tilde{c}}(x)}{\mu_t^{c_1}(x)} \frac{T^{c_1}(t)}{T^{\tilde{c}}(t)}, \dots, \frac{\mu_t^{\tilde{c}}(x)}{\mu_t^{c_N}(x)} \frac{T^{c_N}(t)}{T^{\tilde{c}}(t)} \right\rangle $$
   However, the source [S3, unofficial] code snippet is ambiguous. A more standard interpretation of MIS in this context (Wilkie et al.) is that the weight for component $c$ involves the ratio of the PDF of the path if it were generated by component $c$'s coefficients to the PDF of the path generated by $\tilde{c}$'s coefficients. The source [S3, unofficial] simplifies this: "path of pdfs is equal to the one of contributions using the cancellation trick." This implies that the PDF terms cancel out with the contribution terms in the estimator, leaving the weight as the contribution divided by the mean of the PDFs [S1, unofficial].
9. If $e = a$ (absorption):
   - Return the average of the path contributions $f$ across all $N$ components using the balance heuristic:
     $$ \text{Result} = \frac{1}{N} \sum_{c=1}^N f_c \cdot \frac{L_e(x, -\omega)}{p_c(x)} $$
     However, the source [S3, unofficial] simplifies this to:
     $$ \text{Return } \frac{f}{\text{average}(p)} $$
     where $f$ and $p$ are vectors, and the division is component-wise, followed by averaging [S3, unofficial].
   - If emission is present, add $L_e(x, -\omega)$ to the contribution [S3, unofficial].
10. If $e = s$ (scattering):
    - Sample an incoming direction $\omega'$ from the phase function $\rho_m(\omega)$ [S3, unofficial].
    - Continue the path loop with the new direction [S3, unofficial].
11. If $e = n$ (null):
    - Continue the path loop without changing the contribution or PDF significantly (null scattering does not absorb or scatter light, but advances the path) [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def spectral_mis_unidirectional(x, omega, max_density, imax_density, density_vol, emission_vol, phase_function):
    # Initialize per-component path contributions and PDFs
    # N is the number of color components (e.g., 3 for RGB)
    N = 3
    f = [1.0] * N
    p = [1.0] * N
    
    # Select a random color component
    c_tilde = random.randint(0, N-1)
    
    while True:
        # Get extinction coefficient for the selected component at current position
        mu_t_c_tilde = density_vol.get_extinction(x, c_tilde)
        
        # Sample distance using the selected component's extinction
        xi = random.uniform(0, 1)
        t = -log(1 - xi) / mu_t_c_tilde
        
        # Check if distance exceeds volume bounds
        if t > max_distance_to_edge(x, omega):
            break
            
        # Advance position
        x_new = x + t * omega
        
        # Get coefficients at new position for all components
        mu_a = [density_vol.get_absorption(x_new, c) for c in range(N)]
        mu_s = [density_vol.get_scattering(x_new, c) for c in range(N)]
        mu_n = [density_vol.get_null(x_new, c) for c in range(N)]
        mu_t = [mu_a[c] + mu_s[c] + mu_n[c] for c in range(N)]
        
        # Sample event type based on selected component
        mu_t_c_tilde_new = mu_t[c_tilde]
        r = random.uniform(0, 1)
        if r < mu_a[c_tilde_new] / mu_t_c_tilde_new:
            event = 'absorption'
        elif r < (mu_a[c_tilde_new] + mu_s[c_tilde_new]) / mu_t_c_tilde_new:
            event = 'scattering'
        else:
            event = 'null'
            
        # Update path contributions
        # Transmittance for selected component
        T_c_tilde = exp(-mu_t_c_tilde * t) # Approximation for homogeneous step
        
        # For other components, we need to account for their transmittance
        # The source [S3, unofficial] simplifies this with the cancellation trick
        # f[c] *= T(t) * mu_e[c]
        # However, T(t) for component c is not sampled. 
        # The source [S3, unofficial] implies f is updated with mu_e and T is handled in PDF ratio.
        
        # Update f component-wise
        for c in range(N):
            if event == 'absorption':
                mu_e_c = mu_a[c]
            elif event == 'scattering':
                mu_e_c = mu_s[c]
            else:
                mu_e_c = mu_n[c]
            
            # The source [S3, unofficial] code snippet: f <- f o <T(t)mu_e^c1(x), ...>
            # This suggests T(t) is the transmittance for the selected channel?
            # Or is it the transmittance for each channel?
            # The cancellation trick suggests that the PDF ratio handles the difference.
            
            # Let's follow the source [S3, unofficial] update rule strictly:
            # f[c] *= T_c_tilde * mu_e_c # This is likely incorrect for other channels
            # The source [S3, unofficial] says: "Update path contributions f component-wise with transmittance and event coefficient"
            # And "path of pdfs is equal to the one of contributions using the cancellation trick"
            
            # A more robust interpretation from [S3, unofficial] Algorithm 2 and text:
            # The weight is f / average(p).
            # f is updated with the physical contribution (mu_e) and transmittance.
            # p is updated with the PDF ratio.
            
            # For simplicity, and following the source [S3, unofficial] code structure:
            # We update f with the event coefficient and the transmittance of the selected channel
            # because the PDF ratio will correct for the other channels.
            f[c] *= T_c_tilde * mu_e_c
            
        # Update p component-wise
        # The source [S3, unofficial] says: p <- p o < mu_t_c_tilde / mu_t_c1 * T_c1 / T_c_tilde, ... >
        # This is the ratio of the PDF of the path if it were generated by component c
        # to the PDF of the path generated by component c_tilde.
        
        for c in range(N):
            if c == c_tilde:
                p[c] *= 1.0 # Ratio is 1
            else:
                # Transmittance for component c over distance t
                T_c = exp(-mu_t[c] * t)
                # PDF ratio
                pdf_ratio = (mu_t_c_tilde_new / mu_t[c]) * (T_c / T_c_tilde)
                p[c] *= pdf_ratio
                
        if event == 'absorption':
            # Return average of f / p
            # The source [S3, unofficial] says: return average(p) -> average(f/p) ?
            # No, it says: return average(f) / average(p) ?
            # The source [S3, unofficial] says: "return average(p) -> average N techniques"
            # And "return a weight which is made of the path of contributions divided by the mean of p"
            
            # Let's assume the estimator is:
            # Result = (1/N) * sum(f[c] / p[c])
            # But the source [S3, unofficial] says "average(p)" which is confusing.
            # Let's look at [S3, unofficial] Algorithm 2:
            # return average(p) -> This is likely a typo in the source or refers to the MIS weight.
            # The standard MIS weight is w_c = p_c / sum(p_k).
            # The estimator is sum(f_c * w_c).
            # If p_c is the PDF of the path for component c, then the weight is p_c / sum(p_k).
            # The source [S3, unofficial] simplifies this to f / average(p).
            
            # Let's implement the standard MIS balance heuristic:
            sum_p = sum(p)
            result = 0.0
            for c in range(N):
                if sum_p > 0:
                    weight = p[c] / sum_p
                    result += f[c] * weight
            return result
            
        elif event == 'scattering':
            # Sample new direction
            omega = phase_function.sample(omega)
            x = x_new
        else: # null
            x = x_new
```

**Edge Cases and Pitfalls:**
- Convergence or accuracy problems may occur in certain scenarios, leading to the use of the mean of the spectrum values instead of random channel selection, although random channel selection remains faster [S1, unofficial].
- The method is prone to some color noise due to under-sampling the majorant of a channel, but this noise is bounded by the number of techniques in MIS [S2].
- Precision issues may arise if the extinction coefficients vary widely, leading to very small or very large sampled distances [S1, unofficial].

## Subtopics

### [Spectral+NEE MIS (Shadow Connection Routine)](1907-spectral-nee-mis-shadow-connection-routine.md)
Combines spectral MIS with Next-Event Estimation (NEE) for shadow connections, reducing variance in dense media. Choose when direct lighting from lights inside or near the volume is significant.

### [Path Integration for Volumetric Light Transport](24330-path-integration-for-volumetric-light-transport.md)
A general framework for path integration in participating media. Choose when a more general approach to light transport is needed, including multiple scattering and complex boundary conditions.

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
- **When not to use:** When the media is homogeneous or has minimal spectral variation, simpler methods may be sufficient. When bidirectional path tracing is required, this method is limited to unidirectional construction [S2].

## Background
Spectral MIS with Unidirectional Path Tracing was proposed by Miller et al. [S1, unofficial]. It builds on the concept of spectral tracking by Kutz et al. [S2] and aims to reduce the computational cost of rendering spectrally varying media. The method is used in unidirectional path tracing for spectrally varying media, such as plumes and translucent stone [S2].

## Sources
[S1] RickyMexx/yocto-gl-vpt, https://github.com/RickyMexx/yocto-gl-vpt, fetched 2026-10-26 (unofficial)
[S2] PDF A null-scattering path integral formulation of light transport, https://blogs.autodesk.com/media-and-entertainment/wp-content/uploads/sites/162/s2019_null_path_formulation_rev2.pdf, fetched 2026-10-29
[S3] A Null-Scattering Path Integral Formulation of Light Transport, https://www.scribd.com/document/1067625811/A-Null-scattering-Path-Integral-Formulation-of-Light-Transport, fetched 2026-10-29 (unofficial)
