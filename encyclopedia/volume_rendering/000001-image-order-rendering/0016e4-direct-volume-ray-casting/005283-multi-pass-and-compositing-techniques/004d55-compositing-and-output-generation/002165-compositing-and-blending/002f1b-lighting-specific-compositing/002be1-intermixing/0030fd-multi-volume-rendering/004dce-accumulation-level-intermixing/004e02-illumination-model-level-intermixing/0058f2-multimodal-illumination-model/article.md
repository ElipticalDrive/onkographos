# Multimodal Illumination Model


## Overview
The Multimodal Illumination Model is an extension of the standard volume rendering integral that incorporates multiple data modalities by treating single- and multi-volumes as mixed media with different compounds, utilizing accumulation-level intermixing [S1, unofficial]. It sets itself apart from standard single-modality illumination by explicitly summing absorption and scattering contributions across $n$ distinct modalities within the radiance transfer equation, allowing for physically consistent lighting of heterogeneous volumetric data [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Inputs:**
    *   $n$: The number of modalities minus 1, used in summations over modalities [S1, unofficial].
    *   $x_e$: The eye point (camera position) where radiance is measured [S1, unofficial].
    *   $\vec{\tilde{u}}_o$: The outgoing direction towards the eye [S1, unofficial].
    *   $x_l$: The exit point where the ray along direction $-\vec{\tilde{u}}_o$ leaves the volume [S1, unofficial].
    *   $s_i(x)$: A function sampling the intensities of modality $i$ at position $x$ [S1, unofficial].
    *   $\tau(s_i(x))$: The absorption coefficient for modality $i$ at location $x$ [S1, unofficial].
    *   $\iota(s_k(x))$: The radiance emitted from position $x$ for modality $k$ [S1, unofficial].
    *   $g$: The anisotropy parameter of the Henyey-Greenstein phase function [S1, unofficial].
*   **Outputs:**
    *   $I(x_e, \vec{\tilde{u}}_o)$: The final radiance reaching the eye point in direction $\vec{\tilde{u}}_o$ [S1, unofficial].

**Data Structures**
The method assumes access to scalar fields $s_i(x)$ for each modality $i \in \{0, \dots, n\}$ and derived absorption/emission coefficients [S1, unofficial].

**Formulas**
The total radiance $I(x_e, \vec{\tilde{u}}_o)$ is computed as [S1, unofficial]:

$$
I(x_e, \vec{\tilde{u}}_o) = T(x_l, x_e) \cdot I(x_l, \vec{\tilde{u}}_o) + \int_{x_l}^{x_e} T(x_0, x_e) \sum_{i=0}^{n} \tau(s_i(x_0)) \rho_i(x_0, \vec{\tilde{u}}_o) \, dx_0
$$

Where:
*   $T(x_0, x_1)$ is the extinction between two points $x_0$ and $x_1$, accounting for multiple modalities [S1, unofficial]:
    $$
    T(x_0, x_1) = e^{-\int_{x_0}^{x_1} \sum_{i=0}^{n} \tau(s_i(x)) \, dx}
    $$
*   $\rho_j(x, \vec{\tilde{u}}_o)$ is the scattering term for modality $j$ at $x$ towards $\vec{\tilde{u}}_o$, incorporating illumination computation [S1, unofficial]:
    $$
    \rho_j(x, \vec{\tilde{u}}_o) = \int_{\Omega} \phi(s_j(x), \vec{\tilde{u}}_i, \vec{\tilde{u}}_o) T(x_l, x) I(x_l, \vec{\tilde{u}}_i) \, d\vec{\tilde{u}}_i + \int_{\Omega} \int_{x_l}^{x} T(x_0, x) \sum_{k=0}^{n} \tau(s_k(x_0)) \iota(s_k(x_0)) \, dx_0 \, d\vec{\tilde{u}}_i
    $$
*   $\phi(s_j(x), \vec{\tilde{u}}_i, \vec{\tilde{u}}_o)$ is the scattering function at $x$, which is linearly dependent on the gradient magnitude [S1, unofficial]:
    *   For low magnitude gradients, it uses the Henyey-Greenstein phase function with anisotropy parameter $g$ [S1, unofficial].
    *   For higher magnitude gradients, it uses standard gradient-based volume shading [S1, unofficial].
    *   The response is linearly interpolated between these two regimes [S1, unofficial].

**Steps**
1.  Given ray origin $x_e$ and direction $\vec{\tilde{u}}_o$, trace backwards along $-\vec{\tilde{u}}_o$ to find the exit point $x_l$ where the ray leaves the volume [S1, unofficial].
2.  For each sample point $x_0$ along the ray from $x_l$ to $x_e$, compute the extinction $T(x_0, x_e)$ using the exponential of the integrated absorption across all $n+1$ modalities [S1, unofficial].
3.  For each sample point $x_0$ and modality $i$, compute the scattering term $\rho_i(x_0, \vec{\tilde{u}}_o)$ by integrating over incoming light directions $\Omega$ [S1, unofficial].
4.  Within the scattering integral, evaluate the scattering function $\phi$, which linearly interpolates between the Henyey-Greenstein phase function (for low gradient magnitudes) and standard gradient-based volume shading (for high gradient magnitudes) [S1, unofficial].
5.  Combine the transmitted background radiance $I(x_l, \vec{\tilde{u}}_i)$ and the emitted radiance $\iota(s_k(x_0))$ within the scattering integral, weighted by extinction and absorption [S1, unofficial].
6.  Integrate the product of extinction, absorption, and scattering terms across all modalities along the ray from $x_l$ to $x_e$ to obtain the final radiance $I(x_e, \vec{\tilde{u}}_o)$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_multimodal_radiance(ray_origin, ray_direction, volume_bounds, modalities, g, num_samples):
    # 1. Find exit point xl by tracing backwards along -ray_direction
    xl = trace_ray_backwards(ray_origin, -ray_direction, volume_bounds)
    
    total_radiance = 0.0
    dx = (ray_origin - xl).length() / num_samples
    
    for i in range(num_samples):
        x0 = xl + ray_direction * (i * dx)
        
        # 2. Compute extinction T(x0, xe)
        # T(x0, xe) = exp(-integral of sum(tau) from x0 to xe)
        # Approximated by summing absorption along the remaining ray segment
        remaining_dist = (ray_origin - x0).length()
        integrated_absorption = 0.0
        for m in modalities:
            integrated_absorption += m.absorption * remaining_dist
        T_x0_xe = math.exp(-integrated_absorption)
        
        # 3-5. Compute scattering term rho_i for each modality
        rho_sum = 0.0
        for m in modalities:
            # Evaluate scattering function phi (linear interpolation based on gradient magnitude)
            phi = interpolate_scattering(m.gradient_magnitude, g)
            
            # Background radiance term: T(xl, x0) * I(xl, u_i)
            # Approximated by precomputed background radiance at xl
            bg_term = T_x0_xe * background_radiance_at(xl, ray_direction)
            
            # Emitted radiance term: integral of T(x0, x) * tau * iota dx
            # Approximated by local emission weighted by extinction
            emitted_term = m.emission * T_x0_xe
            
            # Combine terms and integrate over light directions (simplified to single dominant direction for discrete step)
            rho_i = phi * (bg_term + emitted_term)
            rho_sum += m.absorption * rho_i
            
        # 6. Integrate along the ray
        total_radiance += T_x0_xe * rho_sum * dx
        
    return total_radiance
```

**Parameters**
*   $g$: Anisotropy parameter for Henyey-Greenstein. Manually adapted [S1, unofficial].
*   Gradient-based shading intensities: Manually adapted [S1, unofficial].
*   Fixed values are noted as capable of obtaining convincing results, but specific defaults are not provided [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Performance:** Solving the scattering integral (Equation 2) for every sample point $x$ during rendering with multiple modalities results in a massive increase in necessary computation time, often making interactive experience impossible [S1, unofficial].
*   **Gradient Interpolation:** The choice of threshold for "low" vs "high" magnitude gradients affects the visual result and must be tuned [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** High. The method involves nested integrals over space and light directions for multiple modalities [S1, unofficial]. The source explicitly states that solving the full equations for multiple modalities makes interactive frame rates impossible due to the massive increase in computation time [S1, unofficial].
*   **Memory Complexity:** Not given in the sources. The text mentions a general trade-off in volumetric illumination algorithms between memory complexity and rendering speed, but does not specify the memory footprint of this specific model [S1, unofficial].
*   **Strengths:** Physically consistent illumination for heterogeneous multi-modal data; reduces sampling costs by minimizing the number of sampling operations, though order-dependence of the sampling operation remains a major computational issue [S1, unofficial].
*   **Limitations:** Computationally prohibitive for interactive rendering when using the full multi-modality scattering integral [S1, unofficial].
*   **When to use:** When high-quality, physically based illumination of multi-modal volumetric data is required and interactive speed is not a constraint [S1, unofficial].

## Background
The Multimodal Illumination Model extends the standard volume rendering integral to handle multiple data modalities as mixed media [S1, unofficial]. It builds on the single scattering model proposed by Max and Max and Chen [S1, unofficial]. The approach is based on the observation that single- and multi-volumes can be treated as mixed media with different compounds, a concept identified by Cai and Sakas [S1, unofficial]. The method focuses on accumulation-level intermixing as a general strategy to intermix illumination with opacity and intensity [S1, unofficial].

## Sources
[S1] Multimodal Volume Illumination, https://www.uni-ulm.de/fileadmin/website_uni_ulm/iui.inst.100/institut/Papers/viscom/2015/sunden15multimodal.pdf, fetched 2026-10-29 (unofficial)
