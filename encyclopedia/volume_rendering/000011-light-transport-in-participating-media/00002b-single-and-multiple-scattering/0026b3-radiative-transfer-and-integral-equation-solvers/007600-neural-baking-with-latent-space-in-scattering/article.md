# Neural Baking with Latent-Space In-Scattering

Also called: Latent-space baking, SH-based in-scattering approximation

## Overview
Neural Baking with Latent-Space In-Scattering is a rendering method that approximates indirect illumination (high-order scattering) by baking the in-scattering operator $\mathcal{K}$ into a compressed latent space representation of the radiance field [S1]. It avoids explicit integration of the Radiative Transfer Equation (RTE) and reduces model complexity compared to direct density-to-radiance mapping [S1]. Unlike methods that rely on complex, irregular sampling strategies for general volume mapping, this approach uses implicit baking with a simpler workload to avoid extensive irregular texel access, achieving significant performance gains [S1].

## How it works
The method approximates the in-scattering radiance $\mathcal{S}$ by decomposing the radiance field into Spherical Harmonics (SH) and applying the in-scattering operator analytically in the latent space, rather than integrating it numerically [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Camera position $p$ and view direction $\omega$ [G].
    *   Volume density/extinction field $\sigma_t(p, \omega) = \sigma_a(p, \omega) + \sigma_s(p, \omega)$ [S1].
    *   Albedo $\alpha(p, \omega) = \sigma_s(p, \omega)/\sigma_t(p, \omega)$ [S1].
    *   Phase function parameters (e.g., Henyey-Greenstein asymmetry parameter $g$) [S1].
    *   Light direction $\omega_s$ (assumed directional; ambient light is handled by random sampling of $\omega_s$) [S1].
*   **Outputs:**
    *   Estimated radiance $\hat{L}(p, \omega)$ at the camera [S1].

### Data Structures
The method relies on multi-resolution 3D grids (Levels of Detail, LoD) and specific feature modules [S1]:

1.  **Latent Radiance Feature Grids $\mathcal{L}_l^m(p)$:** 3D grids indexed by position $p$, storing the latent SH coefficients for degree $l$ and order $m$ [S1]. These are sampled locally at $p$ [S1].
2.  **Base Grid $\mathcal{B}$:** A 3D grid indexed by position $p$ solely [S1]. Used for towards-light sampling to reduce cost [S1].
3.  **Transmittance Map $\mathcal{T}$:** A mipmapped grid indexed by incoming light direction [S1]. Used for towards-light sampling [S1].
4.  **View Module $\mathcal{V}$:** A 2D feature grid indexed by view direction $\omega$, used as a condition in the decoding network [S1].
5.  **Phase Module $\mathcal{P}$:** Input module conditioning on phase parameters [S1].
6.  **Albedo Module $\mathcal{A}$:** Input module conditioning on albedo [S1].
7.  **Phase Grid $\mathcal{G}$:** Specifically for Henyey-Greenstein (HG) phase function, indexed by $(g, \cos \theta)$ where $\cos \theta = \omega \cdot \omega_s$ [S1].

### Mathematical Foundation
The Volumetric Radiative Transfer Equation (VRTE) defines the in-scattering radiance $L_s(p, \omega)$ and total radiance $L(p, \omega)$ [S1]:

$$
L_s(p, \omega) = \sigma_a(p, \omega)L_e(p, \omega) + \sigma_s(p, \omega) \int_{S^2} \phi(p, \omega_i, \omega) L(p, \omega_i) d\omega_i
$$

$$
L(p, \omega) = \int_0^\infty T_r(p' \rightarrow p) L_s(p', \omega) dt
$$

where $\phi$ is the phase function and $T_r$ is transmittance [S1]. The in-scattering integral is denoted as an angular operator $\mathcal{K}$ acting on radiance $L$ [S1]:

$$
(\mathcal{K}h)(p, \omega) := \int_{S^2} \phi(p, (\omega_i \cdot \omega)) h(p, \omega_i) d\omega_i
$$

The in-scattering field is $S = \mathcal{K}L$ [S1].

**Theorem 3.1 (SH Diagonalization):** If the radiance field $L(p, \omega)$ has an SH decomposition $L(p, \omega) = \sum_{l=0}^\infty \sum_{m=-l}^l L_l^m(p) Y_l^m(\omega)$, the in-scattering field $S(p, \omega)$ is [S1]:

$$
S(p, \omega) = \sum_{l=0}^\infty \eta_l(p) \sum_{m=-l}^l L_l^m(p) Y_l^m(\omega)
$$

where $\eta_l(p) = \frac{4\pi f_l(p)}{2l+1}$ and $f_l(p)$ are the $l$-th order Legendre polynomial coefficients of the phase function $\phi$ [S1]. For the Henyey-Greenstein phase function with asymmetry parameter $g$, $\eta_l = g^l$ [S1].

**Latent-Space Representation:**
To handle dynamic lighting where only light direction $\omega_s$ varies, the method uses factorized encoding [S1]. The latent-space representation of radiance $\tilde{L}$ is [S1]:

$$
\tilde{L}(p, \omega) = \sum_{l=0}^{\infty} \sum_{m=-l}^l \mathcal{L}_l^m(p)Y_l^m(\omega_s)
$$

The latent-space in-scattering field $\tilde{S}$ with low-rank compression (truncation rank $K$) is [S1]:

$$
\tilde{S}(p, \omega) = \sum_{l=0}^K \eta_l(p) \sum_{m=-l}^l \mathcal{L}_l^m(p)Y_l^m(\omega_s)
$$

The network $\mathcal{S}$ decodes $\tilde{S}$ into the final in-scattering radiance, conditioned on view direction $\omega$ (via $\mathcal{V}$), phase (via $\mathcal{P}$), and albedo (via $\mathcal{A}$) [S1].

### Rendering Equation
The final rendered radiance $\hat{L}(p, \omega)$ is computed by accumulating samples along the camera ray [S1]:

$$
\hat{L}(p, \omega) = \frac{1}{N} \sum_{i=1}^N \frac{T_r(p'_i \rightarrow p)}{f(p'_i)} \left( L_{\text{direct}}(p'_i, \omega) + \mathcal{S}(\mathcal{F}(p'_i, \omega)) \right)
$$

where:
*   $N$ is the number of volumetric samples [S1].
*   $p'_i$ is the position of the $i$-th sample, drawn from distribution $f$, starting from camera position $p$ and view direction $\omega$ [S1].
*   $T_r(p'_i \rightarrow p) = e^{-\int_0^d \sigma_t(p, \omega) dt}$ is the transmittance, with $d = \|p'_i - p\|_2$ [S1].
*   $L_{\text{direct}}$ is explicit direct illumination [S1].
*   $\mathcal{F}$ is the multi-scale feature extraction function retrieving features from the baking grids at $p'_i$ [S1].
*   $\mathcal{S}$ is the in-scattering prediction network [S1].

### Algorithm Steps

1.  **Initialize Rendering:** Set camera position $p$ and view direction $\omega$ [G]. Define light direction $\omega_s$ [S1].
2.  **Sample Camera Ray:** Draw $N$ samples $p'_i$ along the ray from $p$ in direction $\omega$ using distribution $f$ [S1].
3.  **For each sample $p'_i$:**
    a.  **Compute Direct Illumination:** Calculate $L_{\text{direct}}(p'_i, \omega)$ explicitly [S1].
    b.  **Extract Features $\mathcal{F}(p'_i, \omega)$:**
        i.  **Local Sampling:** Query latent radiance feature grids $\mathcal{L}_l^m$ at position $p'_i$ across different LoDs [S1].
        ii. **Towards-Light Sampling:** Query base grid $\mathcal{B}$ and transmittance map $\mathcal{T}$ towards the light source $\omega_s$ from $p'_i$ [S1]. Use cone tracing with exponentially increasing step size and raising feature grid level [S1].
        iii. **Conditioning Inputs:** Prepare view direction $\omega$ for module $\mathcal{V}$, phase parameters for $\mathcal{P}$, and albedo $\alpha$ for $\mathcal{A}$ [S1]. If using HG phase, compute $\cos \theta = \omega \cdot \omega_s$ and query phase grid $\mathcal{G}$ indexed by $(g, \cos \theta)$ [S1].
    c.  **Predict In-Scattering:** Compute $\mathcal{S}_{pred} = \mathcal{S}(\mathcal{F}(p'_i, \omega))$ using the neural network [S1].
    d.  **Accumulate:** Add contribution $\frac{T_r(p'_i \rightarrow p)}{f(p'_i)} (L_{\text{direct}}(p'_i, \omega) + \mathcal{S}_{pred})$ to the total radiance [S1].
4.  **Finalize:** Divide the accumulated sum by $N$ to get $\hat{L}(p, \omega)$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Tuple, Any

def neural_baking_in_scattering(
    camera_pos: List[float],
    view_dir: List[float],
    light_dir: List[float],
    volume_data: Any,
    network: Any,
    num_samples: int,
    step_size: float,
    num_sh_degrees: int
) -> List[float]:
    """
    Renders a single pixel using Neural Baking with Latent-Space In-Scattering.
    
    Args:
        camera_pos: 3D vector, camera position p.
        view_dir: 3D vector, view direction omega.
        light_dir: 3D vector, light direction omega_s.
        volume_data: Object providing methods to query sigma_t, sigma_a, sigma_s, alpha, phase_params.
        network: Object providing method predict_in_scattering(features, view_cond, phase_cond, albedo_cond).
        num_samples: Integer N.
        step_size: Float dt for fixed-step ray marching.
        num_sh_degrees: Integer K, truncation rank in SH.
        
    Returns:
        List[float], estimated radiance L_hat (e.g., [R, G, B, Alpha]).
    """
    # Initialize accumulation for RGB + Alpha (4 channels)
    total_radiance = [0.0, 0.0, 0.0, 0.0]
    cumulative_optical_depth = 0.0
    
    # Sampling distribution f for uniform fixed-step sampling over ray segment
    # f = 1 / (num_samples * step_size)
    pdf = 1.0 / (num_samples * step_size)
    
    for i in range(num_samples):
        # Compute sample position p'_i
        t = i * step_size
        p_prime = [
            camera_pos[0] + view_dir[0] * t,
            camera_pos[1] + view_dir[1] * t,
            camera_pos[2] + view_dir[2] * t
        ]
        
        # Compute transmittance T_r(p'_i -> p) = exp(-integral_0^d sigma_t dt)
        # Cumulative optical depth up to sample i
        transmittance = math.exp(-cumulative_optical_depth)
        
        # Query extinction coefficient at sample position
        sigma_t = volume_data.get_extinction(p_prime, view_dir)
        
        # Update cumulative optical depth for next step
        cumulative_optical_depth += sigma_t * step_size
        
        # Compute Direct Illumination L_direct
        l_direct = volume_data.get_direct_illumination(p_prime, view_dir, light_dir)
        
        # Extract Features F(p'_i, omega)
        # 4a. Local Sampling: Query latent grids L_l^m at p_prime
        latent_features = []
        for l in range(num_sh_degrees + 1):
            for m in range(-l, l + 1):
                val = volume_data.query_grid_L(l, m, p_prime)
                latent_features.append(val)
                
        # 4b. Towards-Light Sampling: Query Base Grid B and Transmittance Map T
        base_features = volume_data.cone_trace_base_grid(p_prime, light_dir)
        transmittance_features = volume_data.cone_trace_transmittance_map(p_prime, light_dir)
        
        # Combine features
        all_features = latent_features + base_features + transmittance_features
        
        # 4c. Conditioning Inputs
        # View module V: indexed by view_dir
        view_cond = volume_data.query_grid_V(view_dir)
        
        # Albedo module A: indexed by albedo alpha
        alpha = volume_data.get_albedo(p_prime, view_dir)
        albedo_cond = volume_data.query_grid_A(alpha)
        
        # Phase module P and Grid G (if HG)
        # Compute cos_theta = omega . omega_s
        cos_theta = sum(a * b for a, b in zip(view_dir, light_dir))
        
        if volume_data.is_henyey_greenstein():
            g = volume_data.get_phase_params(p_prime)['g']
            phase_cond = volume_data.query_grid_G(g, cos_theta)
        else:
            phase_params = volume_data.get_phase_params(p_prime)
            phase_cond = volume_data.query_grid_P(phase_params)
            
        # Predict In-Scattering Radiance S(F)
        s_pred = network.predict_in_scattering(all_features, view_cond, phase_cond, albedo_cond)
        
        # Accumulate: (T_r / f) * (L_direct + S)
        weight = transmittance / pdf
        contribution = [weight * (l_direct[c] + s_pred[c]) for c in range(4)]
        
        for c in range(4):
            total_radiance[c] += contribution[c]
            
    # Final Radiance: (1/N) * sum
    final_radiance = [val / num_samples for val in total_radiance]
    return final_radiance
```

### Parameters
*   $N$: Number of volumetric samples. Typical values not given in sources.
*   $K$: Truncation rank in SH. Typical values not given in sources.
*   $\sigma_t(p, \omega)$: Extinction coefficient.
*   $\alpha(p, \omega)$: Albedo.
*   $\eta_l(p)$: Diagonal scaling factor.
*   $f_l(p)$: Legendre polynomial coefficients of the phase function.

### Edge Cases and Pitfalls
*   **Feature Extraction Cost:** Naively sampling all $(K+1)^2$ components of the SH grid $\mathcal{L}_l^m$ both locally and towards light amplifies feature extraction cost [S1]. This is mitigated by using only $\mathcal{B}$ and $\mathcal{T}$ for towards-light sampling [S1].
*   **Per-Volume Tuning:** Unlike MRPNN which operates as a general mapping, this method requires per-volume tuning to find a suitable solution [S1].
*   **Light Direction Assumption:** The method assumes a directional light [S1]. For ambient light, light direction must be drawn randomly [S1].

## Operating characteristics
*   **Time Complexity:** Avoids the $O(N^5)$ space complexity associated with explicit integration before factorization [S1].
*   **Memory Complexity:** Reduced compared to explicit integration due to latent-space compression [S1].
*   **Performance:** Achieves a 10% performance gain over MRPNN by avoiding extensive irregular texel access [S1].
*   **Strengths:** Accelerates volumetric rendering by approximating high-order scattering via implicit baking [S1].
*   **Limitations:** Requires per-volume tuning [S1]. Assumes directional light (ambient requires random sampling) [S1].

## Background
*   **Origin:** The method is described in "Multi-feature Radiance Baking Neural Networks for Instant Volumetric Rendering" [S1].
*   **History:** It builds on the RPNN series and addresses problems of explicit integration and irregular texture lookups found in methods like MRPNN [S1].
*   **Usage:** Used for instant volumetric rendering [S1].

## Sources
[S1] Multi-feature Radiance Baking Neural Networks for Instant Volumetric Rendering, https://doi.org/10.1145/3799902.3811179, fetched 2026-10-31
