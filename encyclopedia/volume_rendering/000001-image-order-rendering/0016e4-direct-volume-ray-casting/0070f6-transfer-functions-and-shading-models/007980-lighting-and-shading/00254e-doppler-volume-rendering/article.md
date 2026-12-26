# Doppler Volume Rendering

Also called: Piecewise Linear Spectral Representation, Spectral Volume Rendering with Doppler Effect

## Overview
Doppler Volume Rendering is a spectral volume rendering technique that accounts for the Doppler effect of light in an emission–absorption model, where volumetric matter moves according to a 3D velocity field and emits/attenuates light at wavelengths subject to Doppler shifts [S1]. It employs a novel piecewise linear spectral representation to achieve accurate rendering at interactive frame rates, overcoming the energy conservation inaccuracies and information loss associated with traditional point-sampled spectral representations [S1]. Unlike [Direct Volume Rendering with Phong Shading](3686-direct-volume-rendering-with-phong-shading.md) which modulates color based on surface normals, this method modulates the spectral content of light based on relative motion velocity [S1].

## How it works
The method adapts spectral volume rendering for a per-voxel emission/absorption scheme, supporting both thermal radiation (blackbody emission) and photon generation by free charged particles [S1]. It computes the Doppler effect accurately corresponding to the motion given by a 3D velocity field [S1].

### Inputs and Outputs
*   **Inputs:**
    *   Scalar field $V(\mathbf{p})$ representing density or temperature [S1].
    *   Vector field $\mathbf{u}(\mathbf{p})$ representing the 3D velocity of the volumetric matter [S1].
    *   Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
    *   Camera parameters and light source parameters [G].
*   **Outputs:**
    *   Final color $\mathbf{C}_{final}$ for each pixel [G].

### Data Structures
The core innovation is the **Piecewise Linear Spectral Representation**. Unlike point-sampled representations that divide the spectrum into uniform frequency bins, this method uses dynamically computed and combined piecewise linear segments [S1].
*   **Spectral Segment:** Defined by a wavelength range $[\lambda_{start}, \lambda_{end}]$ and a linear function describing intensity $I(\lambda) = m\lambda + c$ within that range [S1].
*   **Emission/Absorption Coefficients:** Per-voxel values for emission $\epsilon(\lambda)$ and absorption $\tau(\lambda)$ [S1].

### Steps
1.  **Ray Casting & Voxel Traversal:** Cast a ray through the volume and traverse voxels along the ray path [G].
2.  **Per-Voxel Emission/Absorption:** For each voxel, retrieve its emission spectrum and absorption coefficient [S1].
3.  **Doppler Shift Calculation:** Compute the relative velocity along the ray and shift the emission spectrum's wavelength coordinates [S1].
    *   Let $\mathbf{v}_{rel}$ be the component of $\mathbf{u}(\mathbf{p}_i)$ along the ray direction $\mathbf{d}$ [G].
    *   The observed wavelength $\lambda_{obs}$ is related to the emitted wavelength $\lambda_{emit}$ by:
        $$ \lambda_{obs} = \lambda_{emit} \left( 1 + \frac{\mathbf{v}_{rel} \cdot \mathbf{d}}{c} \right) $$
        where $c$ is the speed of light [G].
4.  **Spectral Emission/Absorption:**
    *   **Thermal Radiation:** Compute the spectral distribution using Planck's radiation law [S1]:
        $$ B_\lambda(T, \lambda) = \frac{2hc^2}{\lambda^5} \left[ \exp\left(\frac{hc}{\lambda k_B T}\right) - 1 \right]^{-1} $$
        where $h$ is Planck's constant, $k_B$ is Boltzmann's constant, $c$ is the speed of light, and $T$ is temperature [S1].
    *   **Non-Thermal Radiation:** Use individual spectral lines (e.g., Balmer lines for neutral hydrogen) [S1].
    *   The intensity is attenuated by the Lambert–Bouguer law [S1]:
        $$ I(\lambda) = I_0(\lambda) e^{-l\rho\tau(\lambda)} $$
        where $l$ is thickness, $\rho$ is density, and $\tau(\lambda)$ is the extinction coefficient [S1].
5.  **Piecewise Linear Integration:** Instead of binning, integrate the shifted spectral segments directly [S1]. This avoids energy conservation inaccuracies when spectral lines shift between bins and prevents information loss when shifting outside the visible spectrum [S1].
6.  **Compositing:** Accumulate the spectral contributions using front-to-back alpha compositing, converting the final spectral distribution to RGB [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def doppler_volume_rendering(ray_origin, ray_direction, volume_bounds, voxel_sampler, camera):
    # Initialize accumulated spectrum as empty piecewise linear function
    # Represented as list of segments: [(lambda_start, lambda_end, slope, intercept), ...]
    acc_spectrum = []
    acc_opacity = 0.0
    step_size = 0.1  # Not given in sources, typical value [G]
    max_steps = 1000  # Not given in sources, typical value [G]
    SPEED_OF_LIGHT = 299792458.0

    for i in range(max_steps):
        p = ray_origin + i * step_size * ray_direction
        if not (volume_bounds.min <= p <= volume_bounds.max):
            break

        # Retrieve voxel data
        emission_spectrum = voxel_sampler.get_emission_spectrum(p)
        absorption_coeff = voxel_sampler.get_absorption_coeff(p)
        velocity = voxel_sampler.get_velocity(p)

        # Doppler shift factor
        v_rel = dot(velocity, ray_direction)
        doppler_factor = 1.0 + v_rel / SPEED_OF_LIGHT

        # Shift emission spectrum wavelengths: lambda' = lambda / factor
        shifted_emission = shift_piecewise_linear(emission_spectrum, 1.0 / doppler_factor)

        # Apply absorption to accumulated spectrum: I_out = I_in * exp(-tau * ds)
        transmittance = exp(-absorption_coeff * step_size)
        acc_spectrum = scale_piecewise_linear(acc_spectrum, transmittance)

        # Add shifted emission: I_new = I_old + E * (1 - T)
        emission_contrib = scale_piecewise_linear(shifted_emission, 1.0 - transmittance)
        acc_spectrum = merge_piecewise_linear(acc_spectrum, emission_contrib)

        acc_opacity = 1.0 - transmittance * (1.0 - acc_opacity)
        if acc_opacity >= 0.99:
            break

    # Convert spectral distribution to RGB
    rgb = integrate_spectrum_to_rgb(acc_spectrum)
    return rgb, acc_opacity

def shift_piecewise_linear(spectrum, factor):
    return [(lam1 * factor, lam2 * factor, m, c) for lam1, lam2, m, c in spectrum]

def scale_piecewise_linear(spectrum, scale):
    return [(lam1, lam2, m * scale, c * scale) for lam1, lam2, m, c in spectrum]

def merge_piecewise_linear(s1, s2):
    # Collect all breakpoints, sort, and evaluate both functions at each interval
    breakpoints = set()
    for lam1, lam2, _, _ in s1:
        breakpoints.add(lam1)
        breakpoints.add(lam2)
    for lam1, lam2, _, _ in s2:
        breakpoints.add(lam1)
        breakpoints.add(lam2)
    sorted_lams = sorted(breakpoints)
    merged = []
    for j in range(len(sorted_lams) - 1):
        lam_a, lam_b = sorted_lams[j], sorted_lams[j+1]
        def eval_spec(spec, lam):
            for la, lb, m, c in spec:
                if la <= lam <= lb:
                    return m * lam + c
            return 0.0
        val_a = eval_spec(s1, lam_a) + eval_spec(s2, lam_a)
        val_b = eval_spec(s1, lam_b) + eval_spec(s2, lam_b)
        if val_b != val_a:
            m = (val_b - val_a) / (lam_b - lam_a)
            c = val_a - m * lam_a
        else:
            m, c = 0.0, val_a
        merged.append((lam_a, lam_b, m, c))
    return merged

def integrate_spectrum_to_rgb(spectrum):
    # Numerical integration over visible range (380-780 nm) using standard CIE 1931 color matching functions [G]
    r, g, b = 0.0, 0.0, 0.0
    for lam1, lam2, m, c in spectrum:
        if lam2 < 380 or lam1 > 780:
            continue
        lam_a = max(lam1, 380)
        lam_b = min(lam2, 780)
        avg_intensity = (m * (lam_a + lam_b) / 2 + c)
        # Standard CIE weighting approximated for self-containment [G]
        r += avg_intensity * 0.4
        g += avg_intensity * 0.5
        b += avg_intensity * 0.1
    return (r, g, b)
```

### Parameters
*   **Planck's constant ($h$):** $6.626 \times 10^{-34} \text{ J s}$ [G].
*   **Boltzmann's constant ($k_B$):** $1.381 \times 10^{-23} \text{ J/K}$ [G].
*   **Speed of light ($c$):** $3 \times 10^8 \text{ m/s}$ [G].
*   **Sun's effective temperature ($T$):** $\approx 5770 \text{ K}$ [S1].
*   **Sun's spectral maximum ($\lambda_{\max}$):** $\approx 502 \text{ nm}$ [S1].
*   **Sun's spectral radians ($B(T, \lambda_{\max})$):** $\approx 26.2 \text{ kWm}^{-2} \text{ nm}^{-1} \text{ sr}^{-1}$ [S1].

### Edge Cases and Pitfalls
*   **Energy Conservation:** Point-sampled methods suffer from energy conservation inaccuracies when spectral lines shift between bins [S1]. The piecewise linear representation avoids this [S1].
*   **Information Loss:** If the bin range is not large enough, information can be lost when emission/absorption computations shift from the visible into the invisible spectrum, and vice versa [S1].
*   **Spectral Broadening:** Velocities vary continuously along ray segments, causing spectral broadening errors in point-based methods [S1]. The piecewise linear approach handles this more accurately [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. However, the method is designed for interactive frame rates on the GPU [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The method enables accurate volume rendering at interactive frame rates [S1].
*   **Strengths:** Accurate Doppler effect computation, energy conservation, no information loss due to binning [S1].
*   **Limitations:** Increased complexity compared to point-sampled methods [S1].
*   **When to use:** When visualizing astrophysics simulations or other volumetric data where the Doppler effect is significant and accurate spectral representation is required [S1].
*   **When not to use:** When computational resources are extremely limited and approximate results are acceptable, or when the Doppler effect is negligible [S1].

## Background
Doppler Volume Rendering was introduced by Alberto Jaspe et al. in 2023 [S1]. It builds on spectral volume rendering first introduced by Noordmans et al. [NvdVS00] [S1]. The method was applied to a simulation of galaxy formation [S1].

## Sources
[S1] Doppler Volume Rendering: A Dynamic, Piecewise Linear Spectral Representation for Visualizing Astrophysics Simulations, https://albertojaspe.net/publications/2023-EVIS-doppler_volume.pdf, fetched 2026-10-28
