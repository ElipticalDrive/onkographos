# Phase Noise Handling in Amplitude-Only SLMs

Also called: Phase Noise Mitigation in Amplitude-Only SLMs

## Overview
This method models and mitigates phase noise inherent to liquid crystal amplitude-only Spatial Light Modulators (SLMs) by analyzing the coupling between amplitude modulation and unwanted phase modulation [S1]. It establishes a mathematical framework using Jacobi-Anger expansions to separate signal terms from noise terms in the Fourier domain, allowing for the design of grating frequencies that prevent noise overlap with the reconstructed signal [S1].

## How it works
**Inputs and Outputs**
- **Input**: The amplitude modulation function $f(x)$ applied to the SLM pixels [S1].
- **Output**: A derived expression for the wave field at the SLM plane identifying signal and noise components, and a constraint on the grating phase frequency to avoid aliasing [S1].

**Data Structures**
- **Amplitude Function**: Represented as a Fourier series $f(x) = \sum_k F_k \cos(kx + \phi_k)$, where $F_k$ are amplitude coefficients and $\phi_k$ are phase coefficients for spatial frequency $k$ [S1].
- **Phase Noise Model**: Unwanted phase modulation is modeled as a second-order polynomial of the amplitude: $\exp(i p_1 f(x) + i p_2 f(x)^2)$, where $p_1$ and $p_2$ are coefficients characterizing the liquid crystal's phase-amplitude coupling [S1].

**Steps**
1. **Model the Wave Field**: Define the complex wave field $U(x)$ at the SLM plane as the product of the amplitude modulation and the unwanted phase modulation:
   $$ U(x) = f(x) e^{i p_1 f(x) + i p_2 f(x)^2} $$
   [S1]

2. **Expand Phase Terms**: Apply the Jacobi-Anger expansion, $e^{iz \cos \theta} = \sum_{n=-\infty}^{\infty} i^n J_n(z) e^{in\theta}$, to the exponential terms, where $J_n(z)$ is the $n$-th Bessel function of the first kind [S1].

3. **Substitute Fourier Series**: Substitute the Fourier series expansion of $f(x)$ into the phase terms [S1].

4. **Derive Expanded Expression**: The full expanded wave field is given by:
   $$ U(x) = f(x) \prod_k \sum_n i^n J_n(p_1 F_k) e^{in(kx + \phi_k)} \prod_{k,l} \sum_n i^n J_n\left(\frac{p_2 F_k F_l}{2}\right) e^{in((k+l)x + \phi_k + \phi_l)} \prod_{k,l} \sum_n i^n J_n\left(\frac{p_2 F_k F_l}{2}\right) e^{in((k-l)x + \phi_k - \phi_l)} $$
   [S1]

5. **Approximate for Small Parameters**: In typical experimental conditions, $p_1, p_2, F_k < 1$ and $|n| \ll 1$ [S1]. Under these conditions, the source states that $J_n(z)$ with $|n| \gg 1$ can be neglected [S1]. The expression approximates to:
   $$ U(x) \approx f(x) \prod_k J_0(p_1 F_k) \prod_{k,l} J_0\left(\frac{p_2 F_k F_l}{2}\right) \left[ \sum_m J_1(p_1 F_m) e^{i(mx + \phi_m)} + \sum_{m,n} 2i J_1\left(\frac{p_2 F_m F_n}{2}\right) e^{i((m+n)x + \phi_m + \phi_n)} + O(p_1 F_k^2) + O(p_2 F_k^2) \right] $$
   [S1]

6. **Identify Noise Terms**: Analyze the frequency components of the expanded expression [S1]. The signal term is typically the first-order diffraction $e^{ik_{prism}x}$ [S1]. Noise terms arise from higher-order interactions, such as $e^{ik_{pitch}x - 2ik_{prism}x}$, where $k_{pitch}$ is the wavenumber of the SLM pixel pitch and $k_{prism}$ is the grating frequency [S1].

7. **Set Grating Frequency Constraint**: To ensure noise terms do not overlap with the signal term in the Fourier domain, set the grating phase frequency $k_{prism}$ to one-quarter or less of the spatial frequency of the pixel pitch $k_{pitch}$:
   $$ k_{prism} \le \frac{1}{4} k_{pitch} $$
   [S1]

**Parameters**
- **$p_1, p_2$**: Phase noise coefficients. Values are typically $< 1$ in experimental setups [S1].
- **$F_k$**: Fourier coefficients of the amplitude pattern. Values are typically $< 1$ [S1].
- **Grating Frequency**: Must be $\le 1/4$ of the pixel pitch spatial frequency [S1].

**Edge Cases and Pitfalls**
- **Noise Overlap**: If the grating phase frequency is set to one-third of the spatial frequency of the pixel pitch, the signal term $e^{ik_{prism}x}$ overlaps with the noise term $e^{ik_{pitch}x - 2ik_{prism}x}$, making the noise unfilterable [S1].
- **High-Order Terms**: If $p_1 F_k$ or $p_2 F_k F_l$ are not small, the approximation in Step 5 fails, and higher-order Bessel terms must be retained, increasing computational complexity [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.special import jv

def compute_slm_spectrum(fourier_coeffs, p1, p2, k_max):
    """
    Computes the spectral components of the wave field at an amplitude-only SLM
    with phase noise, based on the Jacobi-Anger expansion derivation [S1].
    
    Parameters:
    fourier_coeffs: dict mapping spatial frequency k to (F_k, phi_k)
    p1: Linear phase noise coefficient
    p2: Quadratic phase noise coefficient
    k_max: Maximum spatial frequency index to include in the summation
    
    Returns:
    spectrum: dict mapping spatial frequency k to complex amplitude
    """
    spectrum = {}
    ks = [k for k in fourier_coeffs.keys() if abs(k) <= k_max]
    
    # Global zero-order scaling factor from the approximation [S1]
    scale = 1.0
    for k in ks:
        F_k, _ = fourier_coeffs[k]
        scale *= jv(0, p1 * F_k)
    for k in ks:
        for l in ks:
            F_k, _ = fourier_coeffs[k]
            F_l, _ = fourier_coeffs[l]
            scale *= jv(0, p2 * F_k * F_l / 2)
            
    for k in ks:
        F_k, phi_k = fourier_coeffs[k]
        
        # Linear phase noise contribution (n=1) [S1]
        if abs(p1 * F_k) < 1.0:
            coeff = jv(1, p1 * F_k)
            freq = k
            phase = phi_k
            spectrum[freq] = spectrum.get(freq, 0) + scale * coeff * np.exp(1j * phase)
            
        # Quadratic phase noise contributions (n=1) [S1]
        for l in ks:
            F_l, phi_l = fourier_coeffs[l]
            arg = p2 * F_k * F_l / 2
            if abs(arg) < 1.0:
                coeff = jv(1, arg)
                
                # (k+l) term
                freq_sum = k + l
                phase_sum = phi_k + phi_l
                spectrum[freq_sum] = spectrum.get(freq_sum, 0) + scale * 2j * coeff * np.exp(1j * phase_sum)
                
                # (k-l) term
                freq_diff = k - l
                phase_diff = phi_k - phi_l
                spectrum[freq_diff] = spectrum.get(freq_diff, 0) + scale * 2j * coeff * np.exp(1j * phase_diff)
                
    return spectrum

def check_grating_constraint(k_prism, k_pitch):
    """
    Verifies that the grating frequency avoids noise overlap with pixel pitch diffraction [S1].
    """
    return k_prism <= 0.25 * k_pitch
```

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Measured Performance**: In experiments using an IRIS-U62 LCoS SLM (3840 × 2160 resolution, 3.6 μm pixel pitch, binned 2×2 to 7.2 μm effective pitch), the method successfully mitigated phase noise by setting the grating frequency to $\le 1/4$ of the pixel pitch spatial frequency [S1]. The distance between minimum and maximum depths was set to 2 mm, with dispersion diameters of 25 (red), 20 (green), and 18 pixels (blue) under 2 mm light propagation [S1].
- **Strengths**: Provides a rigorous physical model for phase noise; allows for precise design of grating frequencies to avoid aliasing; analytical solution avoids iterative computation [S1].
- **Limitations**: Relies on the assumption that $p_1, p_2, F_k < 1$; higher-order terms may become significant for large amplitude modulations or strong phase coupling; requires accurate characterization of $p_1$ and $p_2$ for the specific SLM [S1].
- **When to Use**: When using amplitude-only SLMs for holography and phase noise is a significant artifact [S1].
- **When Not to Use**: When the SLM has negligible phase noise or when the amplitude modulation is large enough to violate the small argument approximation for Bessel functions [S1].

## Background
This method originates from research on diffraction-engineered holography published in *Nature Communications* in 2022, addressing the depth representation limit of holographic displays and the phase-amplitude coupling in liquid crystal SLMs [S1].

## Sources
[S1] Diffraction-engineered holography: Beyond the depth representation limit of holographic displays, https://www.nature.com/articles/s41467-022-33728-5, fetched 2026-10-29
