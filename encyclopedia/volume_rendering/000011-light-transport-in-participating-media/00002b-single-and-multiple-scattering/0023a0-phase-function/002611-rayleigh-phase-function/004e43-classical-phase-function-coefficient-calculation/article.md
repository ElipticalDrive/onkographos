# Classical Phase Function Coefficient Calculation
## Overview
This method computes the coefficients $c_0, c_1, c_2, \dots$ for classical phase functions (Isotropic, Rayleigh, Hazzy, Murky) used in atmospheric scattering [S1, unofficial].
## How it works
**Inputs:** Parameters $k$, $t$, and $h$ [S1, unofficial].

**Outputs:** A set of coefficients $c_i$ for the chosen phase function type [S1, unofficial].

**Data Structures:** Not given in the sources. [S1, unofficial]

**Formulas:** The coefficients are defined by the following closed-form expressions [S1, unofficial]:

1. **Isotropic Phase Function:**
   $$c_0 = e^{-k t h}$$
   $$c_1 = -k t h e^{-k t h}$$
   $$c_2 = (k t^2 h^2 - k t h) e^{-k t h}$$
   $$c_3 = \left(\frac{(k h)^3}{6} - \frac{k t^2 h^2}{2} + k t h\right) e^{-k t h}$$
   $$c_4 = \left(\frac{(k h)^4}{24} - \frac{(k t h)^3}{6} + \frac{11 k t^2 h^2}{24} - \frac{5 k t h}{24}\right) e^{-k t h}$$

2. **Rayleigh Phase Function:**
   $$c_0 = \frac{3 - k t h}{4} e^{-k t h}$$
   $$c_1 = \left(\frac{3}{4} - \frac{3 k t h}{4}\right) e^{-k t h}$$
   $$c_2 = \left(\frac{3 k^2 h^2}{8} - \frac{3 k t h}{4}\right) e^{-k t h}$$

3. **Hazzy Phase Function:**
   $$c_0 = \frac{265 - k t h}{256} e^{-k t h}$$
   $$c_1 = \left(\frac{265 k t h}{256} - \frac{9}{36}\right) e^{-k t h}$$
   $$c_2 = \left(\frac{265 k t^2 h^2}{512} - \frac{121 k t h}{64} + \frac{63}{256}\right) e^{-k t h}$$

4. **Murky Phase Function:**
   $$c_0 = \frac{2147483673}{2147483648} e^{-k t h}$$
   $$c_1 = \left(\frac{2147483673 k t h}{367108864} - \frac{25}{2147483648}\right) e^{-k t h}$$
   $$c_2 = \left(\frac{2147483673 k t^2 h^2}{4294967296} - \frac{2147482073 k t h}{134217728} + \frac{775}{4294967296}\right) e^{-k t h}$$

**Parameters:** Typical values for $k, t, h$ depend on the atmospheric model. Not given in the sources. [S1, unofficial]

**Edge Cases and Pitfalls:** Not given in the sources. [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_classical_phase_coefficients(phase_type: str, k: float, t: float, h: float):
    """
    Computes coefficients for classical phase functions.
    
    Args:
        phase_type: One of 'isotropic', 'rayleigh', 'hazzy', 'murky'.
        k: Extinction parameter.
        t: Optical depth/length.
        h: Geometric/scaling factor.
        
    Returns:
        List of coefficients [c0, c1, c2, ...].
    """
    exponent = -k * t * h
    exp_term = math.exp(exponent)
    
    if phase_type == 'isotropic':
        kt_h = k * t * h
        k_h = k * h
        k_t2_h2 = k * (t ** 2) * (h ** 2)
        
        c0 = exp_term
        c1 = -kt_h * exp_term
        c2 = (k_t2_h2 - kt_h) * exp_term
        c3 = ((k_h ** 3) / 6.0 - k_t2_h2 / 2.0 + kt_h) * exp_term
        c4 = ((k_h ** 4) / 24.0 - (kt_h ** 3) / 6.0 + (11.0 * k_t2_h2) / 24.0 - (5.0 * kt_h) / 24.0) * exp_term
        return [c0, c1, c2, c3, c4]
    
    elif phase_type == 'rayleigh':
        kt_h = k * t * h
        k2_h2 = (k ** 2) * (h ** 2)
        
        c0 = ((3.0 - kt_h) / 4.0) * exp_term
        c1 = ((3.0 / 4.0) - (3.0 * kt_h) / 4.0) * exp_term
        c2 = ((3.0 * k2_h2) / 8.0 - (3.0 * kt_h) / 4.0) * exp_term
        return [c0, c1, c2]
    
    elif phase_type == 'hazzy':
        kt_h = k * t * h
        k_t2_h2 = k * (t ** 2) * (h ** 2)
        
        c0 = ((265.0 - kt_h) / 256.0) * exp_term
        c1 = ((265.0 * kt_h) / 256.0 - 9.0 / 36.0) * exp_term
        c2 = ((265.0 * k_t2_h2) / 512.0 - (121.0 * kt_h) / 64.0 + 63.0 / 256.0) * exp_term
        return [c0, c1, c2]
    
    elif phase_type == 'murky':
        kt_h = k * t * h
        k_t2_h2 = k * (t ** 2) * (h ** 2)
        
        c0 = (2147483673.0 / 2147483648.0) * exp_term
        c1 = ((2147483673.0 * kt_h) / 367108864.0 - 25.0 / 2147483648.0) * exp_term
        c2 = ((2147483673.0 * k_t2_h2) / 4294967296.0 - (2147482073.0 * kt_h) / 134217728.0 + 775.0 / 4294967296.0) * exp_term
        return [c0, c1, c2]
    
    else:
        raise ValueError(f"Unknown phase type: {phase_type}")
```

## Subtopics

### [Mie Phase Function Calculation](15655-mie-phase-function-calculation.md)
Calculates the phase function for homogeneous spheres significantly larger than the wavelength of light, specifically modeling scattering by rain and cloud particles. It distinguishes itself from Rayleigh scattering (which handles particles smaller than the wavelength) by capturing complex interference phenomena such as the strong forward peak, rainbow angles, and the glory effect. Choose it when modeling scattering by rain and cloud particles where particle sizes significantly exceed the wavelength of light.

## Operating characteristics
Time and memory complexity: Not given in the sources. [S1, unofficial]
Measured performance: Not given in the sources. [S1, unofficial]
Strengths and limitations: Not given in the sources. [S1, unofficial]
When to use/not: Not given in the sources. [S1, unofficial]

## Background
Origin, history, and development: Not given in the sources. [S1, unofficial]

## Sources
[S1] Real Time Rendering of Atmospheric Scattering and Volumetric Shadows, https://hal.science/hal-00681568v1, fetched 2026-10-26 (unofficial)
