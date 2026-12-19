# Multiple Scattering Approximation ($L_{2+}$)
Also called: L2+ Approximation, Multiple Scattering via SH Expansion

## Overview
The $L_{2+}$ approximation computes radiance contributions beyond single scattering by integrating along a path with exponential attenuation terms dependent on optical depth and spherical harmonic order [S1, unofficial]. It decouples angular dependence from spatial attenuation to form a compact integral formulation [S1, unofficial]. It builds on [Spherical Harmonics Expansion of Phase Function](24373-spherical-harmonics-expansion-of-phase-function.md) [S1, unofficial].

## How it works
**Inputs:**
*   $\mathbf{x}$: Camera position (world coordinates) [S1, unofficial].
*   $\hat{\mathbf{n}}$: View direction (unit vector) [S1, unofficial].
*   $P_{jm}$: Spherical harmonic coefficients of the phase function [S1, unofficial].
*   $b(\mathbf{x})$: Scattering coefficient (or density) function at position $\mathbf{x}$ [S1, unofficial].
*   $\omega_0$: Single scattering albedo [S1, unofficial].
*   $\mu$: Scattering coefficient [S1, unofficial].
*   $L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}})$: Blurred radiance SH coefficients at physical distance $s$ along the ray [S1, unofficial].

**Outputs:**
*   $L_{2+}(\mathbf{x}, \hat{\mathbf{n}})$: Radiance contribution from multiple scattering [S1, unofficial].

**Data Structures:**
Not given in the sources.

**Steps:**
1.  **Compute Optical Depth ($\ell$):** For a given physical distance $s$ along the ray direction $-\hat{\mathbf{n}}$ from position $\mathbf{x}$, compute the optical depth $\ell$ using $\ell = \int_0^s ds' b(\mathbf{x} - \hat{\mathbf{n}} s')$ [S1, unofficial].
2.  **Evaluate SH Terms:** For each spherical harmonic order $j$ and degree $m$, calculate the attenuation factor $A_j(\ell) = \exp\left\{-\frac{\mu\ell}{2}j(j+1)\right\}$, retrieve the phase function coefficient $P_{jm}$, evaluate the SH basis $Y_{jm}(\hat{\mathbf{n}})$, and retrieve the blurred radiance coefficient $L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}})$ [S1, unofficial].
3.  **Integrate over Optical Depth:** Compute the total $L_{2+}$ by integrating over optical depth $\ell$ from $0$ to $\infty$: $L_{2+}(\mathbf{x}, \hat{\mathbf{n}}) = \int_0^\infty d\ell \exp\{-\ell/\omega_0\} \left(e^\ell - 1\right) \sum_{j=0}^\infty A_j(\ell) \sum_{m=-j}^j P_{jm} Y_{jm}(\hat{\mathbf{n}}) L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}})$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_L2_plus(x, n_hat, P_jm, b_func, omega_0, mu, L_blur_jm_func, max_j, l_max, l_step):
    """
    Computes the L2+ multiple scattering approximation.
    
    Args:
        x: Camera position vector.
        n_hat: View direction vector.
        P_jm: Dictionary or array of phase function SH coefficients P_{jm}.
        b_func: Function returning scattering coefficient b(x).
        omega_0: Single scattering albedo.
        mu: Scattering coefficient parameter.
        L_blur_jm_func: Function returning L_blur^{jm}(s, x, n_hat) for given s.
        max_j: Truncation order for the spherical harmonic expansion.
        l_max: Maximum optical depth to integrate over.
        l_step: Step size for numerical integration.
        
    Returns:
        L2_plus: Scalar radiance value.
    """
    total_L2 = 0.0
    l = 0.0
    while l < l_max:
        # Kernel K(l)
        kernel = math.exp(-l / omega_0) * (math.exp(l) - 1.0)
        
        # Sum over SH orders
        sh_sum = 0.0
        for j in range(0, max_j + 1):
            # Attenuation for order j
            A_j = math.exp(-0.5 * mu * l * j * (j + 1))
            
            # Sum over m
            m_sum = 0.0
            for m in range(-j, j + 1):
                if (j, m) in P_jm:
                    P_val = P_jm[(j, m)]
                    Y_val = eval_sh(j, m, n_hat)  # Standard SH evaluation [G]
                    
                    # Solve for physical distance s corresponding to optical depth l
                    s = solve_s_for_l(x, n_hat, b_func, l)
                    
                    # Get blurred radiance coefficient
                    L_blur_val = L_blur_jm_func(s, x, n_hat, j, m)
                    
                    m_sum += P_val * Y_val * L_blur_val
            
            sh_sum += A_j * m_sum
        
        # Add to total integral
        total_L2 += kernel * sh_sum * l_step
        
        l += l_step
        
    return total_L2

def solve_s_for_l(x, n_hat, b_func, target_l):
    """
    Solves for physical distance s such that optical depth l equals target_l.
    l = integral_0^s b(x - n_hat * s') ds'
    """
    # Source does not specify numerical method; uses simple forward integration [G]
    s = 0.0
    current_l = 0.0
    step = 0.01  # Small physical step
    while current_l < target_l:
        pos = x - n_hat * s
        b_val = b_func(pos)
        current_l += b_val * step
        s += step
        if current_l >= target_l:
            break
    return s

def eval_sh(j, m, n_hat):
    # Standard spherical harmonic evaluation Y_{jm}
    # Implementation depends on normalization convention [G]
    return 1.0
```

**Parameters:**
*   $\omega_0$: Single scattering albedo [S1, unofficial].
*   $\mu$: Scattering coefficient [S1, unofficial].
*   `max_j`: Truncation order for the spherical harmonic expansion. Not given in the sources.

**Edge Cases:**
Not given in the sources.

## Subtopics

### Multiple Scattering Motion Blur
A technique to handle motion blur in multiple scattering by averaging the radiance over an exposure time $T$ [S1, unofficial]. For camera motion, the camera position $\mathbf{x}$ and view vector $\hat{\mathbf{n}}$ become functions of time $t$ [S1, unofficial]. The static term $Y_{jm}(\hat{\mathbf{n}}) L_{blur}^{jm}(s, \mathbf{x}, \hat{\mathbf{n}})$ in the radiance calculation is replaced by the time average: $\frac{1}{T} \int_0^T dt \, Y_{jm}(\hat{\mathbf{n}}(t)) L_{blur}^{jm}(s(t), \mathbf{x}(t), \hat{\mathbf{n}}(t))$ [S1, unofficial]. This requires evaluating the SH basis and blurred radiance at intermediate time steps $t \in [0, T]$ and averaging the product [S1, unofficial].

## Operating characteristics
Not given in the sources.

## Background
The $L_{2+}$ approximation is derived from the work of Justin Tessen on volume rendering concepts [S1, unofficial]. It is part of a broader framework that uses spherical harmonics to approximate the phase function and radiance fields [S1, unofficial]. The method is described in the unofficial report "Concepts for Volume Rendering" [S1, unofficial].

## Sources
[S1] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
