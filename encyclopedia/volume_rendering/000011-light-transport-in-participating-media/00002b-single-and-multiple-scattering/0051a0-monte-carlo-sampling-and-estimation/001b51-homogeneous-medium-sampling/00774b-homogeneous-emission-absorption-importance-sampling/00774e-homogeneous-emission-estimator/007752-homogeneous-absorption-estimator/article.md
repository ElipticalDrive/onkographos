# Homogeneous Absorption Estimator


## Overview
Estimates radiance in a participating medium where scattering and emission are zero ($\sigma_s = \sigma_e = 0$), leaving only absorption [S1, unofficial]. It solves the specific case where the radiative transfer equation reduces to a direct transmittance calculation from the endpoint light source [S1, unofficial]. It is distinct from the [Homogeneous Emission Estimator](23698-homogeneous-emission-estimator.md) because it handles no emission integral, and from [Homogeneous Emission + Absorption](23698-homogeneous-emission-estimator.md) because it ignores the emission term entirely [G].

## How it works
**Inputs and Outputs:**
*   Input: Endpoint radiance $L_e(\mathbf{y}, \omega)$, absorption coefficient $\sigma_a$, start point $\mathbf{x}$, end point $\mathbf{y}$, direction $\omega$ [S1, unofficial].
*   Output: Estimated radiance $L(\mathbf{x}, \omega)$ [S1, unofficial].

**Data Structures:**
*   Standard 3D vectors for positions and directions [G].
*   Scalar floats for coefficients [G].

**Steps:**
1.  Calculate the distance $d = \|\mathbf{y} - \mathbf{x}\|$ [G].
2.  Calculate the transmittance $\tau(\mathbf{x}, \mathbf{y}) = \exp(-\sigma_a d)$ [S1, unofficial].
3.  Compute the result: $L(\mathbf{x}, \omega) = \tau(\mathbf{x}, \mathbf{y}) L_e(\mathbf{y}, \omega)$ [S1, unofficial].

**Formulas:**
$$L(\mathbf{x}, \omega) = \exp(-\sigma_a \|\mathbf{y} - \mathbf{x}\|) L_e(\mathbf{y}, \omega)$$

Where:
*   $\sigma_a$: Absorption coefficient ($\sigma_s = 0$) [S1, unofficial].
*   $\mathbf{x}$: Camera/interaction point [G].
*   $\mathbf{y}$: Light source or boundary point [G].
*   $L_e(\mathbf{y}, \omega)$: Emitted radiance at $\mathbf{y}$ in direction $\omega$ [S1, unofficial].

**Parameters:**
*   $\sigma_a$: Typically derived from the medium's density and absorption cross-section [G].

**Edge Cases:**
*   If $\sigma_a = 0$, transmittance is 1.0 [G].
*   If $d = 0$, transmittance is 1.0 [G].
*   Numerical stability: For very large $\sigma_a d$, $\exp(-\sigma_a d)$ underflows to 0 [G]. This is correct behavior but may cause zero-contributions in path tracing if not handled via Russian Roulette or direct lighting checks [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def homogeneous_absorption_estimator(x, y, sigma_a, L_e_at_y):
    """Estimates radiance at x from y through a homogeneous absorbing medium [S1, unofficial]."""
    delta = (y[0] - x[0], y[1] - x[1], y[2] - x[2])
    distance = math.sqrt(delta[0]**2 + delta[1]**2 + delta[2]**2)
    
    if distance < 1e-6:
        transmittance = 1.0
    else:
        transmittance = math.exp(-sigma_a * distance)
        
    return transmittance * L_e_at_y
```

## Subtopics

### Homogeneous Participating Medium Sampling
Analytic free-flight sampling and transmittance for a homogeneous medium using RGB coefficients, ported from pbrt-v4 [S2, unofficial]. A channel is picked at random and the result is weighted by the average pdf over the RGB channels (one-sample MIS over channels) [S2, unofficial].

**Steps:**
1.  Calculate total extinction coefficient: $\sigma_T = \sigma_A + \sigma_S$ [S2, unofficial].
2.  Select a random channel index: `channel = min(int(uChannel * 3.0f), 2)` [S2, unofficial].
3.  Calculate collision distance $t$: if $\sigma_C > 0$, $t = t_0 - \log(1.0 - u_{\text{Distance}}) / \sigma_C$; else $t = t_1$ [S2, unofficial].
4.  If $t < t_1$ (scattering event), calculate transmittance $Tr = \exp(-\sigma_t (t - t_0))$, $\text{pdf} = \text{dot}(\sigma_t \cdot Tr, (1/3, 1/3, 1/3))$, and weight $= \sigma_s Tr / \text{pdf}$ [S2, unofficial].
5.  If $t \ge t_1$ (passed through), calculate transmittance $Tr = \exp(-\sigma_t (t_1 - t_0))$, $\text{pdf} = \text{dot}(Tr, (1/3, 1/3, 1/3))$, and weight $= Tr / \text{pdf}$ [S2, unofficial].

**Parameters:**
*   `gData.mediumSigmaA`: Absorption coefficient multiplier [S2, unofficial].
*   `gData.mediumSigmaS`: Scattering coefficient multiplier [S2, unofficial].
*   `gData.mediumDensity`: Density multiplier applied to base coefficients [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per evaluation [G].
*   **Memory Complexity:** $O(1)$ [G].
*   **Strengths:** Exact solution for the specific case; no sampling variance; extremely fast [G].
*   **Limitations:** Only applicable when $\sigma_s = 0$ and $\epsilon = 0$. Cannot handle scattering or emission [S1, unofficial].
*   **When to use:** Direct lighting calculations in purely absorbing media or as a base case in more complex estimators [G].
*   **When not to use:** If scattering or emission is present [G].

## Background
This method is derived from the radiative transfer equation for homogeneous media [S1, unofficial]. It is discussed in the context of volumetric path tracing as a baseline case before introducing emission and scattering [S1, unofficial]. The implementation details for RGB channel sampling are found in reference path tracing code [S2, unofficial].

## Sources
[S1] PDF Volumetric Path Tracing - Department of Computer Science, https://www.cs.cornell.edu/courses/cs6630/2012sp/notes/09volpath.pdf, fetched 2026-10-27 (unofficial)
[S2] zhou-l/myReferencePT_w_volRen, https://github.com/zhou-l/myReferencePT_w_volRen, fetched 2026-11-03 (unofficial)
