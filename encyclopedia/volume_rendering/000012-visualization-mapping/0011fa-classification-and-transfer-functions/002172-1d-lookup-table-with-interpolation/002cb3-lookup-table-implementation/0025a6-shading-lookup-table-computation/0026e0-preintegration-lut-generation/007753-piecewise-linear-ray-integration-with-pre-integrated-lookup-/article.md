# Piecewise Linear Ray Integration with Pre-integrated Lookup Table

Also called: Gamma-based Pre-integration, Linear Luminance Integration, Williams and Max piecewise linear luminance solution

## Overview
This method evaluates the volume rendering integral for a single cell by assuming piecewise linear variation of luminance and attenuation coefficients across the cell depth [S1]. It solves the rendering equation analytically for linear profiles, allowing the result to be computed via a pre-computed 2D lookup table indexed by the products of attenuation coefficients and cell depth [S1]. This approach reduces computational cost compared to previous approaches while maintaining higher accuracy than piecewise constant approximations [S1]. It builds on [Preintegration LUT Generation](3895-preintegration-lut-generation.md) by providing the specific analytical solution and table indexing strategy for linear profiles [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   $I_0$: Incident background intensity (scalar or vector) [S1].
*   $L_b$: Luminance at the back of the cell ($s=D$) [S1].
*   $L_f$: Luminance at the front of the cell ($s=0$) [S1].
*   $\tau_b$: Attenuation coefficient at the back of the cell [S1].
*   $\tau_f$: Attenuation coefficient at the front of the cell [S1].
*   $D$: Depth of the cell along the ray [S1].

**Outputs:**
*   $I_D$: Transmitted intensity through the cell [S1].

### Data Structures
**Pre-integration Lookup Table (LUT):**
*   A 2D texture or array indexed by normalized variables $\tau_b D$ and $\tau_f D$ [S1].
*   The table stores the value of the integral term $\Psi_{\tau_b D, \tau_f D}$ [S1].
*   Dimensions must cover the range of possible $\tau D$ products, though the domain is unbounded and cell sizes vary, requiring careful domain selection or normalization [S1].

### Formulas
The general volume rendering integral is:
$$I_D = I_0 e^{-\int_0^D \tau(t) dt} + \int_0^D L(s) \tau(s) e^{-\int_s^D \tau(t) dt} ds$$

Assuming linear profiles for luminance $L(s)$ and attenuation $\tau(s)$:
$$L(s) = L_b \left(1 - \frac{s}{D}\right) + L_f \frac{s}{D}$$
$$\tau(s) = \tau_b \left(1 - \frac{s}{D}\right) + \tau_f \frac{s}{D}$$

Define the normalized variables:
$$u = \tau_b D$$
$$v = \tau_f D$$

The exponential attenuation factor is computed as:
$$E = e^{-\frac{1}{2}(u+v)}$$

The pre-integrated integral term is defined as:
$$\Psi_{u,v} = \int_0^1 e^{-\int_s^1 (u(1-t) + vt) dt} ds$$

The final intensity $I_D$ is computed as a linear combination:
$$I_D = I_0 E + L_b C_b(u,v) + L_f C_f(u,v)$$

Where the coefficients are:
$$C_b(u,v) = \frac{E - \Psi_{u,v}}{u - v} u$$
$$C_f(u,v) = \frac{\Psi_{u,v} - E}{u - v} v$$

*Note: When $u \approx v$, the coefficients are evaluated using the limit form $C_b = E(1 - u/2)$ and $C_f = E(u/2)$ [G].*

### Steps
1. **Compute Products:** Calculate $u = \tau_b D$ and $v = \tau_f D$ [S1].
2. **Compute Attenuation Factor:** Calculate $E = e^{-\frac{1}{2}(u+v)}$ [S1].
3. **Lookup:** Query the pre-integration LUT using indices $(u, v)$ to retrieve $\Psi_{u,v}$ [S1].
4. **Compute Coefficients:** Calculate $C_b(u,v)$ and $C_f(u,v)$ using the formulas above, handling the $u \approx v$ case with the limit form [S1].
5. **Combine:** Compute $I_D = I_0 E + L_b C_b + L_f C_f$ [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def piecewise_linear_preintegrated_render(I0, Lb, Lf, tau_b, tau_f, D, lut):
    """
    Renders a single cell using piecewise linear pre-integration.
    
    Args:
        I0: Background intensity.
        Lb: Luminance at back of cell.
        Lf: Luminance at front of cell.
        tau_b: Attenuation at back of cell.
        tau_f: Attenuation at front of cell.
        D: Cell depth.
        lut: 2D lookup table indexed by (tau_b * D, tau_f * D).
        
    Returns:
        I_D: Transmitted intensity.
    """
    u = tau_b * D
    v = tau_f * D
    E = math.exp(-0.5 * (u + v))
    psi = lut.sample(u, v)  # [G] Standard 2D texture lookup with interpolation
    
    if abs(u - v) < 1e-6:
        coeff_b = E * (1.0 - u / 2.0)
        coeff_f = E * (u / 2.0)
    else:
        coeff_b = (E - psi) * u / (u - v)
        coeff_f = (psi - E) * v / (u - v)
        
    return I0 * E + Lb * coeff_b + Lf * coeff_f
```

## Operating characteristics
*   **Time Complexity:** $O(1)$ per cell after LUT lookup, dominated by two multiplications and one exponential calculation [S1].
*   **Memory Complexity:** $O(N^2)$ for the 2D LUT, where $N$ is the resolution of the table in each dimension [S1].
*   **Accuracy:** Higher than piecewise constant (stair function) methods, with error 3 times lower for normal distribution estimations [S1].
*   **Limitations:** The domain of $\tau D$ is unbounded, requiring careful selection of LUT dimensions or normalization strategies [S1].

## Background
This method was proposed by Williams, Max, et al. in the paper "A Fast High Accuracy Volume Renderer for Unstructured Grids" (VolVis 2004) [S1]. It addresses the computational cost of accurate volume rendering by pre-integrating the linear luminance and attenuation profiles [S1].

## Sources
[S1] A Fast High Accuracy Volume Renderer for Unstructured ..., https://www.kennethmoreland.com/partial-pre-integration/volvis04.pdf, fetched 2026-10-28
