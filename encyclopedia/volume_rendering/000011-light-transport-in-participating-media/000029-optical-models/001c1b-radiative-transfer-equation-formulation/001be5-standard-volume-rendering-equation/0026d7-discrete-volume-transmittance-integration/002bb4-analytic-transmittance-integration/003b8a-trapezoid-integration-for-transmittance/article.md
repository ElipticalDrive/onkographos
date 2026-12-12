# Trapezoid Integration for Transmittance

Also called: Linear Segment Integration

## Overview
Trapezoid Integration for Transmittance computes the integral of transmittance over a linear segment within a skewed coordinate system where the domain exhibits a slope $c$, effectively accounting for varying distances to the box boundary [S1]. It builds on [Analytic Transmittance Integration](5116-analytic-transmittance-integration.md) and distinguishes itself from sibling methods like [Trapezoid-based Radiance Integration in Box Coordinates](9001-trapezoid-based-radiance-integration-in-box-coordinates.md) by providing a closed-form analytic solution for transmittance integration in homogeneous media that remains compatible with distance sampling, avoiding the need for numerical quadrature or traversal of the box outline in standard cases [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Camera ray start distance $t_{C,S}$, camera ray end distance $t_{C,E}$, exit distance at start $d_{E,S}$, exit distance at end $d_{E,E}$, extinction coefficient $\sigma_t$, and surface occlusion distance $t_S$ [S1].
*   **Outputs:** The integrated transmittance value $\mathcal{I}_{\text{trapezoid}}$ [S1].

**Data Structures:**
The method operates on scalar floating-point values representing geometric distances and optical properties [S1].

**Steps:**
1.  **Calculate Slope:** Compute the slope $c$ of the skewed coordinate system using the exit distances and camera ray distances at the segment boundaries:
    $$c = 1 + \frac{d_{\text{E,E}} - d_{\text{E,S}}}{t_{\text{C,E}} - t_{\text{C,S}}}$$
    [S1]

2.  **Clamp for Occlusion:** Determine the effective end distance $t_{C,B}$ by clamping the geometric end distance $t_{C,E}$ against the start distance $t_{C,S}$ and the distance to any occluding surface $t_S$:
    $$t_{C,B} = \text{clamp}(t_S, t_{C,S}, t_{C,E})$$
    [S1]

3.  **Compute Precomputed Terms:** Calculate the lower bound transmittance term $E_I$ and the upper bound term $E_u$:
    $$E_I = e^{-(t_{C,S}+d_{\text{E}, S})\sigma_t}$$
    $$E_u = e^{-\sigma_t (t_{C,B}-t_{C,S})^c}$$
    [S1]

4.  **Calculate Integral:** Compute the final transmittance integral $\mathcal{I}_{\text{trapezoid}}$:
    $$\mathcal{I}_{\text{trapezoid}} = E_I (1 - E_u)$$
    [S1]

5.  **Optimization:** Extract the product of the lower and upper bound parts ($E_I \cdot E_u$) outside the evaluation and assign it as the lower bound part at each consecutive evaluation ($E_I$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trapezoid_integration(t_c_s, t_c_e, d_e_s, d_e_e, sigma_t, t_s):
    # Step 1: Calculate slope c
    if t_c_e == t_c_s:
        c = 0.0
    else:
        c = 1.0 + (d_e_e - d_e_s) / (t_c_e - t_c_s)

    # Step 2: Clamp end distance for occlusion
    t_c_b = max(t_c_s, min(t_c_e, t_s))

    # Step 3: Handle numerical edge cases
    epsilon = 1e-6
    if abs(c) < epsilon or (t_c_e - t_c_s) < epsilon:
        e_i = math.exp(-(t_c_s + d_e_s) * sigma_t)
        return (t_c_b - t_c_s) * e_i

    # Step 4: Compute exponential terms
    e_i = math.exp(-(t_c_s + d_e_s) * sigma_t)
    exponent = -sigma_t * ((t_c_b - t_c_s) ** c)
    e_u = math.exp(exponent)

    # Step 5: Final result
    return e_i * (1.0 - e_u)
```
[G] The `clamp` function is implemented as `max(min_val, min(max_val, val))` to bound the value between the start distance and the occlusion surface. The epsilon check handles the singularity where $c \to 0$ or the segment length vanishes, as specified in the source [S1].

**Parameters:**
*   $\sigma_t$: Extinction coefficient [S1].
*   $t_S$: Distance to occluding surface [S1].
*   $\epsilon$: Numerical tolerance for zero-checks [S1].

**Edge Cases and Pitfalls:**
*   **Slope Zero:** When $c \to 0$, the formula degenerates and switches to a linear equation $T = (t_{C,B} - t_{C,S})E_I$ [S1].
*   **Zero Segment Size:** If $t_{C,E} - t_{C,S} < \epsilon$, the same linear approximation is used to avoid numerical instability [S1].
*   **Occlusion:** Failure to clamp $t_{C,B}$ by $t_S$ will result in incorrect transmittance if the ray intersects an opaque surface within the segment [S1].

## Subtopics

### Box Integration for Parallel/Opposite Vectors
Handles special cases where incident ($\tilde{\omega}_i$) and outgoing ($\tilde{\omega}_o$) light vectors are parallel or opposite, requiring separate solutions without traversing the outline [S1].
*   **Opposite Vectors:** If $\tilde{\omega}_i \cdot \tilde{\omega}_o < 0$, the end distance is set to zero and box transmittance is computed using trapezoid integration with parameters $(0, t_C, d_L, 0)$ [S1].
*   **Same Direction:** If vectors face the same direction, the end distance is the sum of distances to both exit points along incident ($d_L$) and outgoing ($t_C$) vectors, computing box transmittance with parameters $(0, t_C, d_L, d_L + t_C)$ [S1].

### Gobo-Extended Integration
Extends integration to collimated light sources with a gobo (convex binary map or stencil) [S1].
*   **Implementation:** Offset the starting point of the integration to lie on the gobo edge and limit the integration to the far end of the gobo [S1]. The result is exponentially attenuated by the distance from the camera origin to the start of the gobo [S1].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per segment, as it involves a constant number of arithmetic operations and exponentials [S1].
*   **Memory Complexity:** $O(1)$, requiring only scalar storage for distances and coefficients [S1].
*   **Strengths:** Provides a remarkably simple closed-form solution compatible with distance sampling [S1]. It avoids the computational cost of numerical integration or outline traversal for standard box intersections [S1].
*   **Limitations:** Limited to homogeneous media (constant $\sigma_t$) within the segment [S1]. Requires careful handling of numerical edge cases (zero slope, zero length) [S1].
*   **When to Use:** When rendering homogeneous participating media and an analytic solution for transmittance integration is preferred for performance and stability [S1].
*   **When Not to Use:** For inhomogeneous media where $\sigma_t$ varies significantly within the segment, or when non-homogeneous analytic solutions are required [S1].

## Background
The method was introduced in research on collimated whole volume light scattering in homogeneous finite media [S1]. It provides an efficient estimator for light transport that accounts for shadowing and allows distance sampling, addressing issues where samples might be placed towards back sections with lower attenuation [S1].

## Sources
[S1] Collimated Whole Volume Light Scattering in Homogeneous Finite Media, https://doi.org/10.1109/tvcg.2021.3135764, fetched 2026-10-27
