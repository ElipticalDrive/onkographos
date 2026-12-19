# Circular-cubic lens


## Overview
A magnification lens variant that applies a circular-cubic distortion function to enlarge a selected region of interest within a volume [S1]. It is distinguished from sibling lenses by its specific radial distortion profile, allowing for simultaneous exposure of internal anatomy via clipping and magnification [S1].

## How it works
**Inputs and Outputs:**
*   Input: Ray direction $\mathbf{d}$, lens center position $\mathbf{c}$, lens radius $R$, and magnification factor $M$ [G].
*   Output: Modified ray direction $\mathbf{d}'$ [G].

**Data Structures:**
No specific complex data structures are required beyond scalar parameters for the lens center, radius, and magnification [G].

**Method:**
The lens modifies the ray direction based on the distance of the ray's intersection with a virtual lens plane from the lens center [G]. Let $\mathbf{u}$ be the 2D vector representing the offset of the ray's intersection point on the lens plane from the lens center $\mathbf{c}$ [G]. Let $r = \|\mathbf{u}\|$ be the radial distance [G].

1.  Calculate the normalized radial distance $\rho = r / R$ [G].
2.  Determine the distortion factor $f(\rho)$ using the circular-cubic function:
    $$
    f(\rho) = \begin{cases} 
    1 + (M - 1)(1 - \rho^3) & \text{if } \rho \le 1 \\
    1 & \text{if } \rho > 1 
    \end{cases}
    $$
    This function maps $\rho=0$ to $M$ and $\rho=1$ to $1$ [G].
3.  Compute the new direction $\mathbf{d}'$ by distorting the intersection point $\mathbf{p}$ on the virtual lens plane at distance $z_{\text{lens}}$ from the camera origin $\mathbf{o}$:
    $$
    \mathbf{p}' = \mathbf{c} + f(\rho)(\mathbf{p} - \mathbf{c})
    $$
    The new ray direction is then:
    $$
    \mathbf{d}' = \text{normalize}(\mathbf{p}' - \mathbf{o})
    $$
    [G]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def circular_cubic_lens(ray_origin, ray_direction, lens_center, lens_radius, magnification, lens_plane_z):
    t = lens_plane_z / ray_direction.z
    p = ray_origin + t * ray_direction
    u = p[:2] - lens_center[:2]
    r = math.sqrt(u[0]**2 + u[1]**2)
    rho = r / lens_radius
    if rho <= 1.0:
        f = 1.0 + (magnification - 1.0) * (1.0 - rho**3)
    else:
        f = 1.0
    p_prime = lens_center[:2] + f * u
    p_prime = np.array([p_prime[0], p_prime[1], lens_plane_z])
    new_direction = p_prime - ray_origin
    return new_direction / np.linalg.norm(new_direction)
```
[G]

**Parameters:**
*   $M$: Magnification factor. Typical value $> 1$ [G].
*   $R$: Lens radius. Not given in the sources [S1].
*   $\mathbf{c}$: Lens center. Not given in the sources [S1].

**Edge Cases:**
*   $\rho > 1$: The lens has no effect; the ray passes through unchanged [G].
*   Precision: The cubic falloff ensures $f(\rho)$ is continuous at $\rho=1$, but the derivative $f'(\rho) = -3(M-1)\rho^2$ evaluates to $-3(M-1)$ at $\rho=1$, creating a discontinuity in the derivative when switching to the constant region $\rho > 1$ [G]. This may cause visible boundary artifacts if not blended [G].

## Subtopics

### Orbit-located magnification lens
A specific application of the circular-cubic lens where the lens center is positioned within the right orbit of a skull volume to magnify adjacent internal structures [S1]. It is chosen when the region of interest is anatomically constrained and requires high magnification of surrounding tissues without distorting the entire view [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$ per ray for the distortion calculation [G].
*   **Memory Complexity:** $O(1)$ for lens parameters [G].
*   **Performance:** Interactive performance is maintained as the distortion is a simple mathematical operation per ray [G].
*   **Strengths:** Provides high magnification for specific regions while preserving context outside the lens [G].
*   **Limitations:** Distortion is limited to a circular region [G].
*   **When to use:** When a specific, roughly circular region needs significant magnification (e.g., nasal passages, orbit structures) [S1, G].
*   **When not to use:** When the region of interest is non-circular or when global context preservation is more critical than local magnification [G].

## Background
The circular-cubic lens was introduced in the paper "A magnification lens for interactive volume visualization" [S1]. It was applied to clipped CT data sets to simultaneously expose internal anatomy via a clipping plane and magnify the nasal passages [S1]. It is a variant of the general magnifier lens concept [G].

## Sources
[S1] A magnification lens for interactive volume visualization, https://doi.org/10.1109/pccga.2001.962877, fetched 2026-10-26
