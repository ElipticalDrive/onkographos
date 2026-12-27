# Change of Variables for Volume Rendering Integral
Also called: Change of Variables: Volume, Surface Integral Formulation of VRI, Volume Rendering Integral Change of Variables

## Overview
This method transforms the volume rendering integral from a parameterization over ray direction and distance into a direct integration over the 3D spatial volume [S1, unofficial]. It replaces directional queries with direct spatial coordinates, enabling path integral formulations where the integration domain is the volume $\mathcal{V}$ rather than the solid angle $\mathcal{S}^2$ and distance $r$ [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: An observation point $\bx$, an integrand function $f(\bx')$, and a visibility function $V(\bx' \to \bx)$ [S1, unofficial].
- Output: The integral value over the volume $\mathcal{V}$ [S1, unofficial].

**Data Structures:**
- $\bx$: A generic observation point in space [S1, unofficial].
- $\bx'$: Integration variable position (3D vector) [S1, unofficial].
- $\mathcal{V}$: The integration domain (volume) [S1, unofficial].

**Numbered Steps:**
1. Start with the integral over solid angle $d\bo$ and distance $dr$ [S1, unofficial].
2. Define the spatial position as $\bx' = \bx + r\bo$ [G].
3. The differential volume element in spherical coordinates centered at $\bx$ is $dV = r^2 dr d\bo = \|\bx' - \bx\|^2 dr d\bo$ [G].
4. Rearrange to express the directional and distance measures as $dr d\bo = \frac{1}{\|\bx' - \bx\|^2} dV(\bx')$ [G].
5. Substitute into the original integral. The original distance limit $r \in [0, \|\raycast(\bx, \bo) - \bx\|]$ and the solid angle domain are replaced by the volume domain $\mathcal{V}$, with the visibility function $V(\bx' \to \bx)$ handling occlusion [S1, unofficial].

**Formula:**
The change of variables for the volume rendering integral is given by [S1, unofficial]:
$$ \int_{\mathcal{S}^2} \int_0^{\|\raycast(\bx, \bo) - \bx\|} f(\bx + r\bo) \, dr \, d\bo = \int_{\mathcal{V}} \frac{1}{\|\bx' - \bx\|^2} V(\bx' \to \bx) f(\bx') \, dV(\bx') $$

**Symbol Definitions:**
- $\mathcal{S}^2$: The unit sphere of directions [S1, unofficial].
- $\bx$: A generic observation point used in the rendering equation [S1, unofficial].
- $\bo$: A unit direction vector on $\mathcal{S}^2$ [S1, unofficial].
- $r$: Distance along the ray from $\bx$ [S1, unofficial].
- $\raycast(\bx, \bo)$: The boundary intersection point of the ray starting at $\bx$ in direction $\bo$, used as the upper limit for $r$ [S1, unofficial].
- $f(\bx')$: The integrand evaluated at position $\bx'$ [S1, unofficial].
- $\mathcal{V}$: The volume integration domain [S1, unofficial].
- $\|\bx' - \bx\|$: The Euclidean distance between the integration point $\bx'$ and the observation point $\bx$ [S1, unofficial].
- $V(\bx' \to \bx)$: The visibility function, which is 1 if the path from $\bx'$ to $\bx$ is unoccluded within the medium, and 0 otherwise [S1, unofficial].
- $dV(\bx')$: The differential volume element at $\bx'$ [S1, unofficial].

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- **Singularity at $\bx' = \bx$**: The term $\frac{1}{\|\bx' - \bx\|^2}$ becomes singular when the integration point coincides with the observation point [G]. In practice, this is handled by the behavior of $f(\bx')$ or by excluding a small neighborhood around $\bx$ [G].
- **Boundary Handling**: The original integral limits $r$ to the boundary of the volume [S1, unofficial]. The volume integral implicitly handles this via the domain $\mathcal{V}$ and the visibility function [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import random

def change_of_variables_volume_integral(view_point, bounds, integrand_func, visibility_func, num_samples):
    """
    Estimates the volume rendering integral using Monte Carlo sampling over a bounding box.
    Implements: integral_V (1 / ||x' - x||^2) * V(x' -> x) * f(x') dV(x')
    """
    min_pt, max_pt = bounds
    volume = (max_pt[0] - min_pt[0]) * (max_pt[1] - min_pt[1]) * (max_pt[2] - min_pt[2])
    total = 0.0
    
    for _ in range(num_samples):
        # Sample uniformly in bounding box [G]
        x = min_pt[0] + (max_pt[0] - min_pt[0]) * random.random()
        y = min_pt[1] + (max_pt[1] - min_pt[1]) * random.random()
        z = min_pt[2] + (max_pt[2] - min_pt[2]) * random.random()
        bx_prime = (x, y, z)
        
        dx = x - view_point[0]
        dy = y - view_point[1]
        dz = z - view_point[2]
        dist_sq = dx*dx + dy*dy + dz*dz
        
        if dist_sq < 1e-8:
            continue
            
        weight = 1.0 / dist_sq
        vis = visibility_func(bx_prime, view_point)
        f_val = integrand_func(bx_prime)
        total += weight * vis * f_val
        
    # Monte Carlo estimator scales by volume / samples [G]
    return total * volume / num_samples
```

## Subtopics

### Change of Variables for Surface Integration
This is the surface analog of the volume change of variables [S1, unofficial]. It transforms the integral over solid angle $\mathcal{S}^2$ to an integral over surface area $\mathcal{M}$ [S1, unofficial]. It replaces directional queries with direct spatial coordinates on the surface [S1, unofficial].
**Formula:**
$$ \int_{\mathcal{S}^2} f(\raycast(\bx, \bo)) \, d\bo = \int_{\mathcal{M}} f(\bx') \frac{|\vec{n}' \cdot \bo_{\bx \bx'}|}{\|\bx' - \bx\|^2} V(\bx' \to \bx) \, dA(\bx') $$
**Parameters:**
- $V(\bx' \to \bx)$: Visibility function (1 if visible, 0 if occluded) [S1, unofficial].
- $\bo_{\bx \bx'}$: Direction from $\bx$ to $\bx'$ [S1, unofficial].
- $\vec{n}'$: Normal vector at $\bx'$ [S1, unofficial].
- $dA(\bx')$: Differential area element at $\bx'$ [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Strengths**: Provides a unified framework for path integral formulations, treating volume and surface contributions similarly [S1, unofficial].
- **Limitations**: Not given in the sources.
- **When to use**: Not given in the sources.
- **When not to use**: Not given in the sources.

## Background
This formulation is derived from the principles of light transport in participating media and is used in the context of the volume rendering equation [S1, unofficial]. It is presented in the notes on the Volume Rendering Equation 2, which discusses the measurement equation and the path integral formulation of light transport [S1, unofficial].

## Sources
[S1] ボリュームレンダリング方程式(Volume Rendering Equation) 2, https://rayspace.xyz/notes/VLTE2/, fetched 2026-10-30 (unofficial)
