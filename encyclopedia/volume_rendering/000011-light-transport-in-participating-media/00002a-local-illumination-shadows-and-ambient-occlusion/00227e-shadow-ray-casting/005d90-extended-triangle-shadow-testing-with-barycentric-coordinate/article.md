# Extended Triangle Shadow Testing with Barycentric Coordinates

Also called: Barycentric extension, Parker's method

## Overview
This method computes soft shadows (penumbra) by extending the geometric bounds of shadow-casting triangles and testing rays against these extended areas using barycentric coordinates to determine light attenuation [S1, unofficial]. Unlike classic shadow testing which returns a binary hit/miss result, this technique returns a continuous percentage value representing the fraction of the light source visible [S1, unofficial].

## How it works
**Inputs:**
- Ray origin $\mathbf{o}$ and direction $\mathbf{d}$ [G].
- Triangle vertices $\mathbf{v}_0, \mathbf{v}_1, \mathbf{v}_2$ [G].
- Extension distance parameter $E$, typically proportional to the distance from the ray origin to the triangle plane [S1, unofficial].

**Outputs:**
- Attenuation factor $A \in [0, 1]$, where $1$ is full illumination and $0$ is full occlusion [G].

**Data Structures:**
- Triangle vertices $\mathbf{v}_i$ (3D vectors) [G].
- Edge lengths $L_i$ opposite to vertex $\mathbf{v}_i$ [S1, unofficial].
- Barycentric coordinate ranges $[min_i, max_i]$ for each vertex $i \in \{0, 1, 2\}$ [S1, unofficial].

**Steps:**

1.  **Calculate Extension Ranges:**
    Determine the barycentric coordinate bounds for each vertex based on the desired physical extension distance $E$ [S1, unofficial]. For vertex $\mathbf{v}_i$ opposite an edge of length $L_i$, the range is:
    $$ min_i = -\frac{E}{L_i}, \quad max_i = 1 + \frac{E}{L_i} $$
    The standard triangle interior corresponds to coordinates in $[0, 1]$ (umbra) [S1, unofficial].

2.  **Ray-Triangle Intersection:**
    Perform a standard ray-triangle intersection test [G]. If the ray does not intersect the triangle, return $A = 1$ (no shadow) [G]. If it intersects, calculate the barycentric coordinates $(\lambda_0, \lambda_1, \lambda_2)$ of the intersection point [G].

3.  **Compute Attenuation:**
    For each barycentric coordinate $\lambda_i$, determine its contribution to attenuation based on its position relative to the extended range $[min_i, max_i]$ [S1, unofficial]. 
    - If $\lambda_i < 0$, it is in the penumbra outside the edge [S1, unofficial]. Let $a_i = \frac{0 - \lambda_i}{0 - min_i}$ [S1, unofficial].
    - If $\lambda_i > 1$, let $a_i = \frac{\lambda_i - 1}{max_i - 1}$ [S1, unofficial].
    - If $0 \le \lambda_i \le 1$, $a_i = 0$ (fully inside umbra) [S1, unofficial].
    Apply the S-curve falloff function to $a_i$ to avoid discontinuities at the penumbra edges:
    $$ f(a_i) = 3a_i^2 - 2a_i^3 $$
    where $a_i$ is clamped to $[0, 1]$ [S1, unofficial].

4.  **Combine Results:**
    The final attenuation $A$ is the maximum of the individual coordinate illumination factors (i.e., the least dimming effect), ensuring that the shadow is determined by the "tightest" constraint among the three vertices [S1, unofficial].
    $$ A = \max(f_0, f_1, f_2) $$
    Note: Hitting the extended triangle does not necessarily end testing; only full occlusion by the initial triangle does [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def extended_triangle_shadow(ray_o, ray_d, v0, v1, v2, E):
    # Standard ray-triangle intersection [G]
    hit, lambda0, lambda1, lambda2 = ray_triangle_intersect(ray_o, ray_d, v0, v1, v2)
    if not hit:
        return 1.0
    
    # Compute edge lengths opposite to each vertex
    L0 = math.sqrt(sum((v1[j] - v2[j])**2 for j in range(3)))
    L1 = math.sqrt(sum((v0[j] - v2[j])**2 for j in range(3)))
    L2 = math.sqrt(sum((v0[j] - v1[j])**2 for j in range(3)))
    
    # Compute ranges and illumination factors
    factors = []
    for lam, L in zip([lambda0, lambda1, lambda2], [L0, L1, L2]):
        mn, mx = -E / L, 1 + E / L
        if lam < 0:
            a = (0 - lam) / (0 - mn)
        elif lam > 1:
            a = (lam - 1) / (mx - 1)
        else:
            a = 0.0
        a = max(0.0, min(1.0, a))  # Clamp to [0, 1]
        f = 3 * a**2 - 2 * a**3    # S-curve falloff
        factors.append(f)
        
    # Return maximum illumination (least dimming)
    return max(factors)

def ray_triangle_intersect(o, d, v0, v1, v2):
    # Standard Möller–Trumbore intersection algorithm [G]
    # Returns (hit: bool, lambda0: float, lambda1: float, lambda2: float)
    pass
```

**Parameters:**
- **Extension Distance ($E$):** Proportional to the distance from the test location to the intersected plane [S1, unofficial]. A typical value might be $E = k \cdot \text{distance}$, where $k$ is a tuning constant [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Sharp Corners:** Using only barycentric coordinates results in a "chopped off" extended triangle with sharp corners, which can cause the penumbra to extend too far at sharp tips [S1, unofficial].
- **Discontinuities:** Linear falloff creates sharp slope changes at penumbra edges. The S-curve (Bernstein polynomial) is required for smoothness [S1, unofficial].
- **Efficiency:** The ray/triangle test is more complex than binary testing. The acceleration structure must account for the maximum increased size of the triangles when bounding [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Slightly higher than binary shadow testing due to barycentric calculation and S-curve evaluation [S1, unofficial]. The source notes it is "somewhat more expensive than classic shadow testing" and "not much more" [S1, unofficial].
- **Memory Complexity:** No additional memory required beyond standard triangle data [G].
- **Strengths:** Produces soft shadows without extra geometry; efficient enough for simple implementations [G].
- **Limitations:** Sharp corners can cause artifacts; requires careful tuning of extension distance [S1, unofficial].
- **When to use:** Real-time rendering where soft shadows are desired but sampling is too expensive; simple geometric occluders [G].
- **When not to use:** High-quality offline rendering requiring physically accurate penumbra; scenes with very sharp, thin occluders where corner artifacts are prominent [G].

## Background
This method was described by Steve Parker in *Ray Tracing News* Volume 12, Number 1 [S1, unofficial]. It is attributed to Parker's implementation for generating soft shadows by extending triangle edges and using barycentric coordinates for attenuation [S1, unofficial]. The technique was noted as suitable for implementation in renderers like POV-Ray or Rayshade at the time of publication [S1, unofficial].

## Sources
[S1] RTNv12n1.txt, https://realtimerendering.com/resources/RTNews/text/RTNv12n1.txt, fetched 2026-10-24 (unofficial)
