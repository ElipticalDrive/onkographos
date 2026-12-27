# Interval Raymarching
## Overview
Interval Raymarching accelerates signed distance field (SDF) raymarching by evaluating the SDF over a ray interval using affine or interval arithmetic instead of a single point [S1, unofficial]. It replaces the linear convergence of sphere tracing with phi-degree convergence via the method of secants, using arithmetic bounds to verify if a surface intersection is possible within the interval [S1, unofficial].
## How it works
**Inputs:** Ray origin $\mathbf{o}$, normalized ray direction $\mathbf{d}$, SDF function $f(\mathbf{p})$, termination epsilon $\epsilon$, and step size $\Delta t$ [G].
**Outputs:** Hit status, intersection distance $t$, and surface normal $\mathbf{n}$ [G].

**Data Structures:**
*   **Affine Form:** A representation of the SDF value over a ray interval $[t_{\text{start}}, t_{\text{end}}]$ as a linear function of the position along the ray plus an error bound [S1, unofficial].
*   **Interval Bounds:** The computed minimum and maximum values of the affine form over the interval [G].

**Numbered Steps:**
1. Define a ray interval $[t_{\text{start}}, t_{\text{end}}]$ along the ray [G].
2. Evaluate the SDF over the interval using affine or interval arithmetic to obtain an affine form representing the SDF value as a linear function of position plus an error bound [S1, unofficial].
3. Check if the affine form's bounds contain zero to verify if an intersection is possible within the interval [S1, unofficial].
4. If the bounds do not contain zero, advance the interval forward along the ray and repeat from step 2 [G].
5. If the bounds contain zero, use the linear component of the affine form to reliably interpolate the zero crossing using the method of secants [S1, unofficial].
6. Evaluate the SDF at the interpolated zero crossing; if the absolute value is less than $\epsilon$, compute the surface normal and terminate [G].
7. If not converged, refine the interval around the interpolated zero or advance to it and repeat from step 2 [G].

**Formulas:**
*   **Affine Form Evaluation:** The affine form approximates the SDF over the interval as a linear function of position plus an error bound [S1, unofficial].
*   **Bounds & Zero Check:** The interval contains zero if the computed lower bound $\le 0 \le$ upper bound [G].
*   **Secant Interpolation:** $t_{\text{zero}} = t_{\text{start}} - \frac{c}{m}$, where $c$ is the affine form value at $t_{\text{start}}$ and $m$ is the linear slope [S1, unofficial][G].

**Parameters:**
*   $\epsilon$: Epsilon for gradient approximation and termination. Should be comparable to the projected pixel size to attenuate aliasing of surface bumps with pixel sampling [S1, unofficial].
*   $\Delta t$: Step size. Not given in the sources [G].

**Edge Cases and Pitfalls:**
*   **Underestimate SDF:** If the SDF function underestimates the true surface distance, the algorithm may fail to detect intersections or produce incorrect results [S1, unofficial].
*   **Conservative SDFs:** Conservative-estimate SDFs are required for the algorithm to function correctly [S1, unofficial].
*   **Affine Error Bound:** If the error bound is too large, the interval check may always return "contains zero," leading to excessive refinement [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def interval_raymarch(ray_origin, ray_direction, sdf_func, epsilon, step_size):
    """
    Performs interval raymarching using affine arithmetic to find SDF intersections.
    """
    t = 0.0
    while True:
        t_end = t + step_size
        
        # Evaluate SDF at interval endpoints [G]
        p_start = (ray_origin[0] + ray_direction[0]*t, ray_origin[1] + ray_direction[1]*t, ray_origin[2] + ray_direction[2]*t)
        p_end = (ray_origin[0] + ray_direction[0]*t_end, ray_origin[1] + ray_direction[1]*t_end, ray_origin[2] + ray_direction[2]*t_end)
        f_start = sdf_func(p_start)
        f_end = sdf_func(p_end)
        
        # Construct affine form: linear interpolation plus conservative error bound [G]
        c = f_start
        m = (f_end - f_start) / step_size
        e = abs(f_end - f_start) / 2.0
        
        # Check bounds [G]
        lower = c - e
        upper = c + e
        if lower > 0 or upper < 0:
            t = t_end
            continue
            
        # Secant interpolation for zero crossing [S1, unofficial]
        if abs(m) < 1e-8:
            t = t_end
            continue
        t_zero = t - c / m
        
        # Evaluate at interpolated point [G]
        p_zero = (ray_origin[0] + ray_direction[0]*t_zero, ray_origin[1] + ray_direction[1]*t_zero, ray_origin[2] + ray_direction[2]*t_zero)
        f_zero = sdf_func(p_zero)
        
        if abs(f_zero) < epsilon:
            normal = compute_normal(sdf_func, p_zero, epsilon)
            return True, t_zero, normal
            
        # Refine or advance [G]
        t = t_zero
        
    return False, t, None

def compute_normal(sdf_func, point, h):
    """Estimates surface normal using central finite differences [G]."""
    dx = (sdf_func((point[0]+h, point[1], point[2])) - sdf_func((point[0]-h, point[1], point[2]))) / (2*h)
    dy = (sdf_func((point[0], point[1]+h, point[2])) - sdf_func((point[0], point[1]-h, point[2]))) / (2*h)
    dz = (sdf_func((point[0], point[1], point[2]+h)) - sdf_func((point[0], point[1], point[2]-h))) / (2*h)
    return normalize((dx, dy, dz))

def normalize(v):
    length = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if length == 0: return (0, 0, 0)
    return (v[0]/length, v[1]/length, v[2]/length)
```
## Subtopics

### Reduced Affine Arithmetic
A variant that uses reduced affine arithmetic to tighten the error bound compared to simple interval arithmetic, improving precision for complex SDFs [S1, unofficial]. Choose when standard interval arithmetic yields overly pessimistic bounds [G].

### Interval Arithmetic Raytracing
A broader category that applies interval arithmetic to general implicit functions for raytracing, not limited to SDFs [S1, unofficial]. Choose when dealing with non-distance-based implicit surfaces [G].

## Operating characteristics
*   **Time Complexity:** Superlinear (phi-degree) convergence reduces iteration counts compared to linear sphere tracing, but each iteration requires more expensive affine arithmetic operations [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [G].
*   **Measured Performance:** Not given in the sources [G].
*   **Strengths:** Faster convergence for SDFs; inherently approximates gradients for lighting; avoids penetration issues through interval checking [S1, unofficial].
*   **Limitations:** Requires conservative SDFs; affine arithmetic implementation complexity; large error bounds may cause excessive refinement [S1, unofficial].
*   **When to Use:** When rendering complex SDF scenes with high iteration counts in standard sphere tracing; when gradient information is needed for lighting [S1, unofficial].
*   **When Not to Use:** When the SDF cannot be guaranteed to be a conservative overestimate [S1, unofficial].

## Background
Interval Raymarching was proposed by Kragen Javier Sitaker in 2019, inspired by discussions with banyaszvonat and prior work on interval arithmetic in raytracing by Jorge Eliecer Florez Diaz [S1, unofficial]. It builds on the popularity of SDF raymarching in the demoscene and Christopher Olah's ImplicitCAD solid-modeling system [S1, unofficial]. The technique leverages affine arithmetic to achieve faster convergence than the linear convergence of sphere tracing [S1, unofficial].

## Sources
[S1] Interval raymarching ⁑ Dercuano, https://dercuano.github.io/notes/interval-raymarching.html, fetched 2026-10-30 (unofficial)
