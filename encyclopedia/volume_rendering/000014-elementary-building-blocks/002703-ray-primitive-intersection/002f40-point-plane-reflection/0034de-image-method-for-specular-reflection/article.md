# Image Method for Specular Reflection

Also called: Image Method (IM), Method of Images, Unfolded reflection

## Overview
The Image Method (IM) is a geometric technique that determines the specular hit point and path length on a planar surface by mirroring the receiver (or source) across the reflecting plane, converting the broken emitter–surface–receiver path into a straight line [S1, unofficial]. Unlike angle search methods, IM provides a deterministic, closed-form solution for the hit point and angles without iterative optimization [S1, unofficial]. It is limited to specular reflections on planar surfaces, whereas Fermat-Path-Tracing (FPT) and Min-Path-Tracing (MPT) can simulate arbitrary numbers of diffractions or reflections [S2].

## How it works
**Inputs and Outputs**
*   **Inputs:** Source position $S = (x_S, y_S)$, receiver position $R = (x_R, y_R)$, and reflecting plane height $h$ for a horizontal plane at $y=h$ [S1, unofficial]. Horizontal distance $\Delta x = |x_R - x_S|$ [S1, unofficial].
*   **Outputs:** Hit point $x_B$ on the surface, path length $\ell(h)$, and incident/reflected angle $\theta_i = \theta_r$ [S1, unofficial].

**Data Structures**
The method operates on scalar coordinates and basic geometric primitives [S1, unofficial].

**Steps**
1.  **Mirror the Receiver:** Reflect the receiver position $R$ across the plane to obtain the image point $R'$ [S1, unofficial]. For a horizontal plane at height $h$, the vertical coordinate of the image is $y_{R'} = 2h - y_R$ and the horizontal coordinate remains $x_{R'} = x_R$ [S1, unofficial].
2.  **Construct Straight Line:** Form a straight line segment from the source $S$ to the image $R'$ [S1, unofficial].
3.  **Calculate Path Length:** The path length $\ell(h)$ is the Euclidean distance between $S$ and $R'$ [S1, unofficial]:
    $$ \ell(h) = \sqrt{\Delta x^2 + (2h - y_S - y_R)^2} $$
4.  **Determine Hit Point:** The specular hit point $x_B$ is the intersection of the line segment $S \to R'$ with the plane $y=h$ [S1, unofficial]:
    $$ x_B = x_S + \frac{(h - y_S)(x_R - x_S)}{2h - y_S - y_R} $$
5.  **Calculate Angles:** The incident and reflected angles are equal and determined by the geometry [S1, unofficial]:
    $$ \theta_i = \theta_r = \arctan\left( \frac{|x_R - x_S|}{|2h - y_S - y_R|} \right) $$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def image_method_specular_reflection(x_s, y_s, x_r, y_r, h):
    """
    Calculate specular reflection hit point and path length using the Image Method.
    
    Args:
        x_s, y_s: Source coordinates.
        x_r, y_r: Receiver coordinates.
        h: Height of the horizontal reflecting plane.
        
    Returns:
        x_b: Hit point x-coordinate on the plane.
        path_length: Total path length S -> Surface -> R.
        angle: Incident/reflected angle in radians.
    """
    delta_x = abs(x_r - x_s)
    vertical_diff = 2 * h - y_s - y_r
    
    path_length = math.sqrt(delta_x**2 + vertical_diff**2)
    
    if vertical_diff == 0:
        # Not given in the sources.
        x_b = None
    else:
        x_b = x_s + ((h - y_s) * (x_r - x_s)) / vertical_diff
        
    angle = math.atan(delta_x / abs(vertical_diff))
    
    return x_b, path_length, angle
```

**Parameters and Typical Values**
*   $h$: Plane height. Specific typical values are not provided, but an example scene yields a path length of 660.41 units, a hit point of 356.42, and an angle of 53.37° [S1, unofficial].
*   $\Delta x$: Horizontal separation. Specific typical values are not provided, but an example scene yields a path length of 660.41 units, a hit point of 356.42, and an angle of 53.37° [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Derivative Validity:** The derivative $\frac{\partial \ell}{\partial h} = \frac{2(2h - y_S - y_R)}{\ell(h)}$ applies only to a nonzero-length path while the same valid reflection branch is retained [S1, unofficial]. If the path topology changes (e.g., hit point moves off the surface), the derivative is invalid [S1, unofficial].
*   **Degenerate Input:** If $2h - y_S - y_R = 0$, the denominator in the hit point calculation becomes zero [S1, unofficial]. This occurs when the source and receiver are symmetric with respect to the plane height, making the unfolded line horizontal and parallel to the plane [G].

## Operating characteristics
*   **Time Complexity:** $O(1)$, as it involves a constant number of arithmetic operations [G].
*   **Memory Complexity:** $O(1)$, requiring only a few scalar variables [G].
*   **Strengths:** Deterministic, closed-form solution; no iterative optimization required; differentiable with respect to geometric parameters [S1, unofficial].
*   **Limitations:** Limited to specular reflections on planar surfaces [S2]. Cannot handle multiple reflections or diffractions directly [S2].
*   **When to Use:** Used for specular reflections on planar surfaces where a deterministic, closed-form solution is required [S1, unofficial].
*   **When Not to Use:** For complex scenes with multiple reflections, diffractions, or non-planar surfaces [S2].

## Background
In differentiable ray tracing, the method provides analytical gradients for path lengths and hit points, facilitating optimization of geometry and material parameters in radio network simulations [S1, unofficial]. It is implemented in frameworks like Sionna RT for differentiable ray tracing [S1, unofficial].

## Sources
[S1] Differentiable ray tracing — from paths to gradients | Bai Liping, https://bailiping.com/differentiable-ray-tracing/, fetched 2026-10-28 (unofficial)
[S2] Fully Differentiable Ray Tracing via Discontinuity Smoothing for Radio Network Optimization, https://doi.org/10.23919/eucap60739.2024.10501570, fetched 2026-10-29
