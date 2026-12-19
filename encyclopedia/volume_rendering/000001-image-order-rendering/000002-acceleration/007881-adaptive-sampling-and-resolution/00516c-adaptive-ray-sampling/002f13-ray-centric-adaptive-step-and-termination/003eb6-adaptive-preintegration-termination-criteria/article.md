# Adaptive Preintegration Termination Criteria

Also called: Preintegration-based Adaptive Termination

## Overview
Adaptive Preintegration Termination Criteria is a recursive subdivision method for volume rendering that determines when a ray segment is sufficiently sampled to stop further refinement [S1, unofficial]. It solves the problem of balancing rendering accuracy against computational cost by estimating the error in the preintegrated volume integral approximation [S1, unofficial]. Unlike sibling methods that rely on local gradient magnitude or variance metrics, this method compares the color contribution of a segment against its two halves, adapting the sampling density based on the resulting change in accumulated color weighted by remaining opacity [S1, unofficial]. It builds on shared principles of [Ray-Centric Adaptive Step and Termination](5938-ray-centric-adaptive-step-and-termination.md) [G].

## How it works
The method operates on a ray segment defined by interval $[d_i, d_{i+1}]$ [S1, unofficial]. It uses preintegration tables to compute color and opacity contributions efficiently [S1, unofficial]. The core logic involves recursively subdividing intervals until a relative error threshold is met [S1, unofficial].

**Inputs:**
*   Ray segment endpoints $d_i, d_{i+1}$ [S1, unofficial].
*   Preintegration tables for opacity and color (computed via incremental subrange preintegration) [S1, unofficial].
*   Scalar field $f(\mathbf{x})$ and its gradient $\nabla f(\mathbf{x})$ (e.g., from MLS reconstruction) [S1, unofficial].
*   Ray direction $\mathbf{v}$ [S1, unofficial].
*   Termination threshold $\varepsilon$ [S1, unofficial].
*   Minimum and maximum interval lengths $l_{min}, l_{max}$ [S1, unofficial].

**Outputs:**
*   Accumulated color $C$ and opacity $\alpha$ for the segment [S1, unofficial].
*   Boolean indicating if subdivision is required [S1, unofficial].

**Data Structures:**
*   Preintegration tables: Packaged tables for opacity, shading, and material properties [S1, unofficial].
*   Interval state: Stores $d_i, d_{i+1}$, current accumulated $C, \alpha$, and computed derivatives [S1, unofficial].

**Numbered Steps:**

1.  **Compute Half-Segment Metrics:**
    Calculate the midpoint $d_{i+1/2} = (d_i + d_{i+1}) / 2$ [S1, unofficial].
    Compute the color contribution $C_1$ and opacity $\alpha_1$ for the first half $[d_i, d_{i+1/2}]$ [S1, unofficial].
    Compute the color contribution $C_2$ and opacity $\alpha_2$ for the second half $[d_{i+1/2}, d_{i+1}]$ [S1, unofficial].
    *Note: The order of computation is critical. $C_1$ and $\alpha_1$ must be computed before $C_2$ because $\alpha_{i+1/2}$ is used in the termination criteria for the second interval [S1, unofficial].*

2.  **Accumulate Segment Metrics:**
    Compute the total color $C_{total}$ and opacity $\alpha_{total}$ for the full interval $[d_i, d_{i+1}]$ using front-to-back compositing of the two halves:
    $$ C_{total} = C_1 + (1 - \alpha_1) C_2 $$
    $$ \alpha_{total} = \alpha_1 + (1 - \alpha_1) \alpha_2 $$

3.  **Evaluate Termination Criteria:**
    Calculate the relative error approximation [S1, unofficial]. Let $|C| = \sqrt{C.r^2 + C.g^2 + C.b^2}$ [S1, unofficial].
    The relative error is defined as $|C_1 - C_2|/|C_2|$, but the final termination formula uses $|C_1|$ in the denominator [S1, unofficial].
    The final termination criteria is:
    $$ (1 - \alpha_i) \frac{|C_1 - C_2|}{|C_1|} < \varepsilon $$
    where $\alpha_i$ is the accumulated opacity *before* entering the current interval $[d_i, d_{i+1}]$ [S1, unofficial]. This factor $(1 - \alpha_i)$ adapts the sampling as opacity increases, ensuring finer sampling in opaque regions [S1, unofficial].

4.  **Check Extrema Condition:**
    Even if the error criterion is met, check if the interval contains a scalar function extremum [S1, unofficial]. Compute the directional derivatives at the endpoints:
    $$ D_{\mathbf{v}}(f(\mathbf{x}(d_i))) = \nabla f(\mathbf{x}(d_i)) \cdot \mathbf{v} $$
    $$ D_{\mathbf{v}}(f(\mathbf{x}(d_{i+1}))) = \nabla f(\mathbf{x}(d_{i+1})) \cdot \mathbf{v} $$
    If the product of these derivatives is negative:
    $$ D_{\mathbf{v}}(f(\mathbf{x}(d_i))) D_{\mathbf{v}}(f(\mathbf{x}(d_{i+1}))) < 0 $$
    Then the interval must be subdivided to recover potential isosurfaces near the extremum [S1, unofficial].

5.  **Recursive Subdivision or Return:**
    If the termination criteria (Step 3) is met AND the extrema condition (Step 4) is NOT met, return $C_{total}$ and $\alpha_{total}$ [S1, unofficial].
    Otherwise, if the interval length $d_{i+1} - d_i > l_{min}$, recursively call the method on $[d_i, d_{i+1/2}]$ and $[d_{i+1/2}, d_{i+1}]$ [S1, unofficial].
    If the interval length is $\le l_{min}$, return $C_{total}$ and $\alpha_{total}$ (force termination) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaptive_preintegration_termination(d_i, d_next, accumulated_opacity, epsilon, l_min, ray_origin, ray_direction, scalar_field, gradient_field):
    """
    Recursively subdivides a ray segment until termination criteria are met.
    """
    # Base case: minimum length reached
    if (d_next - d_i) <= l_min:
        # Preintegration table lookup for segment [d_i, d_next] with accumulated_opacity [S1, unofficial]
        # Standard preintegration approximation for runnable implementation [G]
        dt = d_next - d_i
        alpha = 1.0 - math.exp(-dt)
        color = dt * [1.0, 1.0, 1.0]
        return color, alpha

    d_mid = (d_i + d_next) / 2.0

    # Step 1: Compute first half [d_i, d_mid]
    C1, alpha1 = adaptive_preintegration_termination(d_i, d_mid, accumulated_opacity, epsilon, l_min, ray_origin, ray_direction, scalar_field, gradient_field)

    # Step 2: Compute second half [d_mid, d_next]
    C2, alpha2 = adaptive_preintegration_termination(d_mid, d_next, accumulated_opacity + alpha1, epsilon, l_min, ray_origin, ray_direction, scalar_field, gradient_field)

    # Step 3: Evaluate Termination Criteria
    norm_C1 = math.sqrt(C1[0]**2 + C1[1]**2 + C1[2]**2)
    if norm_C1 < 1e-8:
        norm_C1 = 1e-8

    color_diff = [C1[0]-C2[0], C1[1]-C2[1], C1[2]-C2[2]]
    norm_diff = math.sqrt(color_diff[0]**2 + color_diff[1]**2 + color_diff[2]**2)

    relative_error = norm_diff / norm_C1
    remaining_opacity = 1.0 - accumulated_opacity
    weighted_error = remaining_opacity * relative_error

    meets_error_criteria = weighted_error < epsilon

    # Step 4: Check Extrema Condition
    pos_start = [ray_origin[0] + d_i * ray_direction[0], ray_origin[1] + d_i * ray_direction[1], ray_origin[2] + d_i * ray_direction[2]]
    pos_end = [ray_origin[0] + d_next * ray_direction[0], ray_origin[1] + d_next * ray_direction[1], ray_origin[2] + d_next * ray_direction[2]]
    
    grad_start = gradient_field(pos_start)
    grad_end = gradient_field(pos_end)
    
    deriv_start = grad_start[0]*ray_direction[0] + grad_start[1]*ray_direction[1] + grad_start[2]*ray_direction[2]
    deriv_end = grad_end[0]*ray_direction[0] + grad_end[1]*ray_direction[1] + grad_end[2]*ray_direction[2]
    
    has_extremum = (deriv_start * deriv_end) < 0

    # Step 5: Recursive Subdivision or Return
    if meets_error_criteria and not has_extremum:
        C_total = [C1[0] + (1.0 - alpha1)*C2[0], C1[1] + (1.0 - alpha1)*C2[1], C1[2] + (1.0 - alpha1)*C2[2]]
        alpha_total = alpha1 + (1.0 - alpha1) * alpha2
        return C_total, alpha_total
    else:
        C_left, alpha_left = adaptive_preintegration_termination(d_i, d_mid, accumulated_opacity, epsilon, l_min, ray_origin, ray_direction, scalar_field, gradient_field)
        C_right, alpha_right = adaptive_preintegration_termination(d_mid, d_next, accumulated_opacity + alpha_left, epsilon, l_min, ray_origin, ray_direction, scalar_field, gradient_field)
        
        C_total = [C_left[0] + (1.0 - alpha_left)*C_right[0], C_left[1] + (1.0 - alpha_left)*C_right[1], C_left[2] + (1.0 - alpha_left)*C_right[2]]
        alpha_total = alpha_left + (1.0 - alpha_left) * alpha_right
        return C_total, alpha_total
```

**Parameters:**
*   $\varepsilon$: Termination threshold. Typical value not given in sources.
*   $l_{min}, l_{max}$: Bounds for interval length. $l_{min}$ prevents infinite recursion [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Division by Zero:** If $|C_1| \approx 0$, the relative error calculation becomes unstable. A small epsilon should be added to the denominator [G].
*   **Gradient Accuracy:** The extrema-based subdivision relies heavily on the accuracy of the computed gradient $\nabla f(\mathbf{x})$ [S1, unofficial].
*   **Non-Monotonic Fields:** The standard error criterion assumes monotonicity [S1, unofficial].
*   **Numerical Errors:** For constant transfer functions and linear scalar fields, $C_1$ and $C_2$ should be equal within numerical errors, making the scheme automatically optimal [S1, unofficial].

## Subtopics

### Extrema-Based Subdivision
A subdivision scheme that forces subdivision at scalar function extrema to recover isosurfaces that might be missed if the function is not monotonic over an interval [S1, unofficial]. It uses the directional derivatives at the interval endpoints to detect sign changes, indicating an extremum [S1, unofficial]. It is chosen when the scalar field is known to have non-monotonic regions (e.g., MLS reconstructions) and isosurface fidelity is critical [S1, unofficial]. The accuracy depends on gradient precision [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Depends on the number of subdivisions [S1, unofficial]. In the worst case, it subdivides until $l_{min}$ is reached [S1, unofficial]. For smooth, monotonic fields, it converges quickly [S1, unofficial]. For complex fields with many extrema, it may subdivide extensively [S1, unofficial].
*   **Memory Complexity:** Low, as it uses preintegration tables and recursive stack space proportional to the depth of subdivision [S1, unofficial].
*   **Strengths:** Automatically optimal for constant transfer functions and linear scalar fields [S1, unofficial]. Handles non-monotonic fields via extrema detection [S1, unofficial].
*   **Limitations:** Accuracy depends on gradient computation [S1, unofficial]. Recursive nature may cause overhead [S1, unofficial].
*   **When to use:** When high accuracy is required for complex scalar fields, especially those reconstructed with MLS, and gradient information is available [S1, unofficial].
*   **When not to use:** When gradient computation is expensive or inaccurate, or when real-time performance is critical and simpler adaptive criteria suffice [S1, unofficial].

## Background
Originated in the context of Volume MLS Ray Casting [S1, unofficial]. The method was developed to handle the non-monotonic nature of Moving Least Squares (MLS) scalar field reconstructions, which can miss isosurfaces if standard adaptive sampling criteria are used [S1, unofficial]. It builds on preintegration techniques to efficiently compute volume integrals [S1, unofficial].

## Sources
[S1] Volume MLS Ray Casting, https://miriah.github.io/publications/volume_mls.pdf, fetched 2026-10-29 (unofficial)
