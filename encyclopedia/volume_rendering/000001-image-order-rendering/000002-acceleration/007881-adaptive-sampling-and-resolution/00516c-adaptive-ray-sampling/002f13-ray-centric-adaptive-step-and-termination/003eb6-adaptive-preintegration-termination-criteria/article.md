# Adaptive Preintegration Termination Criteria
Also called: Preintegration-based Adaptive Termination

## Overview
Adaptive Preintegration Termination Criteria is a recursive subdivision method used within volume ray casting to determine when a ray segment (interval) has been sampled sufficiently to approximate the volume integral [S1, unofficial]. It solves the problem of balancing rendering accuracy against computational cost by dynamically adjusting the step size based on the convergence of the preintegrated color and opacity estimates [S1, unofficial]. It sets itself apart from sibling methods by specifically targeting the error in the preintegrated quantities (color and opacity) rather than raw scalar field gradients or loss functions, leveraging the mathematical properties of preintegration to provide an automatic optimal solution for constant transfer functions and linear scalar fields [S1, unofficial].

## How it works
The method operates on a ray segment defined by an interval $[d_i, d_{i+1}]$ [S1, unofficial]. It recursively subdivides this interval until a termination criterion is met [S1, unofficial]. The core mechanism relies on comparing the volume integral approximation computed over the full interval against the sum of approximations computed over its two halves [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** Ray interval $[d_i, d_{i+1}]$, transfer function (implicit in preintegration tables), scalar field $f(\mathbf{x})$, ray direction $\mathbf{v}$, termination threshold $\varepsilon$ [S1, unofficial].
*   **Output:** Final accumulated color and opacity for the interval [S1, unofficial].

**Data Structures:**
*   **Preintegration Tables:** Packed tables storing opacity $\alpha$ and color $C$ as functions of scalar value and distance, precomputed based on the transfer function [S1, unofficial].
*   **Interval State:** Current bounds $d_{start}, d_{end}$, current accumulated opacity $\alpha_i$, and current accumulated color $C_i$ [S1, unofficial].

**Numbered Steps:**
1.  **Initial Approximation:** Compute the preintegrated color $C_1$ and opacity $\alpha_1$ for the entire interval $[d_i, d_{i+1}]$ using the preintegration tables [S1, unofficial].
2.  **Subdivision:** Calculate the midpoint $d_{i+1/2} = (d_i + d_{i+1}) / 2$ [S1, unofficial].
3.  **Recursive Half-1:** Compute the preintegrated color $C_{1a}$ and opacity $\alpha_{1a}$ for the first half $[d_i, d_{i+1/2}]$ [S1, unofficial].
4.  **Recursive Half-2:** Compute the preintegrated color $C_{1b}$ and opacity $\alpha_{1b}$ for the second half $[d_{i+1/2}, d_{i+1}]$ [S1, unofficial].
5.  **Combine:** Calculate the combined color $C_2$ and opacity $\alpha_2$ for the two halves using the standard volume rendering composition equations:
    $$ \alpha_2 = \alpha_{1a} + (1 - \alpha_{1a})\alpha_{1b} $$
    $$ C_2 = C_{1a} + (1 - \alpha_{1a})C_{1b} $$
6.  **Termination Check:** Evaluate the termination criterion (see Formula below).
    *   If the criterion is met, return the combined result $(C_2, \alpha_2)$ adjusted by the accumulated state.
    *   If not, recursively apply steps 2-6 to the first half $[d_i, d_{i+1/2}]$ and the second half $[d_{i+1/2}, d_{i+1}]$, passing the first half's result as the accumulated state for the second half [S1, unofficial].

**Formulas:**
The magnitude of a color vector $C$ is defined as:
$$ |C| = \sqrt{C.r^2 + C.g^2 + C.b^2} $$
The relative error approximation is defined as $|C_1 - C_2|/|C_2|$ [S1, unofficial]. To adapt the sampling sensitivity as opacity increases, the relative error is multiplied by the transparency factor $(1 - \alpha_i)$, where $\alpha_i$ is the accumulated opacity prior to the current interval [S1, unofficial]. The final termination criteria for recursive subdivision is:
$$ (1 - \alpha_i) \frac{|C_1 - C_2|}{|C_1|} < \varepsilon \quad (17) $$
Note that the source uses $|C_1|$ in the denominator of the final criterion, though the intermediate definition uses $|C_2|$ [S1, unofficial].

**Parameters:**
*   $\varepsilon$: Termination threshold. Not given in the sources.
*   $\alpha_i$: Accumulated opacity at the start of the interval.

**Pitfalls and Edge Cases:**
*   **Recursion Order:** It is critical to subdivide the first interval $[d_i, d_{i+1/2}]$ completely before subdividing $[d_{i+1/2}, d_{i+1}]$. This is because the accumulated opacity $\alpha_{i+1/2}$ from the first half is required to correctly compute the termination criteria for the second half [S1, unofficial].
*   **Gradient Accuracy:** If using extrema-based subdivision (see Subtopics), the accuracy of the termination criteria heavily depends on the accuracy of the computed gradient $\nabla f(\mathbf{x})$ [S1, unofficial].
*   **Monotonicity:** The standard error-based criterion assumes the scalar function is monotonic over the interval. If the function is not monotonic, isosurfaces near extrema may be missed [S1, unofficial].
*   **Interval Bounds:** The implementation should choose $l_{max}$ and $l_{min}$ to bound the length of an interval during subdivision [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_preintegration_interval(d_start, d_end, accumulated_alpha, accumulated_color, epsilon):
    """
    Recursively subdivides the interval [d_start, d_end] until termination criteria is met.
    
    Args:
        d_start: Start distance of the interval.
        d_end: End distance of the interval.
        accumulated_alpha: Opacity accumulated before this interval.
        accumulated_color: Color accumulated before this interval.
        epsilon: Termination threshold.
        
    Returns:
        Tuple (final_color, final_alpha) for the ray segment.
    """
    # Step 1: Compute approximation for the full interval
    # (Table lookup logic for preintegrated color C1 and opacity alpha1 is not specified in sources [S1, unofficial])
    C1, alpha1 = (0.0, 0.0)
    
    # Step 2: Calculate midpoint
    d_mid = (d_start + d_end) / 2.0
    
    # Step 3: Compute approximation for the first half [d_start, d_mid]
    # (Table lookup logic for preintegrated color C1a and opacity alpha1a is not specified in sources [S1, unofficial])
    C1a, alpha1a = (0.0, 0.0)
    
    # Step 4: Compute approximation for the second half [d_mid, d_end]
    # (Table lookup logic for preintegrated color C1b and opacity alpha1b is not specified in sources [S1, unofficial])
    C1b, alpha1b = (0.0, 0.0)
    
    # Step 5: Combine results from two halves
    alpha2 = alpha1a + (1.0 - alpha1a) * alpha1b
    C2 = C1a + (1.0 - alpha1a) * C1b
    
    # Step 6: Termination Check
    mag_C1 = sqrt(C1.r**2 + C1.g**2 + C1.b**2)
    if mag_C1 < 1e-8:
        mag_C1 = 1e-8
        
    diff_mag = sqrt((C1.r - C2.r)**2 + (C1.g - C2.g)**2 + (C1.b - C2.b)**2)
    relative_error = diff_mag / mag_C1
    
    transparency = 1.0 - accumulated_alpha
    weighted_error = transparency * relative_error
    
    if weighted_error < epsilon:
        # Termination criteria met
        final_alpha = accumulated_alpha + (1.0 - accumulated_alpha) * alpha2
        final_color = accumulated_color + (1.0 - accumulated_alpha) * C2
        return final_color, final_alpha
    else:
        # Recurse left half
        left_color, left_alpha = adaptive_preintegration_interval(
            d_start, d_mid, accumulated_alpha, accumulated_color, epsilon
        )
        # Recurse right half, passing left half's result as accumulated state
        right_color, right_alpha = adaptive_preintegration_interval(
            d_mid, d_end, left_alpha, left_color, epsilon
        )
        return right_color, right_alpha
```

## Subtopics

### Extrema-Based Subdivision
A subdivision scheme that forces subdivision at scalar function extrema to recover isosurfaces that might be missed if the function is not monotonic over an interval [S1, unofficial]. It is chosen when the scalar field is known to have non-monotonic behavior (e.g., MLS reconstructions) that could hide features between samples [S1, unofficial]. It sets itself apart by using derivative signs rather than integral error [S1, unofficial]. An interval $[d_i, d_{i+1}]$ is subdivided if:
$$ D_{\mathbf{v}}(f(\mathbf{x}(d_i))) D_{\mathbf{v}}(f(\mathbf{x}(d_{i+1}))) < 0 $$
where $D_{\mathbf{v}}(f(\mathbf{x})) = \nabla f(\mathbf{x}) \cdot \mathbf{v}$ [S1, unofficial]. The accuracy of this criteria heavily depends on the accuracy of the computed gradient $\nabla f(\mathbf{x})$ [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Adaptive; depends on the complexity of the scalar field and the threshold $\varepsilon$ [G]. In smooth regions, few subdivisions occur. In complex regions, it approaches the cost of uniform sampling [G].
*   **Memory Complexity:** Low overhead; requires storage for preintegration tables and recursion stack [G].
*   **Strengths:** Automatically optimal for constant transfer functions and linear scalar fields, as $C_1$ and $C_2$ will be equal within numerical errors, leading to immediate termination [S1, unofficial]. Efficiently handles varying detail levels [G].
*   **Limitations:** Requires accurate gradient computation if using extrema-based subdivision [S1, unofficial]. Recursion order is critical and can be complex to implement correctly [S1, unofficial].
*   **When to use:** When using preintegration techniques and the scalar field has varying complexity [S1, unofficial].
*   **When not to use:** When the scalar field is highly non-monotonic and gradient computation is expensive or inaccurate, unless extrema-based subdivision is also implemented [S1, unofficial].

## Background
The method originates from Volume MLS Ray Casting, proposed by Miriah Meyer et al. [S1, unofficial]. It builds on the incremental subrange preintegration algorithm by Lum et al. [S1, unofficial]. The approach was developed to improve the efficiency of volume ray casting by adapting the sampling rate based on the convergence of the preintegrated volume integral approximation [S1, unofficial].

## Sources
[S1] Volume MLS Ray Casting, https://miriah.github.io/publications/volume_mls.pdf, fetched 2026-10-29 (unofficial)
