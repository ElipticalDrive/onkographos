# SDF Normal via Central Differences

Also called: Finite Difference Normal, Gradient SDF Normal, Normal Estimation via Central Differences, Normal Estimation via Finite Differences, SDF Gradient Approximation, SDF Gradient Normal Approximation

## Overview
Computes the surface normal at a point $p$ in a Signed Distance Field (SDF) by approximating the gradient of the SDF function using central differences along the X, Y, and Z axes [S1, S2, S3, S4, S5, S6, unofficial]. The gradient vector points in the direction of the fastest increase of the SDF value, which is perpendicular to the surface near the zero-level set [S2, unofficial]. This method provides smooth normals on curved surfaces and is distinct from analytical normal computation (which requires explicit surface derivatives) or lower-order finite difference methods [S6, unofficial]. It builds on [2nd-Order Finite Difference Gradient](13052-2nd-order-finite-difference-gradient.md).

## How it works
**Inputs:**
- $p$: A 3D point $(p_x, p_y, p_z)$ in world or local space where the normal is required [S1, S2, S4, S6, unofficial].
- $SDF(\cdot)$: A function that returns the signed distance from a point to the nearest surface [S1, S2, S4, S5, S6, unofficial].
- $\epsilon$: The step size (epsilon) for the finite difference approximation [S1, S2, S3, S4, S5, S6, unofficial].

**Outputs:**
- $n$: A normalized 3D vector representing the surface normal at $p$ [S1, S2, S3, S4, S5, S6, unofficial].

**Data Structures:**
- No specific data structures are required beyond the ability to evaluate the SDF function at arbitrary 3D coordinates. The method is stateless with respect to the grid, relying only on the SDF evaluator [S2, S6, unofficial].

**Parameters:**
- $\epsilon$: The offset distance for perturbation. Typical values range from $0.0001$ to $0.01$ [S1, S2, S3, S4, S5, S6, unofficial].
  - $0.01$ is used in some implementations [S1, S3, unofficial].
  - $0.001$ is a common default [S2, S4, unofficial].
  - $0.0001$ is used for higher precision [S6, unofficial].
  - $0.0005$ (halfMinimumDistance) is used in specific fractal renderers [S5, unofficial].
  - *Note:* Smaller values increase precision but may cause artifacts near edges or discontinuities [S6, unofficial].

**Steps:**
1. Evaluate the SDF at the current point $p$ to get the base distance $d_0 = SDF(p)$ [S1, S4, unofficial]. (Note: Some implementations do not explicitly store $d_0$ for the gradient calculation itself, but it is often computed for ray marching termination [S1, S4, unofficial]).
2. Compute the X-component of the gradient ($g_x$) by evaluating the SDF at points offset by $\epsilon$ along the X-axis:
   $$g_x = SDF(p_x + \epsilon, p_y, p_z) - SDF(p_x - \epsilon, p_y, p_z)$$ [S2, S4, S6, unofficial].
   *Alternative formulation:* Some sources define the component as $d_0 - SDF(p_x - \epsilon, p_y, p_z)$, but the standard central difference is the symmetric difference quotient [S1, unofficial]. The symmetric difference is preferred for second-order accuracy [S2, S6, unofficial].
3. Compute the Y-component of the gradient ($g_y$) by evaluating the SDF at points offset by $\epsilon$ along the Y-axis:
   $$g_y = SDF(p_x, p_y + \epsilon, p_z) - SDF(p_x, p_y - \epsilon, p_z)$$ [S2, S4, S6, unofficial].
4. Compute the Z-component of the gradient ($g_z$) by evaluating the SDF at points offset by $\epsilon$ along the Z-axis:
   $$g_z = SDF(p_x, p_y, p_z + \epsilon) - SDF(p_x, p_y, p_z - \epsilon)$$ [S2, S4, S6, unofficial].
5. Construct the gradient vector $\mathbf{g} = (g_x, g_y, g_z)$ [S2, S6, unofficial].
6. Normalize the gradient vector to obtain the surface normal:
   $$n = \frac{\mathbf{g}}{\|\mathbf{g}\|}$$ [S1, S2, S3, S4, S5, S6, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_sdf_normal(p: Vector3, sdf_func: Callable[[Vector3], float], epsilon: float) -> Vector3:
    """
    Computes the surface normal at point p using central differences.
    
    Args:
        p: The 3D point where the normal is computed.
        sdf_func: The signed distance field function.
        epsilon: The step size for finite differences.
        
    Returns:
        The normalized surface normal vector.
    """
    # Evaluate SDF at perturbed points
    # X component: forward and backward differences
    p_plus_x = Vector3(p.x + epsilon, p.y, p.z)
    p_minus_x = Vector3(p.x - epsilon, p.y, p.z)
    g_x = sdf_func(p_plus_x) - sdf_func(p_minus_x)
    
    # Y component: forward and backward differences
    p_plus_y = Vector3(p.x, p.y + epsilon, p.z)
    p_minus_y = Vector3(p.x, p.y - epsilon, p.z)
    g_y = sdf_func(p_plus_y) - sdf_func(p_minus_y)
    
    # Z component: forward and backward differences
    p_plus_z = Vector3(p.x, p.y, p.z + epsilon)
    p_minus_z = Vector3(p.x, p.y, p.z - epsilon)
    g_z = sdf_func(p_plus_z) - sdf_func(p_minus_z)
    
    # Construct gradient vector
    gradient = Vector3(g_x, g_y, g_z)
    
    # Normalize to get the normal
    # [G] Handle degenerate case where gradient is zero (e.g., inside a void or at a singularity)
    # by returning a default normal or handling the division by zero.
    length = gradient.length()
    if length == 0.0:
        return Vector3(0.0, 1.0, 0.0) # Default up vector, or handle as error
    return gradient / length
```

**Edge Cases and Pitfalls:**
- **Precision vs. Artifacts:** Using a very small $\epsilon$ increases the precision of the gradient approximation but can lead to numerical artifacts, especially near edges, discontinuities, or sharp features in the SDF [S6, unofficial]. Conversely, a large $\epsilon$ may smooth out fine details and produce inaccurate normals on curved surfaces [S6, unofficial].
- **Zero Gradient:** If the SDF is constant in the neighborhood of $p$ (e.g., deep inside a solid or far outside any object), the gradient may be zero or near-zero, leading to a division by zero during normalization [G].
- **SDF Continuity:** The method assumes the SDF is differentiable. For SDFs composed of CSG operations (like unions or intersections), the resulting SDF may have discontinuities in the gradient at the boundaries of the primitive operations, leading to incorrect normals at those specific locations [S3, unofficial].

## Operating characteristics
- **Time Complexity:** $O(1)$ per point, requiring exactly 6 SDF evaluations (plus the initial evaluation if needed for ray marching) [S2, S6, unofficial].
- **Memory Complexity:** $O(1)$, as no additional data structures are needed beyond the point coordinates and the resulting normal vector [S2, S6, unofficial].
- **Performance:** The method is computationally inexpensive compared to higher-order finite difference methods or analytical derivatives for complex primitives, but it is more expensive than analytical normals for simple primitives (like spheres) where the normal is simply $(p - center) / radius$ [S2, unofficial].
- **Strengths:**
  - Works for any SDF, regardless of complexity (e.g., fractals, CSG combinations) [S2, S3, S5, unofficial].
  - Provides smooth normals on curved surfaces [S6, unofficial].
  - Simple to implement [S2, S6, unofficial].
- **Limitations:**
  - Requires 6 SDF evaluations per normal, which can be a bottleneck in real-time ray marching if the SDF evaluation is expensive [S2, S6, unofficial].
  - Accuracy depends on the choice of $\epsilon$ [S6, unofficial].
  - May produce incorrect normals at discontinuities or sharp edges in the SDF [S3, S6, unofficial].
- **When to use:** When an analytical normal is not available or is too complex to compute, and the SDF is smooth enough for central differences to provide a good approximation [S2, S6, unofficial].
- **When not to use:** When performance is critical and the SDF is composed of simple primitives with known analytical normals, or when the SDF has significant discontinuities in the gradient [S3, S6, unofficial].

## Background
The method of using finite differences to approximate gradients for normal estimation in SDFs is a standard technique in ray marching and implicit surface rendering [S2, S3, S6, unofficial]. It leverages the mathematical property that the gradient of a scalar field is perpendicular to its level sets [S2, unofficial]. The use of central differences specifically provides a second-order accurate approximation of the gradient, which is more accurate than forward or backward differences [S2, S6, unofficial]. This technique is widely used in real-time graphics, particularly in demoscene productions and interactive ray marchers, where SDFs are used to represent complex scenes [S1, S3, S5, unofficial]. The specific implementation details, such as the choice of $\epsilon$, vary depending on the application and the nature of the SDF [S1, S2, S3, S4, S5, S6, unofficial].

## Sources
[S1] 458elma/RayMarcher, https://github.com/458elma/RayMarcher, fetched 2026-11-02 (unofficial)
[S2] Drawing 3D shapes using signed distance functions, https://aabiji.github.io/html/sdfs.html, fetched 2026-11-02 (unofficial)
[S3] lance-leau/rayMarching, https://github.com/lance-leau/rayMarching, fetched 2026-11-03 (unofficial)
[S4] tommasoburlon/RayMarching, https://github.com/tommasoburlon/RayMarching, fetched 2026-11-03 (unofficial)
[S5] valera-rozuvan/mandelbulb-4d, https://github.com/valera-rozuvan/mandelbulb-4d, fetched 2026-11-05 (unofficial)
[S6] Normales y lighting básico, https://github.com/lobinuxsoft/kooch/issues/23, fetched 2026-11-08 (unofficial)
