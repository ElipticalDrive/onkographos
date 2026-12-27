# OBB-based Ray Tracing Termination

Also called: Newton's method termination via OBB, OBB coefficient sign change termination

## Overview
This method provides a termination criterion for the recursive subdivision of parametric patches in ray-isosurface intersection, determining when a patch $\mathcal{P}_{i,\ell,k}(\mathbf{u})$ is small enough to be solved uniquely using Newton's method [S1]. It distinguishes itself from sibling methods by using Oriented Bounding Box (OBB) coefficient sign changes to detect potential multiple intersections (folds or self-intersections) within a patch, thereby preventing Newton's method from converging to the wrong root or failing due to poor initial guesses [S1]. It builds on [Recursive Subdivision Ray-Frustum/Isosurface Intersection](24375-recursive-subdivision-ray-frustum-isosurface-intersection.md) [S1].

## How it works
**Inputs:**
- A parametric patch $\mathcal{P}_{i,\ell,k}(\mathbf{u})$ and its associated attribute mapping $\delta_{i,\ell,k}(\mathbf{u})$ at subdivision level $\ell$ [S1].
- The ray $\mathbf{r}(t)$ and the pixel frustum defining the viewing volume [S1].
- Image resolution $h$ [S1].

**Outputs:**
- A boolean indicating whether to subdivide further or terminate [S1].
- If terminated, the unique intersection parameter $t$ and surface point $\mathbf{u}_j$ [S1].

**Data Structures:**
- The set of active patches $\mathbb{I}$ is stored using OBBs, each containing 7 elements, which significantly reduces subdivision effort and memory consumption compared to AABBs [S1].
- For each patch, the coefficients defining the attribute mapping $\delta_{i,\ell,k}(\mathbf{u})$ in perspective space are maintained [S1].

**Steps:**
1. **Frustum Containment Check:** Verify that the mapped value $\hat{\mathcal{V}}_i(\mathbf{u})$ lies within the frustum defined by the ray $\mathbf{r}(t)$ and the pixel [S1].
2. **OBB Coefficient Sign Analysis:** Examine the signs of the coefficients defining $\delta_{i,\ell,k}(\mathbf{u})$ for the patch at subdivision level $\ell$ [S1].
   - If a sign change exists, it indicates that the isosurface potentially faces toward or away from the ray $\mathbf{r}(t)$ in perspective space, implying at least two intersections [S1].
   - If a sign change exists, further subdivide the patch $(\mathcal{P}_{i,\ell,k}(\mathbf{u}), \delta_{i,\ell,k}(\mathbf{u}))$ [S1].
   - If no sign change exists, the patch represents only one isosurface piece without folds or self-intersections, so subdivision terminates [S1].
3. **Newton's Method Initialization:** If no sign change is detected, apply Newton's method to find the unique solution $\mathbf{u}_j$ within the patch [S1]. An initial guess $\mathbf{u}_0$ is required [S1].
4. **Newton's Method Termination:** Iteratively improve the solution $\mathbf{u}_i$ starting from $\mathbf{u}_0$ until the termination condition is met [S1]. The condition is:
   $$ \max(\hat{\mathcal{V}}(\mathbf{u}_j) - \text{proj}(\hat{\mathcal{V}}(\mathbf{u}_j))) < \varepsilon $$
   where $\text{proj}(\hat{\mathcal{V}}(\mathbf{u}_j))$ is the projection of the point onto $\mathbf{r}(t)$ and $\varepsilon = 1/(2h)$ with $h$ as the image resolution [S1]. The iteration also terminates when the inequality equations defined in (15) of the source are satisfied for the current $\mathbf{u}_i$ [S1].
5. **Fallback Subdivision:** If the initial solution $\mathbf{u}_0$ is not good enough for Newton's method to converge, or if the termination condition is not met, further subdivide the patch $(\mathcal{P}_{i,\ell,k}(\mathbf{u}), \delta_{i,\ell,k}(\mathbf{u}))$ [S1].
6. **Boundary Handling:** In the rare case that the solution is exactly on the pixel boundary, use a half-open frustum to guarantee it is included in only one of the possible adjacent pixels [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def obb_termination_check(patch, ray_origin, ray_direction, pixel_frustum, h):
    # patch contains: P(u), delta_coefficients, evaluate_mapped_value(u), get_initial_guess()
    # ray_origin, ray_direction define r(t)
    # pixel_frustum defines viewing volume bounds
    # h is image resolution
    # Outputs: (subdivide: bool, u_j: array or None)

    # Step 1: Frustum Containment Check
    # Verify that the mapped value lies within the frustum defined by the ray and pixel [S1]
    # Not given in the sources how frustum containment is explicitly checked.
    u_current = patch.get_initial_guess()
    mapped_val = patch.evaluate_mapped_value(u_current)
    # Standard frustum containment logic would go here.
    if not is_point_in_frustum(mapped_val, ray_origin, ray_direction, pixel_frustum):
        return (True, None)  # Discard patch

    # Step 2: OBB Coefficient Sign Analysis
    # Examine signs of coefficients defining delta(u) at level l [S1]
    coeffs = patch.delta_coefficients
    has_sign_change = False
    for i in range(len(coeffs) - 1):
        if coeffs[i] * coeffs[i+1] < 0:
            has_sign_change = True
            break
    if has_sign_change:
        # Sign change implies isosurface faces toward/away from ray, at least two intersections [S1]
        return (True, None)  # Subdivide further

    # No sign change: Proceed to Newton's Method [S1]
    epsilon = 1.0 / (2.0 * h)
    max_iterations = 100  # Not given in the sources. Standard practice for Newton's method.

    for iteration in range(max_iterations):
        v_point = patch.evaluate_mapped_value(u_current)
        # proj(v_point) onto ray r(t) = r_origin + ((v_point - r_origin) . ray_direction) * ray_direction
        t_proj = dot(v_point - ray_origin, ray_direction)
        v_proj = ray_origin + t_proj * ray_direction
        error = max(abs(v_point - v_proj))  # Element-wise absolute difference max

        # Check termination condition (Eq 24) [S1]
        if error < epsilon:
            # Check additional inequality conditions from source (15) [S1]
            # Not given in the sources. Corresponds to inequality equations (15).
            if satisfies_inequality_conditions(u_current, patch):
                return (False, u_current)  # Terminate, found unique solution

        # Newton step: u_{i+1} = u_i - F(u_i) / F'(u_i)
        # Not given in the sources how the specific Newton step is formulated for this patch.
        u_next = u_current - patch.evaluate_gradient(u_current) / patch.evaluate_hessian(u_current)
        if norm(u_next - u_current) < 1e-8:
            u_current = u_next
        else:
            # Fallback: initial guess not good enough, subdivide further [S1]
            return (True, None)
        u_current = u_next

    # Loop finishes without convergence
    return (True, None)  # Subdivide further
```

**Parameters:**
- $\varepsilon = 1/(2h)$: Termination threshold for Newton's method, where $h$ is the image resolution [S1].
- `MAX_ITERATIONS`: Not given in the sources. Standard practice for Newton's method.

**Edge Cases and Pitfalls:**
- **Pixel Boundary:** Solutions exactly on the pixel boundary must be handled using a half-open frustum to ensure unique assignment to one pixel [S1].
- **Poor Initial Guess:** If the initial guess for Newton's method is not close enough, the method may fail to converge. In this case, the patch must be subdivided further [S1].
- **OBB Orientation:** As subdivision level $\ell$ increases, the orientation of the OBBs converges to the parent's orientation, which may affect the stability of the sign change detection at very high levels [S1].

## Operating characteristics
- **Time Complexity:** The complexity depends on the number of subdivision levels $\ell$ required to resolve folds. The use of OBBs reduces memory consumption and subdivision effort compared to AABBs [S1]. The number of active patches $|\mathbb{I}|$ can grow significantly for complex scenes (e.g., $|\mathbb{I}| = 67$ at $\ell=8$ for a glancing ray) [S1].
- **Memory Complexity:** OBBs store 7 elements per patch, which is more efficient than AABBs for rotated patches [S1].
- **Strengths:** Effectively detects self-intersections and folds via sign changes, ensuring Newton's method finds a unique solution. Reduces memory usage compared to AABB-based approaches.
- **Limitations:** Requires careful handling of initial guesses for Newton's method. Performance degrades with high subdivision levels due to increased patch count.
- **When to Use:** Suitable for rendering complex isosurfaces with high-order geometry where self-intersections are common.
- **When Not to Use:** Not suitable for simple, non-intersecting surfaces where simpler termination criteria suffice.

## Background
This method was introduced in the context of direct isosurface visualization of hex-based high-order geometry and attribute representations. It addresses the challenge of reliably finding intersections between rays and complex parametric patches by combining geometric subdivision with algebraic root finding. The approach was developed to handle the tangling and self-intersections inherent in high-order representations, leveraging OBBs for efficient bounding and sign changes for robust termination.

## Sources
[S1] Direct Isosurface Visualization of Hex-Based High-Order Geometry and Attribute Representations, https://doi.org/10.1109/tvcg.2011.103, fetched 2026-10-27
