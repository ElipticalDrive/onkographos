# OBB-based Ray Tracing Termination

Also called: Newton's method termination via OBB, OBB coefficient sign change termination

## Overview
This method provides a termination criterion for the recursive subdivision of parametric patches in ray-isosurface intersection, determining when a patch is sufficiently simple to be solved uniquely using Newton's method. It distinguishes itself from sibling methods by using Oriented Bounding Box (OBB) coefficient sign changes to detect potential multiple intersections (folds or self-intersections) within a patch, thereby preventing Newton's method from converging to the wrong root or failing due to poor initial guesses. It builds on [Recursive Subdivision Ray-Frustum/Isosurface Intersection](24375-recursive-subdivision-ray-frustum-isosurface-intersection.md).

## How it works
**Inputs:**
- A parametric patch $\mathcal{P}_{i,\ell,k}(\mathbf{u})$ and its associated attribute mapping $\delta_{i,\ell,k}(\mathbf{u})$ at subdivision level $\ell$.
- The ray $\mathbf{r}(t)$ and the pixel frustum defining the viewing volume.
- Image resolution $h$.

**Outputs:**
- A boolean indicating whether to subdivide further or terminate.
- If terminated, the unique intersection parameter $t$ and surface point $\mathbf{u}_j$.

**Data Structures:**
- The set of active patches $\mathbb{I}$ is stored using OBBs. Each OBB contains 7 elements (e.g., center coordinates and orientation/size parameters), significantly reducing memory consumption compared to AABBs [S1].
- For each patch, the coefficients defining the attribute mapping $\delta_{i,\ell,k}(\mathbf{u})$ in perspective space are maintained.

**Steps:**
1. **Frustum Containment Check:** Verify that the mapped value $\hat{\mathcal{V}}_i(\mathbf{u})$ lies within the frustum defined by the ray $\mathbf{r}(t)$ and the current pixel. If not, discard the patch [S1].
2. **OBB Coefficient Sign Analysis:** Examine the signs of the coefficients defining $\delta_{i,\ell,k}(\mathbf{u})$ for the patch at level $\ell$.
   - If a sign change exists in these coefficients, it indicates that the isosurface potentially faces toward or away from the ray $\mathbf{r}(t)$ in perspective space. This implies at least two intersections (a fold or self-intersection) [S1].
   - If a sign change exists, further subdivide the patch $(\mathcal{P}_{i,\ell,k}(\mathbf{u}), \delta_{i,\ell,k}(\mathbf{u}))$ [S1].
   - If no sign change exists, the patch is geometrically simple enough (no folds/self-intersections) to proceed to Newton's method [S1].
3. **Newton's Method Initialization:** If no sign change is detected, attempt to find the unique solution $\mathbf{u}_j$ using Newton's method. An initial guess $\mathbf{u}_0$ is required.
4. **Newton's Method Termination:** Iteratively improve the solution $\mathbf{u}_i$ until the termination condition is met. The condition is defined as:
   $$ \max(\hat{\mathcal{V}}(\mathbf{u}_j) - \text{proj}(\hat{\mathcal{V}}(\mathbf{u}_j))) < \varepsilon $$
   where:
   - $\hat{\mathcal{V}}(\mathbf{u}_j)$ is the point in perspective space.
   - $\text{proj}(\hat{\mathcal{V}}(\mathbf{u}_j))$ is the projection of this point onto the ray $\mathbf{r}(t)$ [S1].
   - $\varepsilon = 1/(2h)$, with $h$ being the image resolution [S1].
   - The iteration also stops if the inequality equations defined in (15) of the source are satisfied for the current $\mathbf{u}_i$ [S1].
5. **Fallback Subdivision:** If Newton's method fails to converge or the initial solution $\mathbf{u}_0$ is not good enough (i.e., the termination condition is not met after reasonable iterations), the patch is further subdivided [S1].
6. **Boundary Handling:** In the rare case where the solution lies exactly on the pixel boundary, a half-open frustum is used to ensure the intersection is assigned to only one adjacent pixel, avoiding double counting [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def obb_termination_check(patch, ray, pixel_frustum, h):
    """
    Determines if a patch should be subdivided or solved via Newton's method.
    
    Args:
        patch: Object containing P(u), delta(u), and OBB coefficients.
        ray: Ray r(t).
        pixel_frustum: Frustum defined by the ray and pixel.
        h: Image resolution.
        
    Returns:
        tuple: (should_subdivide, solution_u)
    """
    # Step 1: Frustum Containment
    if not is_within_frustum(patch.mapped_value, ray, pixel_frustum):
        return (True, None) # Discard, but in context of parent, this might just return False to prune

    # Step 2: OBB Coefficient Sign Analysis
    # Check for sign changes in coefficients defining delta(u)
    has_sign_change = check_coefficient_sign_changes(patch.delta_coefficients)
    
    if has_sign_change:
        # Sign change implies potential multiple intersections (folds)
        return (True, None) # Subdivide further

    # No sign change: Proceed to Newton's Method
    # Step 3: Initialize Newton's Method
    u_current = patch.get_initial_guess()
    epsilon = 1.0 / (2.0 * h)
    
    # Step 4: Iterative Refinement
    for iteration in range(MAX_ITERATIONS):
        # Calculate projection error
        v_point = patch.evaluate_mapped_value(u_current)
        v_proj = project_onto_ray(v_point, ray)
        error = max(v_point - v_proj) # Element-wise max or norm? Source says max(...)
        
        # Check termination condition (Eq 24)
        if error < epsilon:
            # Check additional inequality conditions from source (15)
            if satisfies_inequality_conditions(u_current, patch):
                return (False, u_current) # Terminate, found solution
        
        # Update u_current using Newton's step
        u_current = newton_step(u_current, patch)
        
        # If Newton's method diverges or fails to improve significantly, fallback
        if not improve_solution(u_current, patch):
            return (True, None) # Subdivide further

    # If loop finishes without convergence
    return (True, None) # Subdivide further
```

**Parameters:**
- $\varepsilon = 1/(2h)$: Termination threshold for Newton's method, where $h$ is the image resolution [S1].
- `MAX_ITERATIONS`: Not specified in sources [G]. A reasonable default is 10-20 for Newton's method.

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
