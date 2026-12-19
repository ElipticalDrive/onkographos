# Adaptive Minimum Step Size

Also called: Density-based Step Scaling, Distance-based Step Scaling

## Overview
Adaptive Minimum Step Size is a ray marching optimization technique that dynamically increases the minimum sampling interval ($\Delta t_{\min}$) based on the ray's distance from the camera and the accumulated density along the path [S1, unofficial]. It solves the problem of excessive sampling in regions where visual detail is less critical (far from the camera) or where light contribution is negligible (behind dense volumes), thereby reducing computational cost without significantly degrading image quality [S1, unofficial]. Unlike fixed step sizes, it allows for coarser sampling in the background and deep within volumetric structures [S1, unofficial].

## How it works
The method modifies the standard sphere tracing or ray marching loop by maintaining a mutable `minStepSize` variable that grows over the course of the ray traversal [S1, unofficial].

**Inputs and Outputs:**
*   **Inputs:** Ray origin $\mathbf{o}$, normalized direction $\mathbf{d}$, maximum travel distance $t_{\max}$, maximum iterations $N_{\max}$, convergence threshold $\epsilon$, and scene functions for distance field $f(\mathbf{p})$ and density $\rho(\mathbf{p})$ [G].
*   **Parameters:**
    *   $k_{\text{density}}$: `STEP_INSCREASE_OVER_DENSITY`, controlling growth per unit of sample density [S1, unofficial].
    *   $k_{\text{distance}}$: `STEP_INCREASE_OVER_DISTANCE`, controlling growth per unit of step size [S1, unofficial].
    *   `initial_min_step`: Base step size for the first iteration [G].
*   **Data Structures:**
    *   `minStepSize`: A scalar float, initialized to `initial_min_step`.
    *   `accumulatedDensity`: A scalar float, initialized to $0.0$ [G].

**Algorithm Steps:**
1.  Initialize $t = 0.0$, `minStepSize` = `initial_min_step`, `accumulatedDensity` = $0.0$ [G].
2.  Loop for $i = 0$ to $N_{\max}$:
    a.  **Escape Check:** If $t > t_{\max}$, terminate (miss) [G].
    b.  **Position:** $\mathbf{p} = \mathbf{o} + t\mathbf{d}$ [G].
    c.  **Distance Field Evaluation:** Evaluate $f(\mathbf{p})$ [G].
    d.  **Step Size Calculation:**
        *   If $f(\mathbf{p}) > 0$ (outside volume): $\Delta t = \max(f(\mathbf{p}), \text{minStepSize})$ [S1, unofficial].
        *   If $f(\mathbf{p}) \le 0$ (inside volume): $\Delta t = \text{minStepSize}$ [S1, unofficial].
        *   Clamp $\Delta t \leftarrow \min(\Delta t, f(\mathbf{p}))$ to prevent surface penetration when `minStepSize` exceeds the remaining distance to the boundary [G].
    e.  **Advance Ray:** $t \leftarrow t + \Delta t$ [G].
    f.  **Density Evaluation (if inside):** If $f(\mathbf{p}) \le 0$:
        *   Evaluate density $\rho(\mathbf{p})$ [S1, unofficial].
        *   Update `accumulatedDensity` $\leftarrow$ `accumulatedDensity` + $\rho(\mathbf{p}) \cdot \Delta t$ [G].
        *   **Adaptive Growth (Density):** $\text{minStepSize} \leftarrow \text{minStepSize} + k_{\text{density}} \cdot \rho(\mathbf{p})$ [S1, unofficial].
    g.  **Adaptive Growth (Distance):** $\text{minStepSize} \leftarrow \text{minStepSize} + k_{\text{distance}} \cdot \Delta t$ [S1, unofficial].
    h.  **Termination:** Check for surface hit ($|f(\mathbf{p})| < \epsilon$) or early exit based on opacity/transmittance [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_min_step_ray_march(ray_origin, ray_direction, max_dist, max_steps, epsilon, initial_min_step=0.0, k_density=0.05, k_distance=0.01):
    """
    Ray marching with adaptive minimum step size based on distance and density.
    """
    # Scene query functions (implementation depends on renderer)
    def scene_distance_field(p):
        # Returns signed distance to nearest surface
        pass
    def scene_density(p):
        # Returns volumetric density at p
        pass

    t = 0.0
    min_step_size = initial_min_step
    accumulated_density = 0.0

    for i in range(max_steps):
        if t > max_dist:
            return False, t

        p = ray_origin + ray_direction * t
        dist_field = scene_distance_field(p)

        if dist_field < epsilon:
            return True, t

        if dist_field <= 0:
            step_size = min_step_size
        else:
            step_size = max(dist_field, min_step_size)

        # Clamp to prevent overshooting the surface
        step_size = min(step_size, dist_field)

        t += step_size
        min_step_size += k_distance * step_size

        if dist_field <= 0:
            sample_density = scene_density(p)
            accumulated_density += sample_density * step_size
            min_step_size += k_density * sample_density

    return False, t
```

**Edge Cases and Pitfalls:**
*   **Overshooting:** If `minStepSize` grows too large, the ray may skip over thin volumetric features or surface boundaries. Clamping $\Delta t \le f(\mathbf{p})$ prevents penetrating the surface, but inside the volume, the fixed `minStepSize` must be small enough to capture the finest details required for the desired resolution [S1, unofficial].
*   **Density Integration:** The source notes imply density is sampled at the current position [S1, unofficial]. Care must be taken to ensure the density value used for `minStepSize` growth corresponds to the segment just traversed or the current voxel, depending on the specific integration scheme [G].

## Subtopics

### Transmittance Field Fitting for Light Penetration
This variant modifies the density field itself to control light penetration depth [S2, unofficial]. It copies the original density field into a new "transmittance" field and remaps the density values from the least dense to the most dense, scaling them between $1.75$ and $1.0$ [S2, unofficial]. This mapping ensures that as density decreases, the effective ray length (or optical depth) increases, allowing more light to reach the bottom of the cloud structure [S2, unofficial]. It is chosen when simulating realistic light scattering in volumetric clouds where standard density fields result in overly dark undersides [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** Reduces the number of samples per ray compared to fixed-step marching, particularly for rays passing through large empty spaces or dense cores [S1, unofficial]. The growth rate is linear with respect to distance and accumulated density [S1, unofficial].
*   **Memory Complexity:** Minimal overhead; requires storing `minStepSize` and `accumulatedDensity` per ray [G].
*   **Strengths:** Significantly improves performance for large-scale volumetric scenes (e.g., clouds) by reducing samples in low-detail areas [S1, unofficial].
*   **Limitations:** May introduce aliasing or miss thin features if the growth constants ($k_{\text{density}}, k_{\text{distance}}$) are too high [S1, unofficial]. Not suitable for scenes requiring uniform high-resolution sampling throughout the volume [G].

## Background
The method was introduced in the context of volumetric cloud rendering as an optimization on top of sphere tracing for distance-field-based clouds [S1, unofficial]. It addresses the visual artifact of dark cloud undersides by combining step size adaptation with transmittance field fitting techniques discussed in related Houdini/Arnold workflows [S2, unofficial].

## Sources
[S1] Volumetric Cloud Rendering - Jack Tollenaar, https://www.jacktollenaar.top/articles/clouds.html, fetched 2026-10-29 (unofficial)
[S2] Creating Cloudscapes with Houdini and Arnold, https://sergeneren.com/2019/09/07/creating-cloudscapes/, fetched 2026-10-30 (unofficial)
