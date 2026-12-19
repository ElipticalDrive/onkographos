# Runge-Kutta 4 (RK4) Integration

Also called: Runge-Kutta 4 (RK4), RK4 method, RK4 integration, RK4 Integrator, Runge-Kutta 4 Integrator, 4th order Runge-Kutta, Runge-Kutta 4th order, Fourth Order Runge-Kutta, Order Four Runge-Kutta

## Overview
Runge-Kutta 4 (RK4) is a fourth-order explicit numerical integration method used to compute curved photon and ray trajectories in media with continuously varying properties, such as refractive index or flow velocity [S1, S2, S3]. It solves the initial value problem by taking four slope estimates within a single time step to reduce integration error over time, providing significantly higher accuracy than the first-order Euler method [S3][S4, unofficial][S5, unofficial]. It sets itself apart from its parent [Zero Order Integration (Rectangle Rule)](2082-zero-order-integration-rectangle-rule.md) by evaluating the field at multiple points within each step to capture continuous variation, rather than assuming a constant value per segment [S3][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Current position $p(t)$ (or $x_i$), time step $\Delta t$ (or $\delta$), and a vector field function $f(p, t)$ (or $\nu(x, t)$) representing the derivative (e.g., velocity, gradient of refractive index) [S3][S5, unofficial].
*   **Output:** New position $p(t + \Delta t)$ (or $x_{i+1}$) [S3][S5, unofficial].

**Data Structures:**
*   **Position:** A 3D vector $(x, y, z)$ [S4, unofficial].
*   **Slopes ($k_1, k_2, k_3, k_4$ or $x_1, x_2, x_3, x_4$):** 3D vectors representing the field values at specific points, or 4D vectors if the time step is absorbed into the slope calculation [S3][S4, unofficial].
*   **Time Step:** A scalar value $\Delta t$ [S3].

**Numbered Steps:**
1.  Sample the vector field at the current position to get the first slope $k_1$ (or $x_1$) [S3][S4, unofficial].
2.  Sample the vector field at a midpoint position advanced by half the time step using $k_1$ to get $k_2$ (or $x_2$) [S3][S4, unofficial].
3.  Sample the vector field at a midpoint position advanced by half the time step using $k_2$ to get $k_3$ (or $x_3$) [S3][S4, unofficial].
4.  Sample the vector field at an endpoint position advanced by the full time step using $k_3$ to get $k_4$ (or $x_4$) [S3][S4, unofficial].
5.  Compute the new position using a weighted average of the four slopes scaled by the time step [S3][S4, unofficial].

**Formulas:**
The update rule for the position is:
$$ p(t + \Delta t) = p(t) + \frac{\Delta t}{6} (k_1 + 2k_2 + 2k_3 + k_4) $$
where the intermediate slopes are calculated as follows [S2][S3][S4, unofficial][S5, unofficial]:

For a **steady** flow field $f(p)$ [S3]:
$$ k_1 = f(p(t)) $$
$$ k_2 = f\left(p(t) + \frac{\Delta t}{2} k_1\right) $$
$$ k_3 = f\left(p(t) + \frac{\Delta t}{2} k_2\right) $$
$$ k_4 = f(p(t) + \Delta t \cdot k_3) $$

For an **unsteady** flow field $f(p, t)$ [S3]:
$$ k_1 = f(p(t), t) $$
$$ k_2 = f\left(p(t) + \frac{\Delta t}{2} k_1, t + \frac{\Delta t}{2}\right) $$
$$ k_3 = f\left(p(t) + \frac{\Delta t}{2} k_2, t + \frac{\Delta t}{2}\right) $$
$$ k_4 = f(p(t) + \Delta t \cdot k_3, t + \Delta t) $$

Note: Some implementations absorb $\Delta t$ into the slopes ($k_i = \Delta t \cdot f(\dots)$), yielding $p(t+\Delta t) = p(t) + \frac{1}{6}(k_1 + 2k_2 + 2k_3 + k_4)$ [S4, unofficial]. The pseudocode below uses the form where $k_i$ are pure field values (slopes), consistent with [S3][S5, unofficial].

**Parameters:**
*   $\Delta t$: The time step size. Described as "small" [S3]. In real-time applications, it is dynamic to maintain performance [S5, unofficial].
*   $t$: Current time. For steady fields, this is ignored or fixed [S5, unofficial].

**Edge Cases and Pitfalls:**
*   **Unsteady Flow:** Requires sampling at intermediate times. Depending on the data layout, this may require six texture reads instead of four, though the mathematical method uses four slope evaluations [S3][S5, unofficial]. For real-time unsteady fields, the function time and step size must be synchronized [S5, unofficial].
*   **Steady Flow:** The time argument must be ignored or set to a fixed value [S5, unofficial].
*   **Precision:** RK4 has an error of $O(dt^5)$ per step, compared to $O(dt^2)$ for Euler [S4, unofficial]. However, it is approximately 4x slower than Euler [S4, unofficial].
*   **Vortices:** RK4 stays within vortices better than Euler, but may sometimes converge to the center of vortices instead of escaping them [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def rk4_integrate(pos, dt, vector_field_func, is_unsteady=False, current_time=0.0):
    """
    Performs one step of Runge-Kutta 4 integration.
    
    Args:
        pos: Current position (vec3).
        dt: Time step size (float).
        vector_field_func: Function f(p, t) returning vec3.
        is_unsteady: Boolean flag for time-dependent fields.
        current_time: Current time t (float).
        
    Returns:
        New position (vec3).
    """
    # Step 1: Sample at current position
    k1 = vector_field_func(pos, current_time if is_unsteady else 0.0)
    
    # Step 2: Sample at midpoint using k1
    mid_pos_1 = pos + (dt * 0.5) * k1
    time_1 = current_time + (dt * 0.5) if is_unsteady else current_time
    k2 = vector_field_func(mid_pos_1, time_1)
    
    # Step 3: Sample at midpoint using k2
    mid_pos_2 = pos + (dt * 0.5) * k2
    time_2 = current_time + (dt * 0.5) if is_unsteady else current_time
    k3 = vector_field_func(mid_pos_2, time_2)
    
    # Step 4: Sample at end using k3
    end_pos = pos + dt * k3
    time_3 = current_time + dt if is_unsteady else current_time
    k4 = vector_field_func(end_pos, time_3)
    
    # Step 5: Weighted average
    weighted_sum = k1 + (2.0 * k2) + (2.0 * k3) + k4
    new_pos = pos + (dt / 6.0) * weighted_sum
    
    return new_pos
```

## Subtopics

### [Euler Integration](3836-euler-integration.md)
Euler Integration is the most basic numerical method for solving initial value problems in vector fields, estimating the next state based on the derivative at the current single point. In volume rendering, it is numerically equivalent to traditional ray marching, where radiance variation is evaluated using a single sample per segment. It serves as the baseline explicit integrator for streamline visualization and differential ray marching, distinguished from higher-order siblings like [Runge-Kutta 4 (RK4) Integration](3158-runge-kutta-4-rk4-integration.md) by its first-order accuracy and single-sample-per-step efficiency.

### [Runge-Kutta 2/3 ODE Solver](3839-runge-kutta-2-3-ode-solver.md)
A 2nd/3rd order Runge-Kutta method for solving ODEs with adaptive step size control. It sets itself apart from its parent [Runge-Kutta 4 (RK4) Integration](3158-runge-kutta-4-rk4-integration.md) by using a lower-order formulation that requires fewer function evaluations per step, and from its sibling [Dormand-Prince 5(4) Step](13933-dormand-prince-5-4-step.md) by offering a balance of accuracy and performance with a minimum of four evaluations per step.

### [Tensorline Integration](9613-tensorline-integration.md)
Tensorline Integration visualizes directional information in volumetric tensor fields by integrating streamlines through masked focus regions. It combines fourth-order Runge-Kutta geometric integration with a discrete Riemann sum approximation of the volume rendering integral to composite color and opacity along the ray. It differs from sibling methods like [Euler Integration](3836-euler-integration.md) by using RK4 for higher accuracy in complex flow structures, while relying on discrete compositing for image synthesis.

### [Dormand-Prince 5(4) Step](13933-dormand-prince-5-4-step.md)
The Dormand-Prince 5(4) step is an explicit Runge-Kutta method providing 5th-order accuracy with embedded 4th-order error estimation, used for integrating ordinary differential equations (ODEs) in volume rendering. It sets itself apart from its sibling [Runge-Kutta 4 (RK4) Integration](3158-runge-kutta-4-rk4-integration.md) by computing an embedded error estimate to control step acceptance, whereas RK4 uses a fixed step size [G].

### [Modified 4th Order Runge-Kutta Integration](23697-modified-4th-order-runge-kutta-integration.md)
A numerical integration method used in volume deformation for tensor visualization, based on the 4th order Runge-Kutta (RK4) method. It solves the initial value problem for point positions by treating position adjustment as equal to the force field at the same time step. Unlike standard RK4 which integrates a vector field over time, this variant modifies the definition of the force function $F$ to accelerate processing while preserving the correct resting states (equilibrium) of the spring models. It is distinct from standard RK4 [Runge-Kutta 4 (RK4) Integration](3158-runge-kutta-4-rk4-integration.md) by relaxing the requirement for accurate intermediate stages, focusing solely on the final equilibrium configuration.

### Separatrix Integration and Termination
Integrates relevant radial directions (separatrices) triangle-wise using the 4th order Runge-Kutta method [S6, book]. Termination conditions include: (a) the separatrix leaves the domain, (b) it gets close to a degenerate point/line/triangle, or (c) it describes a circle/spiral and passes itself closely in parallel integration direction [S6, book]. Separatrices are stored as polylines [S6, book].

## Operating characteristics
*   **Time Complexity:** Rendering time is proportional to the number of samples. RK4 requires four samples per step, making it quadruple the cost of Euler for the same step size [S2]. It is approximately 4x slower than Euler [S4, unofficial].
*   **Memory Complexity:** Requires storage for the current position, the vector field texture, and potentially intermediate time steps for unsteady fields [S3].
*   **Accuracy:** RK4 error is smaller by an order of magnitude compared to Euler [S4, unofficial]. It closely approaches the analytical solution for linear profiles and avoids significant discrepancies in caustic shape and position compared to piecewise Snell's law approximations [S1].
*   **Strengths:** Higher accuracy allows for larger time steps while maintaining precision [S4, unofficial]. It handles curved trajectories in continuously varying media (e.g., refractive index gradients) much better than lower-order methods [S1].
*   **Limitations:** Higher computational cost per step [S2]. In vortex flows, it may converge to the center rather than escaping, which can be a physical inaccuracy depending on the context [S4, unofficial].
*   **When to use:** When high accuracy is required for curved trajectories in varying media, and computational resources allow for 4x the cost of Euler [S2][S4, unofficial].
*   **When not to use:** When real-time performance is critical and lower accuracy is acceptable [S2][S4, unofficial].

## Background
RK4 was introduced as a standard numerical method for solving ordinary differential equations. In the context of volume rendering and visualization, it has been used to compute curved photon and ray trajectories in media with continuously varying index of refraction [S1], and for particle advection in flow fields [S3][S5, unofficial]. It is cited as a higher-order integrator that reduces integration error significantly compared to Euler [S4, unofficial]. The method is widely used in differential ray marching [S2] and dense geometric flow visualization [S3].

## Sources
[S1] Refractive radiative transfer equation, https://doi.org/10.1145/2557605, fetched 2026-10-31
[S2] Differential Ray Marching, https://doi.org/10.2312/localchapterevents/ceig/ceig12/091-098, fetched 2026-10-26
[S3] Dense Geometric Flow Visualization, https://doi.org/10.2312/vissym/eurovis05/021-028, fetched 2026-10-26
[S4] Realtime visualization of 3D vector fields using CUDA | Marek's blog, https://marekfiser.com/projects/realtime-visualization-of-3D-vector-fields-using-CUDA/, fetched 2026-10-28 (unofficial)
[S5] Real-Time Smoke Volume Rendering, http://v22015081501727525.yourvserver.net/webpage/dirkfiles/betreutearbeiten/Sowinski_MA_2012.pdf, fetched 2026-10-31 (unofficial)
[S6] DFU, Volume 2, Scientific Visualization: Interactions, Features, Metaphors, Complete Volume, https://doi.org/10.4230/dfu.vol2.sciviz.2011, fetched 2026-10-26 (book)
