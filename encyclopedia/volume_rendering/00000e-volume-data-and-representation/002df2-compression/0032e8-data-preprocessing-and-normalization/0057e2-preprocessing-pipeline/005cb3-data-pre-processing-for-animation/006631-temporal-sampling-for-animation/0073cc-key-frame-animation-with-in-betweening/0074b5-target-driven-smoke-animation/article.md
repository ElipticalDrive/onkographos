# Target-Driven Smoke Animation
Also called: Driving force smoke, Gathering force smoke

## Overview
Target-Driven Smoke Animation is a method for generating complex smoke formations by using target smoke states to attract particles via a driving force and a gathering force to prevent dissipation [S1, unofficial]. Unlike [Key-Frame Animation with In-Betweening](22856-key-frame-animation-with-in-betweening.md), which interpolates between discrete states, this method operates on an instant-by-instant basis, allowing smoke to be herded into a formation without requiring an exact match at a specific time [S1, unofficial]. It is distinguished by its use of a "gathering force" that diffuses density error only near the target vicinity, solving the problem of insufficient initial density or excessive diffusion [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Current smoke state (density field $\rho$, velocity field $\mathbf{u}$), target smoke state (target density field $\rho_{\text{target}}$), and control parameters (driving force smoothing, simulation speed, smoke speed, wispy-ness) [S1, unofficial].
*   **Output:** Updated smoke state for the next time step [S1, unofficial].

**Data Structures:**
*   **Density Field:** A grid storing scalar density values $\rho$ [S1, unofficial].
*   **Velocity Field:** A grid storing vector velocity values $\mathbf{u}$ [S1, unofficial].
*   **Target Density Field:** A grid storing scalar target density values $\rho_{\text{target}}$ [S1, unofficial].

**Parameters:**
*   **Driving Force Smoothing:** Organizes smoke formation [S1, unofficial].
*   **Simulation Speed:** Controls overall pace [S1, unofficial].
*   **Smoke Speed:** Controls particle advection rate [S1, unofficial].
*   **Wispy-ness:** Adjusts final formation texture [S1, unofficial].

**Steps:**
1.  **Define Target States:** Set the desired target density field $\rho_{\text{target}}$ for the current frame or sequence [S1, unofficial].
2.  **Apply Driving Force:** Compute a driving force that advects smoke toward the next target at each instant [S1, unofficial].
3.  **Decrease Momentum:** Reduce the driving force momentum as the smoke approaches the target state to allow it to come to rest [S1, unofficial].
4.  **Blur Target Values:** Briefly blur the target density values $\rho_{\text{target}}$ to facilitate the smoke coming to rest at the target [S1, unofficial].
5.  **Calculate Density Error:** Compute the density error $E$ as the difference between the initial (current) density and the target density: $E = \rho_{\text{target}} - \rho$ [S1, unofficial].
6.  **Apply Gathering Force:** Diffuse the density error $E$ using a gathering force. This diffusion is applied only in areas where smoke is already at or near the target vicinity to prevent early-stage diffusion [S1, unofficial].
7.  **Multiple Field Flow:** Split smoke into separate fields with independent paths toward the target, while keeping the overall velocity field unaffected [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def target_driven_smoke_step(density, velocity, target_density, params):
    # Step 4: Blur target values briefly to allow smoke to come to rest
    blurred_target = box_blur(target_density, kernel_size=3)

    # Step 5: Calculate density error (difference between initial and target density)
    density_error = blurred_target - density

    # Step 2 & 3: Apply driving force to advect toward target, decreasing momentum as it approaches
    # Not given in the sources: Exact formula for driving force calculation and momentum decay.
    driving_force = density_error * params['driving_smoothing']

    # Step 6: Apply gathering force to diffuse density error only near target vicinity
    # Not given in the sources: Exact gathering force formula and vicinity definition.
    vicinity_mask = (blurred_target > params.get('vicinity_threshold', 0.1))
    gathering_force = density_error * vicinity_mask

    # Combine forces
    total_force = driving_force + gathering_force

    # Step 7: Multiple field flow to split smoke into separate fields with independent paths
    # Not given in the sources: Implementation details for multiple field flow.
    if params.get('use_multiple_fields', False):
        density, velocity = split_fields(density, velocity, params['wispyness'])

    # Update velocity based on total force and smoke speed
    new_velocity = velocity + total_force * params['smoke_speed']

    # Advect density using new velocity and simulation speed
    # Not given in the sources: Specific advection scheme (e.g., semi-Lagrangian).
    new_density = advect_field(density, new_velocity, params['sim_speed'])

    return new_density, new_velocity

def box_blur(grid, kernel_size=3):
    """Simple box blur for grid values."""
    blurred = grid.copy()
    offset = kernel_size // 2
    h, w = grid.shape
    for i in range(offset, h - offset):
        for j in range(offset, w - offset):
            blurred[i, j] = grid[i-offset:i+offset+1, j-offset:j-offset+1].mean()
    return blurred

def advect_field(field, velocity, dt):
    """Standard semi-Lagrangian advection step."""
    advected = field.copy()
    h, w = field.shape
    for i in range(h):
        for j in range(w):
            x = i - velocity[i, j, 0] * dt
            y = j - velocity[i, j, 1] * dt
            advected[i, j] = interpolate(field, x, y)
    return advected

def split_fields(density, velocity, wispyness):
    """Split density into separate fields with independent paths, keeping velocity unaffected."""
    # Not given in the sources: Exact splitting logic.
    bias = wispyness * 0.1
    new_density = density.copy()
    new_density[:, 0] *= (1.0 + bias)
    new_density[:, -1] *= (1.0 - bias)
    return new_density, velocity

def interpolate(grid, x, y):
    """Bilinear interpolation for grid values."""
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, grid.shape[1] - 1), min(y0 + 1, grid.shape[0] - 1)
    dx, dy = x - x0, y - y0
    val = (1 - dx) * (1 - dy) * grid[x0, y0] + dx * (1 - dy) * grid[x1, y0] + \
          (1 - dx) * dy * grid[x0, y1] + dx * dy * grid[x1, y1]
    return val
```

**Pitfalls:**
*   Smoke diffusion and insufficient initial density can prevent matching target density fields [S1, unofficial].
*   The gathering force solves this by diffusing density error only near the target vicinity to prevent early-stage diffusion [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1, unofficial].
*   **Memory Complexity:** Not given in the sources [S1, unofficial].
*   **Measured Performance:** Not given in the sources [S1, unofficial].
*   **Strengths:** Allows for complex, realistic smoke formations; flexible as it does not require exact timing matches; gathering force prevents dissipation [S1, unofficial].
*   **Limitations:** Lacks direct quality control; requires tweaking parameters rather than intuitive hands-on approach; results may not be physically true [S1, unofficial].
*   **When to Use:** When creating complex, artistic smoke animations where exact keyframe matching is not required [S1, unofficial].
*   **When Not to Use:** When direct, intuitive hands-on control is preferred over parameter tweaking, or when physically regulated results are required [S1, unofficial].

## Background
The method was introduced by Fattal and Lischinski [3] as a major step in creating realistic and complex smoke animations [S1, unofficial]. It differs from optimal approximation of keyframes by using target states to attract smoke particles [S1, unofficial]. It allows animators to control smoke fields sharing the same fluid [S1, unofficial]. The method is part of a broader effort to tame liquids and smoke for rapidly changing targets, as seen in related work by Lin Shi and Yizhou Yu [20] [S1, unofficial].

## Sources
[S1] Efficient computation and rendering of smoke animation, http://hdl.handle.net/2346/16985, fetched 2026-10-26 (unofficial)
