# Smoke Source Injection

Also called: GenerateSmoke, SmokeSourceVolumetric

## Overview
Smoke Source Injection initializes a volumetric smoke source at a specified grid location by assigning density and velocity to specific grid cells [S1, S2, unofficial]. It solves the problem of introducing initial mass and momentum into a Navier-Stokes solver domain [S1, S2, unofficial]. It is distinguished from [Smoke Advection](4639-smoke-advection.md) by its role as a forcing term that adds new data rather than moving existing data, and from the [General Fluid Simulation Update Loop](13472-general-fluid-simulation-update-loop.md) by its specific focus on boundary/initial condition setup rather than the full time-step integration [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Grid resolution parameters, source center coordinates, and density/velocity values [S1, S2, unofficial].
*   **Outputs:** Updated density and velocity fields at the source location [S1, S2, unofficial].

**Data Structures:**
The method operates on a structured 3D grid where fields are discretized [G]. Density is stored in a linear array `this->_density` and X-velocity in `this->_velX` [S1, unofficial]. Grid indices are mapped to linear offsets via a helper function $\mathcal{I}(x, y, z)$ [S1, unofficial]. The source is typically placed at a fixed X-slice (e.g., index 5) [S1, unofficial].

**Parameters:**
*   $centerY$: Y-axis center of the smoke source. Typical value: $RES/4$ [S1, unofficial].
*   $centerZ$: Z-axis center of the smoke source. Typical value: $RES/2$ [S1, unofficial].
*   $radius$: Radial distance threshold for the source. Typical value: $RES/10$ [S1, unofficial].
*   $dens$: Initial density value. In [S1, unofficial], this is randomized per cell as $(rand() \% 1000) / 1000.0$ [S1, unofficial]. In [S2, unofficial], this is a configurable float `smoke_amount` [S2, unofficial].
*   $velX$: X-velocity magnitude. Typical value: $2.0$ [S1, unofficial]. In [S2, unofficial], this is a configurable `Vector3` `smoke_initial_velocity` [S2, unofficial].
*   $active$: Boolean flag. Defined in [S2, unofficial] but noted as unused in the provided snippet [S2, unofficial].

**Steps:**
1.  Iterate through grid indices $i$ and $j$ corresponding to the Y and Z axes, from $1$ to $N$ (where $N$ corresponds to the grid resolution) [S1, unofficial].
2.  Calculate the 2D Euclidean distance from the center in the Y-Z plane:
    $$ d = \text{hypot}(i - centerY, j - centerZ) $$
3.  Check if the distance is within the source radius:
    $$ d < \frac{RES}{10} $$
4.  If the condition is met, update the density and X-velocity at the fixed X-index (e.g., 5) using the linear index mapping:
    *   Set density: $\rho_{5,i,j} = dens$ [S1, unofficial].
    *   Set X-velocity: $u_{x,5,i,j} = velX$ [S1, unofficial].
    *   In the Unity implementation, the velocity vector is injected at the component's transform world position during the physics update loop [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inject_smoke(grid_res, center_y, center_z, density_val, velocity_val, density_field, velocity_x_field):
    """
    Injects smoke into a 3D grid at a specific location.
    
    Args:
        grid_res (int): Resolution of the grid (assumed cubic).
        center_y (float): Y-coordinate of the source center.
        center_z (float): Z-coordinate of the source center.
        density_val (float): Density value to inject (randomized per cell in [S1, unofficial] or fixed per [S2, unofficial]).
        velocity_val (float): X-velocity value to inject.
        density_field (list): Pre-allocated linear array for density.
        velocity_x_field (list): Pre-allocated linear array for X-velocity.
    """
    # Helper to map 3D grid coordinates to linear array index
    def _I(x, y, z):
        return x * grid_res * grid_res + y * grid_res + z

    source_x = 5
    radius_threshold = grid_res / 10.0

    for i in range(1, grid_res):
        for j in range(1, grid_res):
            dist = ((i - center_y) ** 2 + (j - center_z) ** 2) ** 0.5
            if dist < radius_threshold:
                idx = _I(source_x, i, j)
                density_field[idx] = density_val
                velocity_x_field[idx] = velocity_val
```

**Edge Cases and Pitfalls:**
*   The source is placed at a fixed X-index (5 in [S1, unofficial]). If this index is near the domain boundary, it may interact with boundary handling routines [G].
*   Floating-point comparisons for distance checks should account for grid alignment [G].
*   The random density generation in [S1, unofficial] uses a simple modulo-based generator which may have low entropy [S1, unofficial].

## Operating characteristics
*   Time and memory complexity are not given in the sources.
*   **Strengths:** Simple to implement; provides a clear, localized source of mass and momentum [S1, S2, unofficial].
*   **Limitations:** The source is static and cylindrical in [S1, unofficial]; [S2, unofficial] allows for transform-based positioning but is tied to the Unity engine [S2, unofficial]. The random density in [S1, unofficial] may cause visual noise if not smoothed [S1, unofficial].

## Background
The method originates from early GPU-based fluid simulation tutorials and open-source implementations [S1, S2, unofficial]. [S1, unofficial] presents a C++/OpenGL implementation using shaders for rendering but CPU-side logic for injection [S1, unofficial]. [S2, unofficial] adapts the concept for Unity using Compute Shaders for the solver backend [S2, unofficial].

## Sources
[S1] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)
[S2] furkanunsal42/VolumetricSmoke, https://github.com/furkanunsal42/VolumetricSmoke, fetched 2026-10-26 (unofficial)
