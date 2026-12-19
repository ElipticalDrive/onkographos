# Smoke Source Injection

Also called: GenerateSmoke, SmokeSourceVolumetric

## Overview
Smoke Source Injection initializes a volumetric smoke source at a specified grid location by assigning density and velocity to specific grid cells [S1, S2, unofficial]. It solves the problem of introducing initial mass and momentum into a Navier-Stokes solver domain [S1, S2, unofficial]. It is distinguished from [Smoke Advection](4639-smoke-advection.md) by its role as a forcing term that adds new data rather than moving existing data, and from the [General Fluid Simulation Update Loop](13472-general-fluid-simulation-update-loop.md) by its specific focus on boundary/initial condition setup rather than the full time-step integration [S1, S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Grid resolution $RES$, source center coordinates $(centerY, centerZ)$, source radius threshold, initial density magnitude parameter, initial velocity vector, and random number generator state [S1, S2, unofficial].
*   **Outputs:** Updated density field $\rho$ and velocity field $\mathbf{u}$ (specifically $u_x$) at the source location [S1, S2, unofficial].

**Data Structures:**
The method operates on the structured 3D grid defined in [Parent](13501-navier-stokes-solver-components.md). Fields are stored in linear arrays indexed by a helper function $\mathcal{I}(x, y, z)$ [S1, unofficial].
*   `this->_density`: Array of floats representing scalar density [S1, unofficial].
*   `this->_velX`: Array of floats representing the X-component of velocity [S1, unofficial].
*   Grid dimensions are assumed to be $RES \times RES \times RES$ or similar, with the source typically placed at a fixed X-slice (e.g., index 5) [S1, unofficial].

**Parameters:**
*   $centerY$: Y-axis center of the smoke source. Typical value: $RES/4$ [S1, unofficial].
*   $centerZ$: Z-axis center of the smoke source. Typical value: $RES/2$ [S1, unofficial].
*   $radius$: The radial distance threshold for the source. Typical value: $RES/10$ [S1, unofficial].
*   $dens$: Initial density value. In [S1, unofficial], this is randomized per cell as $(rand() \% 1000) / 1000.0$ [S1, unofficial]. In [S2, unofficial], this is a configurable float `smoke_amount` [S2, unofficial].
*   $velX$: X-velocity magnitude. Typical value: $2.0$ [S1, unofficial]. In [S2, unofficial], this is a configurable `Vector3` `smoke_initial_velocity` [S2, unofficial].
*   $active$: Boolean flag. Defined in [S2, unofficial] but noted as unused in the provided snippet [S2, unofficial].

**Steps:**
1.  Iterate through the grid indices $i$ and $j$ corresponding to the Y and Z axes, from $1$ to $N$ (where $N$ relates to $RES$) [S1, unofficial].
2.  Calculate the 2D Euclidean distance from the center in the Y-Z plane using the hypotenuse function:
    $$ d = \text{hypot}(i - centerY, j - centerZ) $$
3.  Check if the distance is within the source radius:
    $$ d < \frac{RES}{10} $$
4.  If the condition is met, update the density and velocity at the specific grid index (e.g., fixed X index 5):
    *   Set density: $\rho_{5,i,j} = dens$ [S1, unofficial].
    *   Set X-velocity: $u_{x,5,i,j} = 2.0$ [S1, unofficial].
    *   In the Unity implementation, the velocity vector is added to the solver's velocity field at the transform's world position [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def inject_smoke(grid_res, center_y, center_z, base_density, velocity_x):
    """
    Injects smoke into a 3D grid at a specific location.
    
    Args:
        grid_res (int): Resolution of the grid (assumed cubic).
        center_y (float): Y-coordinate of the source center.
        center_z (float): Z-coordinate of the source center.
        base_density (float): Base density value to inject.
        velocity_x (float): X-velocity value to inject.
    """
    # Initialize flat arrays for density and X-velocity
    size = grid_res * grid_res * grid_res
    density_field = [0.0] * size
    velocity_x_field = [0.0] * size
    
    # Fixed X-index for the source slice, as per [S1, unofficial]
    source_x_index = 5 
    
    # Radius threshold as per [S1, unofficial]
    radius_threshold = grid_res / 10.0
    
    # Iterate over Y and Z dimensions from 1 to grid_res-1 as per [S1, unofficial]
    for i in range(1, grid_res):
        for j in range(1, grid_res):
            # Calculate distance from center in Y-Z plane
            dist = ((i - center_y) ** 2 + (j - center_z) ** 2) ** 0.5
            
            if dist < radius_threshold:
                # Density generation: random in [0.0, 1.0) per [S1, unofficial]
                # or use provided base_density per [S2, unofficial]
                current_density = base_density
                
                # Compute 1D linear index from 3D coordinates (x, y, z)
                # Standard row-major layout: idx = x + y * grid_res + z * grid_res * grid_res
                idx = source_x_index + i * grid_res + j * grid_res * grid_res
                
                # Update fields
                density_field[idx] = current_density
                velocity_x_field[idx] = velocity_x
```

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** The source is placed at a fixed X-index (5 in [S1, unofficial]). If this index is near the domain boundary, it may interact with boundary handling routines (e.g., no-slip walls) [S1, unofficial].
*   **Precision:** Floating-point comparisons for distance checks should account for grid alignment [G].
*   **Randomness:** [S1, unofficial] uses a simple modulo-based random generator which may have low entropy [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(R^2)$ per injection step, where $R$ is the grid resolution in the Y-Z plane, as it iterates over a 2D slice [S1, unofficial].
*   **Memory Complexity:** $O(1)$ auxiliary space, as it modifies the grid in-place [S1, unofficial].
*   **Strengths:** Simple to implement; provides a clear, localized source of mass and momentum [S1, S2, unofficial].
*   **Limitations:** The source is static and cylindrical in [S1, unofficial]; [S2, unofficial] allows for transform-based positioning but is tied to the Unity engine [S1, S2, unofficial]. The random density in [S1, unofficial] may cause visual noise if not smoothed [S1, unofficial].

## Background
The method originates from early GPU-based fluid simulation tutorials and open-source implementations. [S1, unofficial] presents a C++/OpenGL implementation using shaders for rendering but CPU-side logic for injection [S1, unofficial]. [S2, unofficial] adapts the concept for Unity using Compute Shaders for the solver backend [S2, unofficial].

## Sources
[S1] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)
[S2] furkanunsal42/VolumetricSmoke, https://github.com/furkanunsal42/VolumetricSmoke, fetched 2026-10-26 (unofficial)
