# Grid-based Convection-Diffusion Illumination

Also called: Convection-diffusion equation method, PDE-based volume illumination

## Overview
Grid-based Convection-Diffusion Illumination is a real-time volume rendering technique that models light propagation, absorption, and multiple scattering within participating media by solving a unified partial differential equation (PDE) on a regular grid [S1]. It distinguishes itself from Monte Carlo ray tracing by separating illumination modeling from simulation, allowing the use of highly parallelized numerical schemes for real-time performance, and from Summed Area Table (SAT) techniques by producing realistic multiple scattering effects rather than just global shadows [S1].

## How it works
The method computes a light volume representing the energy density distribution inside the participating medium, which is then used during standard volume ray casting to shade sampling points [S1]. The computation is divided into two main phases: direct illumination (convection) and multiple scattering (diffusion) [S1].

### Inputs and Outputs
**Inputs:**
* Volume dataset with spatially varying absorption coefficient $\sigma_a(x)$ and scattering coefficient $\sigma_s$ [S1].
* A set of $N$ light sources, where $N$ is the number of light sources [S1].
* Grid resolution and domain bounds [S1].

**Outputs:**
* A scalar light volume (energy density field) $\rho(x)$ [S1].

### Data Structures
The method operates on a regular 3D grid [S1].
* **Grid:** A 3D array storing the energy density $\rho$.
* **Fields:**
    * $\rho(x)$: Energy density at grid point $x$.
    * $\sigma_a(x)$: Absorption coefficient at grid point $x$.
    * $\sigma_s$: Scattering coefficient (scalar, assumed constant for isotropic scattering) [S1].
    * $u(x)$: Light propagation direction field at point $x$. This is a vector field. For simple light sources (distant, point, cone), $u(x)$ is unique for direct lighting [S1].

### Governing Equation
The light propagation is modeled by the convection-diffusion equation [S1]:

$$
\frac{\partial}{\partial t} \rho (x) = -c u(x) \cdot \nabla \rho (x) - \sigma_a (x)\rho (x) + \nabla \cdot (D\nabla \rho (x))
$$

Where:
* $\rho(x)$ is the energy density [S1].
* $c$ is the speed of light [S1].
* $u(x)$ is the direction field of light propagation [S1].
* $\sigma_a(x)$ is the absorption coefficient [S1].
* $D$ is the diffusion tensor [S1].

For isotropic scattering, the diffusion tensor is simplified to $D = \sigma_s I$, where $\sigma_s$ is the scattering coefficient and $I$ is the identity matrix [S1]. The equation becomes [S1]:

$$
\frac{\partial}{\partial t} \rho (x) = -c u(x) \cdot \nabla \rho (x) - \sigma_a (x)\rho (x) + \sigma_s \nabla^2 \rho (x)
$$

### Algorithm Steps
1. Divide the light simulation into $N$ steps, where $N$ is the number of light sources [S1].
2. For each light source, solve a convection equation to model light propagation and absorption (occlusion) inside the volume domain to obtain a steady-state energy distribution [S1].
3. Accumulate the resultant energy fields from all light sources into a single light volume [S1].
4. Solve a diffusion equation for multiple scattering within the volume [S1].
5. Use standard volume ray casting to evaluate ray integrals, using the light volume to shade sampling points along each ray [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def grid_based_convection_diffusion(volume_data, light_sources, grid_shape, speed_of_light):
    """
    Computes the light volume using grid-based convection-diffusion.
    
    Args:
        volume_data: Object containing absorption coefficient sigma_a[x][y][z] and scattering coefficient sigma_s.
        light_sources: List of light source definitions. Each source has a type ('distant', 'point', 'cone') and parameters.
        grid_shape: Tuple (nx, ny, nz) defining the grid dimensions.
        speed_of_light: Scalar c from the governing equation.
        
    Returns:
        rho: 3D list of lists of floats representing the final light volume (energy density).
    """
    nx, ny, nz = grid_shape
    
    # Initialize energy density grid to zero
    rho = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    
    # Step 1: Direct Illumination (Convection) for each light source
    for light in light_sources:
        # Initialize temporary grid for this light source
        rho_direct = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        
        # Define direction field u(x) based on light type
        # The method assumes a unique light propagation direction for direct lighting [S1]
        u_field = compute_direction_field(light, grid_shape)
        
        # Solve convection equation to get steady state energy distribution
        # The source does not specify the exact numerical solver [G]
        # Standard iterative steady-state update for d/dt rho = -c u . grad rho - sigma_a rho
        dt = 0.01
        for iteration in range(1000):
            rho_new = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
            for x in range(nx):
                for y in range(ny):
                    for z in range(nz):
                        # Approximate gradient using forward differences
                        dx = u_field[x][y][z][0] * (rho_direct[x+1][y][z] - rho_direct[x][y][z]) if x < nx-1 else 0.0
                        dy = u_field[x][y][z][1] * (rho_direct[x][y+1][z] - rho_direct[x][y][z]) if y < ny-1 else 0.0
                        dz = u_field[x][y][z][2] * (rho_direct[x][y][z+1] - rho_direct[x][y][z]) if z < nz-1 else 0.0
                        convection = -speed_of_light * (dx + dy + dz)
                        absorption = -volume_data.sigma_a[x][y][z] * rho_direct[x][y][z]
                        rho_new[x][y][z] = rho_direct[x][y][z] - dt * (convection + absorption)
            rho_direct = rho_new
            
        # Accumulate into the global light volume
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    rho[x][y][z] += rho_direct[x][y][z]
                    
    # Step 2: Multiple Scattering (Diffusion)
    # Solve diffusion equation: d/dt rho = sigma_s * laplacian(rho)
    # The source does not specify the exact numerical solver [G]
    dt = 0.01
    for iteration in range(1000):
        rho_new = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    laplacian = 0.0
                    if x > 0: laplacian += rho[x-1][y][z]
                    if x < nx-1: laplacian += rho[x+1][y][z]
                    if y > 0: laplacian += rho[x][y-1][z]
                    if y < ny-1: laplacian += rho[x][y+1][z]
                    if z > 0: laplacian += rho[x][y][z-1]
                    if z < nz-1: laplacian += rho[x][y][z+1]
                    laplacian -= 6.0 * rho[x][y][z]
                    rho_new[x][y][z] = rho[x][y][z] - dt * (-volume_data.sigma_s * laplacian)
        rho = rho_new
        
    return rho

def compute_direction_field(light, grid_shape):
    """
    Computes the direction field u(x) for a given light source.
    """
    nx, ny, nz = grid_shape
    u_field = [[[None for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                if light.type == 'distant':
                    u_field[x][y][z] = light.direction
                elif light.type == 'point':
                    dx = x - light.position[0]
                    dy = y - light.position[1]
                    dz = z - light.position[2]
                    norm = (dx*dx + dy*dy + dz*dz)**0.5
                    if norm == 0: norm = 1.0
                    u_field[x][y][z] = (dx/norm, dy/norm, dz/norm)
                elif light.type == 'cone':
                    # Direction from cone apex to voxel, clamped to cone angle
                    # Implementation details for cone are not specified in sources [S1]
                    u_field[x][y][z] = (0.0, 0.0, 1.0)
    return u_field
```

### Parameters
* $N$: The number of light sources. The method performs $N$ convection solves [S1].
* $\sigma_s$: The scattering coefficient. Used as the scalar value for the isotropic diffusion tensor $D = \sigma_s I$ [S1].
* $\sigma_a(x)$: The spatially varying absorption coefficient [S1].
* $u(x)$: The light propagation direction field. Assumed to be unique for direct lighting without scattering or reflection/refraction [S1].
* $c$: The speed of light [S1].

### Pitfalls and Edge Cases
* **Light Source Complexity:** The method assumes a unique light propagation direction for direct lighting [S1]. This holds for simple light sources (distant, point, cone) but fails for complex environment lights, which may have multiple incoming directions at a single point [S1].
* **Performance:** The method is optimized for common light sources (distant/directional, point) and may not handle arbitrarily complex environment lights efficiently [S1].

## Operating characteristics
* **Time Complexity:** Not given in the sources.
* **Memory Complexity:** Requires storing the energy density grid $\rho(x)$, the absorption coefficient grid $\sigma_a(x)$, and the direction field $u(x)$ for each light source if computed on the fly or stored [S1].
* **Performance:** The method achieves real-time performance by using highly parallelized grid-based numerical schemes, unlike Monte Carlo ray tracing which is prohibitively expensive [S1].
* **Strengths:** Produces realistic multiple scattering effects, which SAT techniques cannot do [S1]. Supports dynamic transfer function editing and various light sources [S1].
* **Limitations:** Limited to simple light sources for the convection step. Not suitable for complex environment lighting without modification [S1].

## Background
The method was proposed in the paper "Fast global illumination for interactive volume visualization" [S1]. It builds on the idea of separating illumination modeling and simulation, a concept also seen in Precomputed Radiance Transfer (PRT) methods, but adapts it for volume visualization where local and internal light sources are more important than complex distant lighting [S1]. The technique is designed to meet the goals of real-time rendering, support for dynamic transfer functions, and handling of multiple common light sources [S1]. It addresses the limitations of earlier methods like Kajiya-Von Herzen ray tracing (high computational cost) and SAT techniques (limited multiple scattering) [S1].

## Sources
[S1] Fast global illumination for interactive volume visualization, https://doi.org/10.1145/2448196.2448205, fetched 2026-10-30
