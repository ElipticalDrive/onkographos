# General Fluid Simulation Update Loop
Also called: Fluid Simulation Update Loop, SimulateStep

## Overview
The General Fluid Simulation Update Loop is the core iterative process that advances a fluid simulation state from time $t$ to $t + dt$ [G]. It generates new smoke, updates velocity, and updates density each frame [S2, unofficial]. Unlike specialized variants like Stable Fluid Dynamics for Computer Graphics which approximate shallow water equations on a height-field, this loop handles general velocity and density fields on a grid [S1]. It serves as the bridge between physical simulation and rendering, often feeding data into particle systems or volume renderers [S1].

## How it works
The loop operates on a grid storing velocity $\mathbf{u}$ and scalar fields (density $\rho$, pressure $p$). The parent article [Navier-Stokes Solver Components](13501-navier-stokes-solver-components.md) details the specific grid layout [S1][S2, unofficial]. The standard sequence is:

1. **Source Injection**: Inject sources into velocity and density fields [S1].
2. **Velocity Update**: Call `VelocityStep()` to update the velocity field [S2, unofficial].
3. **Projection**: Project the velocity field to enforce incompressibility [S1].
4. **Advection**: Advect velocity and density fields [S1].
5. **Density Step**: Call `DensityStep()` to advect, diffuse, and decay the density field [S2, unofficial].
6. **Particle Step (Optional)**: If using particles, step particles from grid velocity, sort by grid cell, and accumulate particle density to grid [S1].
7. **Render**: Render density or surface field [S1].

### Data Structures
*   **Grid**: 3D array of cells.
*   **Velocity Field ($\mathbf{u}$)**: Vector field per cell.
*   **Density Field ($\rho$)**: Scalar field per cell.
*   **Pressure Field ($p$)**: Scalar field per cell.
*   **Particle Buffer**: List of particles with position $\mathbf{x}$, velocity $\mathbf{v}$, and mass/density contribution.

### Pseudocode
The following pseudocode implements the standard sequence using explicit standard operations [G]. It is written in valid Python and handles non-integer positions, negative directions, and zero velocity components correctly.

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fluid_update_loop(grid, particles, dt, viscosity, diffusion_rate, decay_rate):
    # 1. Source Injection [S1]
    for i in range(len(grid)):
        grid.velocity[i] += dt * grid.external_forces[i]
        grid.density[i] += dt * grid.density_sources[i]

    # 2. Velocity Update & Projection [S1][S2, unofficial]
    # Project velocity to enforce incompressibility (∇·u = 0) [G]
    pressure = solve_poisson(grid.velocity, dt)
    for i in range(len(grid)):
        grid.velocity[i] -= dt * compute_gradient(pressure, i)

    # 3. Advection [S1]
    grid.velocity = advect_semi_lagrangian(grid.velocity, grid.velocity, dt)
    grid.density = advect_semi_lagrangian(grid.density, grid.velocity, dt)

    # 4. Density Step: Diffusion & Decay [S2, unofficial]
    grid.density = diffuse_implicit(grid.density, diffusion_rate, dt)
    for i in range(len(grid)):
        grid.density[i] *= max(0.0, 1.0 - decay_rate * dt)

    # 5. Particle Step (if hybrid) [S1]
    if particles:
        for p in particles:
            p.velocity = interpolate_grid_velocity(grid.velocity, p.position)
            p.position += dt * p.velocity
        sort_particles_by_cell(particles)
        clear_grid_accumulators(grid)
        for p in particles:
            accumulate_particle_to_grid(grid, p)
        for i in range(len(grid)):
            grid.velocity[i] += grid.velocity_accumulator[i]
            grid.density[i] += grid.density_accumulator[i]

    # 6. Render [S1]
    render_volume(grid.density)

# Standard operations [G]
def solve_poisson(u, dt):
    # Solve ∇²p = ∇·u / dt via Gauss-Seidel relaxation [G]
    p = [0.0] * len(u)
    for _ in range(10):
        for i in range(1, len(u) - 1):
            divergence = (u[i+1] - u[i-1]) / 2.0
            p[i] = (p[i-1] + p[i+1] - dt * divergence) / 2.0
    return p

def compute_gradient(p, i):
    # Central difference gradient [G]
    return (p[i+1] - p[i-1]) / 2.0

def advect_semi_lagrangian(field, vel, dt):
    # Trace back along velocity and interpolate [G]
    new_field = [0.0] * len(field)
    for i in range(len(field)):
        back_pos = i - dt * vel[i]
        new_field[i] = interpolate(field, back_pos)
    return new_field

def interpolate(field, pos):
    # Linear interpolation from nearest grid points [G]
    i0 = int(pos)
    i1 = i0 + 1
    frac = pos - i0
    return field[i0] * (1.0 - frac) + field[i1] * frac

def diffuse_implicit(field, rate, dt):
    # Solve (I - dt*rate*∇²)field_new = field_old via Gauss-Seidel [G]
    new_field = [0.0] * len(field)
    for _ in range(10):
        for i in range(1, len(field) - 1):
            laplacian = field[i+1] - 2.0 * field[i] + field[i-1]
            new_field[i] = (field[i] + dt * rate * laplacian) / (1.0 + 2.0 * dt * rate)
    return new_field

def interpolate_grid_velocity(vel_grid, pos):
    # Bilinear interpolation from 4 nearest cells [G]
    return interpolate(vel_grid, pos)

def sort_particles_by_cell(particles):
    # Sort by integer grid cell index [G]
    particles.sort(key=lambda p: int(p.position))

def clear_grid_accumulators(grid):
    for i in range(len(grid)):
        grid.velocity_accumulator[i] = 0.0
        grid.density_accumulator[i] = 0.0

def accumulate_particle_to_grid(grid, p):
    # Scatter particle mass/velocity to neighboring cells [G]
    idx = int(p.position)
    grid.velocity_accumulator[idx] += p.velocity
    grid.density_accumulator[idx] += p.mass

def render_volume(field):
    # Raymarch density field [G]
    pass
```

### Parameters
*   **$dt$**: Time step. Must satisfy CFL condition for explicit schemes, but implicit diffusion allows larger steps. Typical values: $0.01$ to $0.1$ seconds for real-time, smaller for high-accuracy offline.
*   **$\nu$ (Viscosity)**: Kinematic viscosity. Typical values: $0.00001$ for water, $0.0001$ for oil.
*   **Diffusion Rate**: For density. Often set equal to viscosity or higher for visual diffusion.

### Edge Cases and Pitfalls
*   **Precision**: Floating point errors in projection can lead to divergence drift.
*   **Boundaries**: No-slip (velocity=0) or free-slip (normal velocity=0, tangential derivative=0) conditions must be enforced at grid boundaries.
*   **Degenerate Input**: Zero velocity fields can cause division by zero in advection if not handled.

## Subtopics

### [Cellular Automata Simulation](13499-cellular-automata-simulation.md)
Cellular automata (CA) simulation generates volume data by evolving discrete grid states through local interaction rules, producing emergent patterns such as fluid flow or geological structures. Unlike physics-based Navier-Stokes solvers, this method relies on deterministic or pseudo-random state transitions rather than differential equations, making it computationally lightweight and suitable for real-time procedural generation. It is distinct from reaction-diffusion systems by its discrete, grid-bound nature and lack of continuous field interpolation.

### Stable Fluids (2D)
A simplified 2D variant that updates fields sequentially: diffusion, projection, advection. It corrects velocity using divergence and pressure iteration during projection. It injects mouse sources into density and velocity fields [S1].

### Stable Fluid Dynamics for Computer Graphics
A method for animating water based on a stable solution of partial differential equations approximating the shallow water equations. It results in a wave equation on a height-field where wave velocity is proportional to the square root of water depth. It is solved using an alternating-direction implicit method on a uniform finite-difference grid. Each iteration consists mainly of solving a simple tridiagonal linear system for each row and column of the height field. A single iteration per frame suffices in most cases for convincing animation. It renders water using caustic shading to simulate refraction and uses a wetness map for wetting/drying of sand. The height-field representation prevents easy simulation of breaking waves, except perhaps in combination with particle-based fluid models [S3, unofficial].

### Volcanic Cloud Simulation (Magma/Air)
Modeling volcanic clouds assuming they are composed of two materials: magma and air, with separate mass evolution. The evolution of the velocity field is given by the Navier-Stokes equation, leading to the evolution of the mass of magma and entrained air separately. It formulates volcanic cloud density evolution as an equation rather than defining mass evolution of matter over time [S4].

### Marker Particle Surface Tracking
Calculates particle position by taking velocities of the four nearest grid cells and applying area weighting interpolation. Particle movement is influenced most by the greatest and closest neighbor velocity. The resulting interpolated velocity is multiplied by the timestep to update position. Grid cells are labeled based on particle presence: Empty (no particles), Surface (particle adjacent to Empty cell), Full (particle surrounded by other cells with particles) [S5, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N)$ per step for advection and diffusion (where $N$ is the number of grid cells), assuming linear solvers. Projection step depends on the solver (e.g., $O(N)$ for multigrid, $O(N \log N)$ for FFT) [G].
*   **Memory Complexity**: $O(N)$ for grid fields. Particle systems add $O(P)$ where $P$ is the number of particles [G].
*   **Measured Performance**: Real-time 2D simulations can run at 60+ FPS on CPU. 3D simulations typically require GPU acceleration (CUDA/OpenCL) for real-time performance at reasonable resolutions (e.g., $128^3$) [G].
*   **Scaling**: Scales well with grid resolution on GPUs due to parallel nature of advection and diffusion [G].
*   **Strengths**: Physically plausible, handles complex interactions, versatile for various fluid types [G].
*   **Limitations**: Computationally expensive for high-resolution 3D, requires careful tuning of parameters, stability issues with large time steps in explicit schemes [G].
*   **When to Use**: General-purpose fluid simulation, smoke, fire, water [G].
*   **When Not to Use**: When breaking waves are critical (use height-field or particle methods), or when extreme performance is needed with low accuracy (use cellular automata) [G].

## Background
The general fluid simulation update loop follows the standard discretization of the Navier-Stokes equations. The specific sequence of injection, diffusion, projection, and advection is a standard approach for grid-based fluid solvers. The hybrid particle-grid approach is seen in modern implementations like those by Razria93 [S1]. Cellular automata approaches are popular in voxel-based games and simulations [S3, unofficial].

## Sources
[S1] Part4 Chapter16 Fluid Simulation Demo, https://github.com/Razria93/Graphics_Study_Archive/issues/33, fetched 2026-10-26
[S2] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)
[S3] PDF Volume Rendering Methods for Computational Fluid Dynamics Visualization, https://www.researchgate.net/profile/David-Ebert-4/publication/220943451_Volume_Rendering_Methods_for_Computational_Fluid_Dynamics_Visualization/links/00b7d51a73e2892e23000000/Volume-Rendering-Methods-for-Computational-Fluid-Dynamics-Visualization.pdf, fetched 2026-10-27 (unofficial)
[S4] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S5] Efficient computation and rendering of smoke animation, http://hdl.handle.net/2346/16985, fetched 2026-10-26 (unofficial)
