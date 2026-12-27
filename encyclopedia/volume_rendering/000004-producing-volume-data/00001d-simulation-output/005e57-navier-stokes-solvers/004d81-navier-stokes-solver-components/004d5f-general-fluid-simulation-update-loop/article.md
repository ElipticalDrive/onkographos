# General Fluid Simulation Update Loop

Also called: Fluid Simulation Update Loop, SimulateStep

## Overview
The General Fluid Simulation Update Loop is the primary per-frame mechanism that advances a fluid state by injecting sources, updating velocity, and updating density [S2, unofficial]. It solves the problem of temporal integration for grid-based fluid dynamics by sequentially applying physical operators: forcing, transport, and relaxation [G]. Unlike [Smoke Source Injection](2494-smoke-source-injection.md) which handles only input, or [Smoke Advection](4639-smoke-advection.md) which handles only transport, this loop orchestrates the entire state transition [S1][S2, unofficial]. It builds on [Navier-Stokes Solver Components](13501-navier-stokes-solver-components.md) by defining the execution order and data flow between them [G].

## How it works
**Inputs:**
- Current velocity field $\mathbf{u}$ (staggered or collocated) [G].
- Current density field $\rho$ [G].
- Source terms for velocity $\mathbf{f}_u$ and density $f_\rho$ [S1][S2, unofficial].
- Time step $dt$ [G].
- Optional particle system state (positions, velocities) [S1].

**Outputs:**
- Updated velocity field $\mathbf{u}'$ [S2, unofficial].
- Updated density field $\rho'$ [S2, unofficial].
- Updated particle positions (if applicable) [S1].

**Data Structures:**
- Structured 3D grid fields for $\mathbf{u}$ and $\rho$ [G].
- Particle list containing position $\mathbf{p}$ and velocity $\mathbf{v}$ [S1][S5, unofficial].

**Steps:**
1. **Inject Sources:** Add external forces and mass to the fields [S1][S2, unofficial].
   - Inject velocity sources into the velocity field [S1][S2, unofficial].
   - Inject density sources into the density field [S1][S2, unofficial].
   - If using particles, step particle positions from grid velocity, sort by grid cell, and accumulate particle density to the grid [S1].
2. **Velocity Step:** Update the velocity field to satisfy physical constraints and advection [S2, unofficial].
   - Diffuse the velocity field [S1].
   - Project the velocity field by solving a Poisson equation for pressure $p$ and correcting velocity using divergence and pressure iteration [S1].
   - Advect the velocity field [S1][S2, unofficial].
3. **Density Step:** Update the density field [S2, unofficial].
   - Advect the density field using the updated velocity field [S1][S2, unofficial].
   - Diffuse the density field [S2, unofficial].
   - Apply decay to the density field [S2, unofficial].
4. **Render (Optional):** Render the density or surface field [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simulate_step(u, rho, dt, source_u, source_rho, particles=None):
    # 1. Inject Sources
    u = u + source_u * dt
    rho = rho + source_rho * dt
    if particles is not None:
        for p in particles:
            v_interp = interpolate_velocity(p.pos, u)
            p.pos = p.pos + v_interp * dt
        sort_particles_by_cell(particles)
        accumulate_particle_density(particles, rho)
    # 2. Velocity Step
    u = diffuse_velocity(u, dt)
    p = solve_poisson(u, dt)
    u = u - gradient(p, dt)
    u = advect_velocity(u, dt)
    # 3. Density Step
    rho = advect_density(rho, u, dt)
    rho = diffuse_density(rho, dt)
    rho = rho * decay_rate  # Decay step per source [S2, unofficial]
    # 4. Render (Optional)
    render_density(rho)
    return u, rho

def interpolate_velocity(pos, u):
    # Area-weighted interpolation from 4 nearest grid cells [S5, unofficial]
    cells = find_nearest_cells(pos, u)
    return sum(cell.vel * cell.area for cell in cells) / sum(cell.area for cell in cells)

def sort_particles_by_cell(particles):
    particles.sort(key=lambda p: grid_index(p.pos))

def accumulate_particle_density(particles, rho):
    for p in particles:
        idx = grid_index(p.pos)
        rho[idx] += p.mass

def grid_index(pos):
    return (pos / cell_size).astype(int)

def diffuse_velocity(u, dt):
    return u + dt * laplacian(u)

def solve_poisson(u, dt):
    # Solve ∇²p = ∇·u / dt using Jacobi iteration
    rhs = divergence(u) / dt
    p = zeros_like(u)
    for _ in range(max_iterations):
        p = (laplacian(p) + rhs) / laplacian_coeff
    return p

def gradient(p, dt):
    return dt * finite_difference_gradient(p)

def advect_velocity(u, dt):
    return semi_lagrangian_advect(u, u, dt)

def advect_density(rho, u, dt):
    return semi_lagrangian_advect(rho, u, dt)

def diffuse_density(rho, dt):
    return rho + dt * laplacian(rho)

def render_density(rho):
    # Volume rendering or surface extraction [S1]
    pass

# Standard helper definitions
def laplacian(field):
    return field[1:,1:,1:] + field[:-1,1:,1:] + field[1:,:-1,1:] + field[1:,1:,:-1] + field[1:,:-1,:-1] + field[:-1,:-1,:-1] - 6*field[1:-1,1:-1,1:-1]

def divergence(u):
    return (u[1:,1:,1:] - u[:-1,1:,1:]) + (u[1:,1:,1:] - u[1:,:-1,1:]) + (u[1:,1:,1:] - u[1:,1:,:-1])

def finite_difference_gradient(p):
    return (p[1:,1:,1:] - p[:-1,1:,1:], p[1:,1:,1:] - p[1:,:-1,1:], p[1:,1:,1:] - p[1:,1:,:-1])

def semi_lagrangian_advect(field, vel, dt):
    back_pos = field.pos - vel * dt
    return interpolate_field(back_pos, field)

def find_nearest_cells(pos, u):
    # Returns list of 4 nearest grid cells with positions and areas
    return [...]
```

**Parameters:**
- $dt$: Time step size. Stability depends on CFL condition [G].
- Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Boundaries:** Proper handling of boundary conditions for velocity (no-slip, free-slip) and density (zero-flux) is required during projection and advection [G].
- **Precision:** Floating-point accumulation during particle-to-grid transfer and pressure solves can introduce numerical noise; double precision or renormalization may be required for long simulations [G].
- **Degenerate Input:** Not given in the sources.

## Subtopics

### [Cellular Automata Simulation](13499-cellular-automata-simulation.md)
Cellular automata simulation generates volume data by evolving discrete grid states through local interaction rules, producing emergent patterns such as fluid flow or geological structures. Unlike physics-based Navier-Stokes solvers, this method relies on deterministic or pseudo-random state transitions rather than differential equations, making it computationally lightweight and suitable for real-time procedural generation.

### Stable Fluids (2D)
This variant updates 2D fields sequentially: diffusion, projection, and advection [S1]. It corrects the velocity field using divergence and pressure iteration during projection [S1]. Mouse sources are injected into density and velocity fields [S1].

### Stable Fluid Dynamics for Computer Graphics
A method for animating water based on a stable solution of partial differential equations approximating the shallow water equations [S3, unofficial]. It results in a wave equation on a height-field where wave velocity is proportional to the square root of water depth [S3, unofficial]. It solves the wave equation with an alternating-direction implicit method on a uniform finite-difference grid, solving tridiagonal linear systems for each row and column [S3, unofficial]. A single iteration per frame suffices for convincing animation [S3, unofficial]. It renders water using caustic shading and a wetness map for sand [S3, unofficial]. The height-field representation prevents easy simulation of breaking waves [S3, unofficial].

### Volcanic Cloud Simulation (Magma/Air)
Models volcanic clouds as two materials: magma and air, with separate mass evolution [S4]. The velocity field evolves via Navier-Stokes equations, leading to separate evolution of magma and entrained air mass [S4]. Volcanic cloud density evolution is formulated as an equation rather than defining mass evolution of matter over time [S4].

### Marker Particle Surface Tracking
Calculates particle position by taking velocities of the four nearest grid cells and applying area weighting interpolation [S5, unofficial]. Particle movement is influenced most by the greatest and closest neighbor velocity [S5, unofficial]. Particle position is updated by multiplying interpolated velocity by timestep [S5, unofficial]. Grid cells are labeled Empty (no particles), Surface (particle adjacent to Empty cell), or Full (particle surrounded by other cells with particles) [S5, unofficial].

## Operating characteristics
- **Time Complexity:** Dominated by the Poisson solve (projection) and advection steps. Typically $O(N)$ per iteration for multigrid Poisson solvers, where $N$ is the number of grid cells [G]. Advection is also $O(N)$ [G].
- **Memory Complexity:** $O(N)$ for storing velocity and density fields [G].
- **Measured Performance:** Depends heavily on the solver backend for divergence and Poisson solves [G]. Real-time performance is achievable on GPU with optimized compute shaders [S1].
- **Strengths:** Physically plausible results; modular structure allows swapping components (e.g., different advection schemes) [G].
- **Limitations:** Computationally expensive for high-resolution grids due to the Poisson solve [G]. Stability constraints limit time step size [G].
- **When to use:** When physical accuracy is required for smoke, water, or gases [G].

## Background
The general update loop structure follows the sequential application of physical operators: forcing, transport, and relaxation [G]. The modular function calls (`GenerateSmoke`, `VelocityStep`, `DensityStep`) are observed in practical implementations [S2, unofficial]. The integration of particle systems for hybrid rendering is discussed in [S1]. The shallow water approximation for water animation was introduced by Kass and Miller (1990) [S3, unofficial]. Volcanic cloud modeling using coupled map lattices and separate mass evolution was proposed by Mizuno et al. [S4]. Marker particle surface tracking is described in [S5, unofficial].

## Sources
[S1] Part4 Chapter16 Fluid Simulation Demo, https://github.com/Razria93/Graphics_Study_Archive/issues/33, fetched 2026-10-26
[S2] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)
[S3] PDF Volume Rendering Methods for Computational Fluid Dynamics Visualization, https://www.researchgate.net/profile/David-Ebert-4/publication/220943451_Volume_Rendering_Methods_for_Computational_Fluid_Dynamics_Visualization/links/00b7d51a73e2892e23000000/Volume-Rendering-Methods-for-Computational-Fluid-Dynamics-Visualization.pdf, fetched 2026-10-27 (unofficial)
[S4] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S5] Efficient computation and rendering of smoke animation, http://hdl.handle.net/2346/16985, fetched 2026-10-26 (unofficial)
