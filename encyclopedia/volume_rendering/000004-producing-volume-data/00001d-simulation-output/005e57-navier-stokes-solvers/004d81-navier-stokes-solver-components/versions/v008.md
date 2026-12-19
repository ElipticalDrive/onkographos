# Navier-Stokes Solver Components
## Overview
This family comprises the modular subroutines that constitute a grid-based incompressible fluid simulation, specifically handling source injection, scalar advection, and the orchestration of the simulation update loop [G]. It solves the problem of decomposing the monolithic Navier-Stokes integration into reusable, testable components that manage state changes (density, velocity, temperature) on a structured 3D grid [G]. It differs from [Grid-Based Simulation](13502-grid-based-simulation.md) by focusing on the specific algorithmic primitives (injection, advection, loop control) rather than the broader rendering pipeline, and from [Navier-Stokes Fire Simulation](14659-navier-stokes-fire-simulation.md) by excluding the specific reaction coordinate logic required for combustion, instead providing the general transport mechanisms upon which such specialized effects are built [G].
## Shared principles
All methods in this family operate on a structured 3D grid where fields (velocity $\mathbf{u}$, density $\rho$, temperature $T$, etc.) are discretized [G]. The core mechanism relies on the sequential application of physical operators: forcing (injection), transport (advection), and relaxation (diffusion/projection) [G]. The state is advanced in time steps $dt$ [G]. Velocity fields are typically stored in staggered or collocated layouts, while scalar fields are advected using the same numerical routines (e.g., MacCormack or semi-Lagrangian) to ensure consistency with the velocity field [G]. The family assumes the existence of a solver backend that can perform divergence, gradient, and Poisson solves [G].
## Subtopics

### [Smoke Source Injection](2494-smoke-source-injection.md)
Smoke Source Injection initializes a volumetric smoke source at a fixed grid location with random density and constant X-velocity, or injects density and velocity at a transform's world position during a simulation step. It differs from [Smoke Advection](4639-smoke-advection.md) by directly modifying field values rather than transporting them, and from the [General Fluid Simulation Update Loop](13472-general-fluid-simulation-update-loop.md) by acting as a forcing term setter rather than a time-integration step [G].

### [Smoke Advection](4639-smoke-advection.md)
Smoke advection tracks scalar fields (such as density, temperature, or color) that are transported by the fluid velocity field to visualize smoke and other volumetric effects. It solves the problem that a raw velocity field lacks visual substance, by advecting these scalars using the same numerical routine used for velocity. Unlike [MacCormack Advection Scheme](4952-maccormack-advection-scheme.md), which focuses on the general numerical stability and sharpness of the advection operator, smoke advection specifically applies this operator to auxiliary scalar fields for rendering purposes. It builds on [Navier-Stokes Solver Components](13501-navier-stokes-solver-components.md) by extending the state vector beyond velocity to include advected quantities [G].

### [General Fluid Simulation Update Loop](13472-general-fluid-simulation-update-loop.md)
The General Fluid Simulation Update Loop is the primary per-frame mechanism that advances a fluid simulation state by injecting sources, updating the velocity field, and advecting scalar fields (such as density or temperature). It solves the problem of temporal integration for incompressible Navier-Stokes equations on a structured grid, ensuring physical plausibility and numerical stability [G]. Unlike sibling methods that focus on specific components like source injection [2494-smoke-source-injection.md] or advection alone [4639-smoke-advection.md], this loop orchestrates the complete sequence of operations required to maintain a coherent simulation state.

### Buoyant Force for Smoke
**Definition**: Adding a buoyant force to the velocity field based on temperature differences to make hot smoke rise and cool smoke fall [S1, unofficial].
**Step**: Add the buoyant force to the velocity field immediately following velocity advection [S1, unofficial].
**Formula**: The buoyant force is calculated as:
$$ \mathbf{f}_{buoyancy} = \frac{Pmg}{R} \left( \frac{1}{T_0} - \frac{1}{T} \right) \mathbf{z} $$
where $P$ is pressure, $m$ is molar mass, $g$ is gravity, $R$ is the universal gas constant, $T_0$ is ambient temperature, $T$ is advected temperature, and $\mathbf{z}$ is the normalized upward vector [S1, unofficial].
**Parameter**: Physical constants $P, m, g, R$ can be treated as a single value and tweaked for visual appearance [S1, unofficial].

### Reduced Navier-Stokes Wind Field Simulation
**Definition**: A physics-based framework for modeling gaseous flow (wind field) that incorporates only physical elements corresponding to interesting visual effects, not scientific accuracy [S2, unofficial]. It represents a volume of gas as a combination of a scalar temperature field, a scalar pressure field, and a vector velocity field [S2, unofficial].
**Step**: Model rotational, buoyant, and convective components of gaseous motion by coupling a reduced form of the Navier-Stokes equations with an equation for turbulent mixing due to temperature differences in a gas [S2, unofficial].
**Formula**:
$$ \frac{\partial \mathbf{u}}{\partial t} = \nu \nabla^2 \mathbf{u} - (\mathbf{u} \cdot \nabla) \mathbf{u} - \nabla p $$
where $\mathbf{u}$ is a four-dimensional vector (three spatial dimensions and time), $x_p$ is the position of the particle, $\nu$ is the kinematic viscosity, $\nabla p$ is the pressure gradient, and $(\mathbf{u} \cdot \nabla) \mathbf{u}$ is convection [S2, unofficial]. Smaller viscosity leads to more rotation [S2, unofficial].

## Background
The decomposition of fluid simulation into source injection, advection, and update loops stems from the need for real-time performance in computer graphics [G]. The specific "smoke" components were popularized by techniques that decoupled the visual appearance (color/density) from the physical velocity field, allowing for artistic control over the simulation's look [S1, unofficial]. The reduced wind field simulation approach draws inspiration from production systems aiming for visual realism over scientific precision [S2, unofficial].
## Sources
[S1] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] Realistic Real-Time Rendering of Fire in a Production System, https://clas.iusb.edu/math-compsci/_prior-proposals/YVanzine_Proposal.pdf, fetched 2026-10-28 (unofficial)
