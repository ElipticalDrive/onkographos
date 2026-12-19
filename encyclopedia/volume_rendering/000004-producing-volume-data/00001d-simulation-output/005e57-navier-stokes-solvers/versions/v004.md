# Navier-Stokes Solvers
## Overview
Navier-Stokes Solvers generate volumetric fluid data by numerically integrating the conservation laws of mass and momentum for incompressible fluids on a discrete spatial domain [G]. This family solves the problem of simulating physically plausible motion for gases and liquids, providing the velocity and scalar fields required for volume rendering [G]. It is distinguished from particle-based methods by its Eulerian grid-based approach, which ensures mass conservation and smooth field continuity, and from procedural methods by its reliance on physical differential equations rather than noise functions [G].
## Shared principles
All methods in this family discretize the incompressible Navier-Stokes equations on a structured 3D grid, typically using staggered or collocated layouts [G]. The core mechanism advances the velocity field $\mathbf{u}$ and scalar fields (e.g., density, temperature) over a time step $dt$ through three sequential operations [G].
1. **Velocity Advection**: Transporting the velocity field by itself using the convective term $(\mathbf{u} \cdot \nabla) \mathbf{u}$, often via semi-Lagrangian tracing [G].
2. **Diffusion**: Solving a linear system for viscous forces $\nu \nabla^2 \mathbf{u}$ and thermal diffusion, where $\nu$ is the kinematic viscosity [G].
3. **Pressure Projection**: Solving a Poisson equation $\nabla^2 p = \frac{\rho}{dt} \nabla \cdot \mathbf{u}^{\text{tentative}}$ to enforce the divergence-free constraint $\nabla \cdot \mathbf{u} = 0$, then correcting the velocity via $\mathbf{u}^{\text{new}} = \mathbf{u}^{\text{tentative}} - \frac{dt}{\rho} \nabla p$ [G].
These steps are applied per time step to maintain numerical stability and physical plausibility [G].
## Subtopics

### [Navier-Stokes Solver Components](13501-navier-stokes-solver-components.md)
Comprises modular subroutines for grid-based incompressible fluid simulation, handling source injection, scalar advection, and loop orchestration [G]. It differs from [Grid-Based Simulation](13502-grid-based-simulation.md) by focusing on algorithmic primitives rather than the broader rendering pipeline, and from [Navier-Stokes Fire Simulation](14659-navier-stokes-fire-simulation.md) by excluding combustion reaction logic [G]. Choose it when decomposing simulation state management into reusable, testable components is required.

### [Grid-Based Simulation](13502-grid-based-simulation.md)
Solves the incompressible Navier-Stokes equations on a structured 3D grid to produce volumetric fluid data for rendering [G]. It models continuous fields like velocity, pressure, and temperature, contrasting with Lagrangian particle methods [G]. Choose it for general-purpose fluid and gas simulation where field continuity and mass conservation are prioritized.

### [Navier-Stokes Fire Simulation](14659-navier-stokes-fire-simulation.md)
Models fire as a hot, turbulent gas by solving the physical laws of fluid dynamics to generate time-varying volumetric data. It differs from procedural or particle-based siblings by deriving motion from conservation of momentum and mass rather than noise functions or ad-hoc particle rules, providing physically accurate convection and buoyancy. Choose it when simulating buoyant, thermally driven phenomena like smoke or fire.

### [Hybrid Particle-Level Set Method](20293-hybrid-particle-level-set-method.md)
A liquid animation technique combining massless marker particles with a dynamic level set function to track the liquid surface. It distinguishes itself from pure level set or pure particle methods by using symmetrical particles on both the liquid and atmosphere sides to explicitly model the interface, providing high detail and control while maintaining volume conservation. Choose it for liquid simulations requiring precise surface tracking and volume preservation.

### GPU-based Semi-Lagrangian Cloud Simulation
#### definition
- An interactive cloud simulation implemented on NVIDIA programmable graphics hardware using a 3D grid-based solver [S1].
#### step
- Incorporate cloud physics and vorticity confinement into the semi-Lagrangian solver [S1].
#### layout
- 3D grid-based simulation is structured as layers of 2D textures for easy computation on the GPU [S1].

## Background
Grid-based methods were long the only choice for simulating micro-level cloud physics [S1]. Overby et al. proposed a grid-based solver for interactive cloud simulation [S1]. Harris et al. implemented an interactive cloud simulation on NVIDIA programmable graphics hardware, structuring the 3D grid-based simulation as layers of 2D textures [S1]. Miyazaki et al. used coupled map lattice (CML) to model various types of clouds based on atmospheric fluid dynamics, using a 3D grid and traditional Navier–Stokes equations [S1].
## Sources
[S1] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
