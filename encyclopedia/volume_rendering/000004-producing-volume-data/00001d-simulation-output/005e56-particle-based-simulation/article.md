# Particle-Based Simulation
## Overview
Particle-Based Simulation represents volumetric phenomena by tracking discrete entities that carry physical properties, rather than solving field equations on a fixed grid [G]. It solves the problem of simulating complex, deformable, or discontinuous media where mesh-based approaches struggle with topology changes [G]. It differs from grid-based siblings like [Navier-Stokes Solvers](17619-navier-stokes-solvers.md) by being Lagrangian rather than Eulerian, and from procedural methods by relying on dynamic physical interactions or trajectory integration [G].

## Shared principles
The family shares a core mechanism of discretizing a continuous medium into $N$ particles, each defined by a state vector $S_i$ containing position $p_i$, velocity $v_i$, and potentially other attributes such as mass $m_i$ or temperature $T_i$ [G]. The simulation proceeds in discrete time steps $\Delta t$ [G].

1. **State Update**: The state of each particle is updated based on forces or velocity fields [G]. For dynamic particles, Newton's second law is applied: $m_i \frac{dv_i}{dt} = F_{ext} + F_{int}$, where $F_{ext}$ are external forces (gravity, wind) and $F_{int}$ are inter-particle forces (pressure, viscosity, surface tension) [G]. For massless tracers, the equation simplifies to $\frac{dx_p}{dt} = V(x_p, t)$, integrating through a pre-computed velocity field $V$ [G].
2. **Interaction/Neighborhood**: Dynamic methods require identifying neighbors within a smoothing radius $h$ (or $r$) to compute density, pressure, and forces [G]. This is typically done using spatial hashing or grid-based neighbor search to achieve $O(N)$ complexity [G].
3. **Volumetric Mapping**: To render, particle data must be mapped to a volume [G]. Common techniques include kernel density estimation (smearing particle mass into a grid using a kernel $W$), splatting (projecting particle proxies like spheres or tetrahedra), or marching cubes on the resulting density field [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simulate_particles(particles, dt, neighbor_search, force_model, boundary, render_map):
    for step in range(num_steps):
        # 1. Identify neighbors within smoothing radius h
        neighbors = neighbor_search(particles, h)
        
        # 2. Compute forces and update state
        for p in particles:
            F_ext = compute_external_forces(p, dt)
            F_int = compute_interparticle_forces(p, neighbors[p], dt)
            if p.mass > 0:
                p.velocity += (F_ext + F_int) / p.mass * dt
                p.position += p.velocity * dt
            else:
                p.position += velocity_field(p.position, dt) * dt
        
        # 3. Apply boundary constraints
        for p in particles:
            p.position = confine_to_boundary(p.position, boundary)
            
        # 4. Map to volume for rendering
        render_map.update(particles)
```

## Subtopics

### [Position Based Fluids](1765-position-based-fluids.md)
A Lagrangian method that enforces incompressibility by directly correcting particle positions based on density constraints, rather than solving pressure forces iteratively. It is chosen for real-time fluid simulation where stability and incompressibility are critical. It differs from standard SPH by skipping the pressure force calculation step in favor of constraint projection.

### [Massless Particle System](3970-massless-particle-system.md)
Visualizes flow fields by tracking tracer particles that move through a simulation domain influenced by an underlying velocity field. It is chosen for visualizing existing simulation data (e.g., from CFD) rather than generating the fluid dynamics itself. It differs from dynamic particle methods by ignoring particle inertia and drag, assuming the particle instantly matches the local fluid velocity.

### [Lennard-James Potential Cloud Simulation](19871-lennard-james-potential-cloud-simulation.md)
Simulates clouds using particles by approximating the force between them based on the Lennard-Jones potential. It is chosen for modeling cohesive or repulsive interactions in particulate clouds. It differs from PBF and Massless systems by relying on a specific inter-particle potential function rather than constraint-based or massless dynamics.

### Particle Simulation for Fire Dynamics
A simulation driving the control points of the deformation curve, accounting for wind, high-energy dispersion, and thermal buoyancy [S1]. The velocity $\vec{v}$ of a fire particle is updated based on: $\vec{w}(x,t)$: Wind velocity as a function of position and time [S1]; $\vec{d}(T)$: Velocity attributed to high-energy dispersion as a function of temperature [S1]; $\vec{c}(T, \text{age})$: Velocity attributed to thermal buoyancy as a function of temperature and particle age [S1]. The thermal expansion coefficient is $\beta = 1/T$, where $T$ is the fire temperature, and $T_0$ is the ambient temperature (usually ~300K) [S1]. The buoyancy term involves $-\beta \cdot g \cdot (T_0 - T) \cdot \text{age}^2$ [S1].

### Particle Simulation for Animation
A simple particle simulation used to demonstrate rendering in motion, where particles accelerate towards target positions [S2, unofficial]. Each particle is assigned a target position within a cube [S2, unofficial]. Particles accelerate towards their targets over time, and velocities are damped by viscosity [S2, unofficial].

## Background
Particle-based methods originated in astrophysics for simulating star formation [G]. In computer graphics, they were adapted for fluids and smoke in the 1990s and 2000s [G]. Not given in the sources.

## Sources
[S1] Real-time procedural volumetric fire, https://doi.org/10.1145/1230100.1230131, fetched 2026-11-05
[S2] PDF Volumetric Rendering of Particle, https://jysandy.github.io/Sandilya-Jandhyala-Dissertation.pdf, fetched 2026-10-29 (unofficial)
