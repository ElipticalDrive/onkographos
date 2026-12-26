# Lennard-James Potential Cloud Simulation
Also called: Elhaddad Clouds
## Overview
Simulates clouds using particles by approximating the force between these particles based on the Lennard-James potential [S1]. It builds on [Particle-Based Simulation](17618-particle-based-simulation.md) and differs from [Position Based Fluids](1765-position-based-fluids.md) and [Massless Particle System](3970-massless-particle-system.md) by relying on a specific inter-particle potential function rather than constraint-based or massless dynamics [S1].
## How it works
**Inputs and Outputs:**
*   **Input:** A set of cloud particles [S1].
*   **Output:** Updated particle states for the next simulation frame [S1].
**Data Structures:**
*   **Particle:** Contains position, velocity, and potentially scalar fields (e.g., temperature) [S1].
**Method:**
1.  **Force Approximation:** Compute the force between particles by approximating it based on the Lennard-James potential [S1].
2.  **Simulation Step:** Update particle states based on the computed forces [S1].
**Parameters:**
*   Lennard-James potential parameters (e.g., well depth, equilibrium distance): Not given in the sources.
**Edge Cases and Pitfalls:**
*   Not given in the sources.
## Subtopics

### GPU Particle-Based Cloud Simulation (Barbosa)
A particle-based cloud simulation executed on the GPU using position-based dynamics for particle physics [S1]. It sets itself apart from CPU-based or constraint-only siblings by employing adaptive particles that merge or split to manage detail, and by smoothing scalar fields like temperature between neighbors [S1]. Choose this variant when GPU acceleration and dynamic detail resolution are required [S1]. See [GPU Particle-Based Cloud Simulation](gpu-particle-based-cloud-simulation.md).

## Operating characteristics
**Time and Memory Complexity:** Not given in the sources.
**Measured Performance:** Not given in the sources.
**Scaling:** Not given in the sources.
**Strengths and Limitations:** Not given in the sources.
**When to Use:** Not given in the sources.
**When Not to Use:** Not given in the sources.
## Background
Originated from Elhaddad et al. [S1]. The method simulates clouds using particles by approximating the force between these particles based on the Lennard-James potential [S1]. It is part of the broader family of particle-based cloud simulations, which also includes position-based dynamics approaches like Barbosa et al. [S1].
## Sources
[S1] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
