# Physical Cloud Model (Cumulus Convection)
Also called: Cumulus convection simulation, Numerical cloud model

## Overview
The Physical Cloud Model (Cumulus Convection) simulates the dynamic evolution of cumulus clouds by solving simplified atmospheric physics equations on a 3D grid [S1, unofficial]. It solves the problem of generating realistic, time-evolving cloud shapes and densities by coupling fluid advection with thermodynamic phase transitions, distinguishing itself from static procedural noise methods by explicitly modeling buoyancy, condensation, and evaporation [S1, unofficial]. Unlike full-scale Computational Fluid Dynamics (CFD) which resolves all turbulent scales, this model uses a coarse grid with parameterized friction and ignores Coriolis effects to maintain computational efficiency for animation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Initial atmospheric state (velocity, potential temperature, and total water mixing ratio fields), boundary conditions, and physical constants ($L_v, c_p, t_s, A, \alpha$) [S1, unofficial].
*   **Output:** A 3D grid of liquid water mixing ratio ($q_l$) at each time step, interpreted as optical density for rendering [S1, unofficial].

**Data Structures:**
*   **Grid:** A 3D structured grid storing scalar and vector fields [S1, unofficial].
*   **Fields per cell:** Velocity vector $\mathbf{V} = (u, v, w)$, potential temperature $\theta$, total water mixing ratio $q$, and liquid water mixing ratio $q_l$ [S1, unofficial].

**Numbered Steps:**
1.  **Initialize:** Set the atmosphere to a convectively unstable state with high relative humidity. Apply a constant heat source $Q$ at the base of the model to represent solar heating [S1, unofficial].
2.  **Advect:** Update velocity, potential temperature, and total water mixing ratio fields using their respective transport equations [S1, unofficial].
3.  **Compute Forces:** Calculate friction $\mathbf{F} = \mathbf{V}/t_s$ and apply buoyancy proportional to $\theta$ to compute acceleration [S1, unofficial].
4.  **Update Velocity:** Integrate acceleration to obtain the new velocity field [S1, unofficial].
5.  **Phase Transition:** Calculate saturation mixing ratio $q_s$ from altitude. Determine liquid water mixing ratio $q_l = \max(q - q_s, 0)$ [S1, unofficial]. Evaporation occurs until air is saturated or all liquid water is evaporated; condensation occurs when air is supersaturated [S1, unofficial].
6.  **Update Thermodynamics:** Update potential temperature $\theta$ using advection, external heating $Q$, and latent heat release from phase changes [S1, unofficial].
7.  **Output:** The resulting $q_l$ field represents the cloud's optical density. Render using a diffuse rendering algorithm [S1, unofficial].

**Formulas and Definitions:**
*   **Saturation Mixing Ratio:** The maximum water vapor the air can hold at altitude $z$:
    $$ q_s = A \exp(-\alpha z) $$
    where $A$ and $\alpha$ are exponential scaling constants determined by boundary conditions [S1, unofficial].
*   **Liquid Water Mixing Ratio:** The amount of condensed water, calculated as the excess of total water over saturation:
    $$ q_l = \max(q - q_s, 0) $$
    [S1, unofficial].
*   **Friction Force:** An exponential decay of wind velocity over time:
    $$ \mathbf{F} = \frac{\mathbf{V}}{t_s} $$
    where $t_s$ is the friction timescale [S1, unofficial].
*   **Momentum & Acceleration:** Acceleration is determined from airflow momentum, friction, and buoyancy:
    $$ \frac{\partial u}{\partial t} = -\mathbf{V} \cdot \nabla u - F_x, \quad \frac{\partial v}{\partial t} = -\mathbf{V} \cdot \nabla v - F_y, \quad \frac{\partial w}{\partial t} = -\mathbf{V} \cdot \nabla w - F_z + \theta $$
    where buoyancy is proportional to potential temperature $\theta$ [S1, unofficial].
*   **Continuity:** Air density is assumed constant, constraining motion to:
    $$ \nabla \cdot \mathbf{V} = 0 $$
    [S1, unofficial].
*   **Water Transport:** Total water mixing ratio changes only by advection:
    $$ \frac{\partial q}{\partial t} = -\mathbf{V} \cdot \nabla q $$
    [S1, unofficial].
*   **Potential Temperature:** Changes due to advection, external heat source $Q$, and latent heat release from condensation:
    $$ \frac{\partial \theta}{\partial t} = -\mathbf{V} \cdot \nabla \theta + \frac{L_v}{c_p} \frac{\partial q_l}{\partial t} + \frac{Q}{c_p} $$
    where $L_v$ is the latent heat of vaporization and $c_p$ is the specific heat of air at constant pressure [S1, unofficial].

**Parameters:**
*   $L_v$: Latent heat of vaporization of water [S1, unofficial].
*   $c_p$: Specific heat of air at constant pressure [S1, unofficial].
*   $t_s$: Friction timescale [S1, unofficial].
*   Boundary Conditions: $q_0 = 0.02$ at the bottom level, $q_0 = 0.002$ at the top level [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Coriolis Ignored:** The model ignores Coriolis effects due to computational efficiency, limiting its validity to small-scale or short-duration simulations [S1, unofficial].
*   **Density Assumption:** Air density is assumed constant over the scale of the model, which simplifies the continuity equation to $\nabla \cdot \mathbf{V} = 0$ but may introduce errors in large vertical extents [S1, unofficial].

## Subtopics

### [Cloud Physics: Temperature and Buoyancy](19845-cloud-physics-temperature-and-buoyancy.md)
This method computes the buoyant force per unit mass acting on an air parcel by comparing its virtual potential temperature to that of the surrounding atmosphere. It determines whether the parcel will accelerate upward or downward based on thermodynamic differences, setting it apart from sibling methods that handle fluid advection or saturation phase transitions, such as [Cloud Physics: Humidity and Saturation](19846-cloud-physics-humidity-and-saturation.md) and [Hybrid Physics-Driven Procedural Model](19848-hybrid-physics-driven-procedural-model.md).

### [Cloud Physics: Humidity and Saturation](19846-cloud-physics-humidity-and-saturation.md)
This method computes the saturation state of water vapor in an air parcel to determine condensation and evaporation thresholds. It solves the problem of identifying when water vapor transitions into liquid water, which is a prerequisite for cloud formation and precipitation in physical cloud models. It differs from [Cloud Physics: Temperature and Buoyancy](19845-cloud-physics-temperature-and-buoyancy.md) by focusing on mass concentration ratios rather than thermal energy and vertical forces, and from [Hybrid Physics-Driven Procedural Model](19848-hybrid-physics-driven-procedural-model.md) by providing the fundamental physical constraints rather than procedural noise generation [G].

### [Hybrid Physics-Driven Procedural Model](19848-hybrid-physics-driven-procedural-model.md)
The Hybrid Physics-Driven Procedural Model is a real-time method for simulating and rendering cumulus clouds on a landscape scale by combining macro-level Lagrangian physics with micro-level procedural rendering. It solves the problem of generating physically plausible, animated cloud shapes and movement efficiently by representing the atmosphere implicitly and computing physics on a few large "macro parcels" rather than individual fluid elements. Unlike pure procedural noise methods, it explicitly models buoyancy, condensation, and parcel interactions; unlike full fluid dynamics, it remains computationally inexpensive enough for real-time frame rates by decoupling the physics solver from the high-resolution renderer.

### Coupled Map Lattice Cloud Simulation
A method using Coupled Map Lattice (CML), an extension of cellular automata, to model cloud types based on atmospheric fluid dynamics [S2]. It uses a 3D grid where all variables are stored in grid cells and implemented through grid-based operations [S2]. For generating certain types of clouds, Bénard convection is additionally employed [S2]. The technique can be improved by the direct inclusion of heat equations (heat advection) and phase transition in the grid solver [S2]. It accounts for numerical dissipation by adding vorticity confinement, generated as a function of the velocity field [S2]. The user specifies the type of cloud desired, initial conditions, boundary conditions, grid resolution, and other variables [S2].

## Operating characteristics
*   **Complexity:** Linear with respect to the number of grid cells $N$ per time step, $O(N)$, assuming fixed grid resolution [S1, unofficial][S2].
*   **Performance:** Efficient enough for real-time or near-real-time animation due to the coarse grid and simplified physics (ignoring Coriolis, constant density) [S1, unofficial].
*   **Strengths:** Produces realistic, time-evolving cloud behavior automatically; physically plausible interactions between heat, moisture, and motion [S1, unofficial].
*   **Limitations:** Lacks small-scale turbulent detail without additional noise or vorticity confinement; accuracy limited by coarse grid resolution and simplified thermodynamics [S1, unofficial][S2].
*   **Use Case:** Best for cinematic or real-time rendering of cumulus clouds where physical plausibility is desired over strict meteorological accuracy [S1, unofficial].

## Background
The model originates from early computer graphics research into volume rendering and atmospheric simulation [S1, unofficial]. It was notably described in the context of ray tracing for volume densities, where the output of the physical simulation (liquid water mixing ratio) was directly mapped to optical density for rendering [S1, unofficial]. The approach leverages the fact that cumulus clouds are driven by convective instability, allowing a simplified set of equations to capture their dynamic shape evolution [S1, unofficial].

## Sources
[S1] Ray Tracing for Volume Densities, https://www.scribd.com/document/746685923/ray-tracking-volume-densities, fetched 2026-10-25 (unofficial)
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
