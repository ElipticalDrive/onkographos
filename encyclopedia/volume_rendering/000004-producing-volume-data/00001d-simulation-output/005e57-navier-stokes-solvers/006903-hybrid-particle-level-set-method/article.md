# Hybrid Particle-Level Set Method

Also called: Foster and Fedkiw Liquid Animation, Particle Level Set Method, Thickened front tracking

## Overview
The Hybrid Particle-Level Set Method is a liquid animation technique that combines massless marker particles with a dynamic level set function to track the liquid surface, addressing the mass dissipation issues inherent in semi-Lagrangian solvers like Stam’s method [S1, unofficial]. It distinguishes itself from pure level set or pure particle methods by using symmetrical particles on both the liquid and atmosphere sides to explicitly model the interface, providing high detail and control while maintaining volume conservation [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A rectangular voxel grid with side length $\Delta \tau$, initial velocity field $\mathbf{u}$, pressure field $p$, and initial particle positions [S1, unofficial].
*   **Output:** Updated velocity field $\mathbf{u}$, pressure field $p$, level set function $\phi$, and particle positions [S1, unofficial].

**Data Structures:**
*   **Grid:** Rectangular voxel grid. Each cell has a pressure variable at its center and a velocity variable on each shared side. Cells are labeled `empty` (available for liquid) or `full` (impermeable object) [S1, unofficial].
*   **Level Set:** A scalar field $\phi$ defined on the grid, where $\phi < 0$ inside the liquid, $\phi > 0$ outside, and $\phi = 0$ at the interface [S1, unofficial].
*   **Particles:** Massless marker particles divided into liquid and atmosphere sets, with symmetrical particles added on the opposite side of the liquid to explicitly model the atmosphere [S1, unofficial].

**Steps:**

1.  **Grid Setup:** Initialize the grid with side length $\Delta \tau$. Assign pressure to cell centers and velocity to cell faces. Label cells as `empty` or `full` [S1, unofficial].
2.  **Surface Tracking (Particles):** Move massless marker particles by convection using the current velocity field to track surface movement [S1, unofficial].
3.  **Surface Smoothing (Particles):** Generate an isocontour from the top part of all surface particles. Smooth this isocontour by setting values outside the liquid to positive and inside to negative. Simplify values to approach zero. Apply a special smoothing equation to yield a better surface representation, reducing awkward folds or kinks [S1, unofficial].
4.  **Surface Tracking (Level Set):** Maintain a dynamic level set $\phi$ to represent the surface. This provides a smooth, realistic surface but is prone to volume loss near detailed features due to convection changes [S1, unofficial].
5.  **Hybrid Combination:** Combine particles and level set. Use the level set to influence particle number and density: delete particles that do not affect the surface, and add particles if there are too few [S1, unofficial].
6.  **Conditional Update:** Determine if the surface is calm or turbulent. If calm, use the level set and ignore particles. If turbulent, allow particles to influence and update the local values of the isocontour/level set [S1, unofficial].
7.  **Symmetrical Particles (Atmosphere Modeling):** Add symmetrical particles on the opposite side of the liquid to explicitly model the atmosphere. Extrapolate the velocity field across the liquid's surface into the atmosphere. Use the extrapolated atmospheric velocity to control particles near the surface on the dry side of the liquid [S1, unofficial].
8.  **Solid Object Interaction:** Move liquid particles to be outside solid objects. Change liquid velocity to flow in the direction of the object's surface normal to prevent flow into the object. This pushes liquid out of the way while maintaining a realistic free-flowing effect [S1, unofficial].
9.  **Control Flow:** Use a "fake" object to influence surrounding liquid. Adjust the surface of the liquid as if a moving object were present to change and control the velocity of the liquid [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def hybrid_particle_level_set_step(grid, velocity, pressure, particles, dt):
    # 1. Grid Setup: Initialized with side length Δτ, pressure at centers, velocity on faces, cells labeled empty/full [S1, unofficial].

    # 2. Surface Tracking (Particles): Advect massless marker particles by convection
    for p in particles:
        p.position += interpolate_velocity(grid, p.position) * dt

    # 3. Surface Smoothing (Particles): Generate isocontour from top part of particles, smooth it
    isocontour = compute_isocontour(particles)
    isocontour = smooth_isocontour(isocontour) # Sets outside positive, inside negative, simplifies to zero, applies smoothing equation [S1, unofficial]

    # 4. Surface Tracking (Level Set): Maintain dynamic level set φ
    phi = phi - dt * dot(velocity, gradient(phi)) # [G] Standard semi-Lagrangian advection
    phi = reinitialize_level_set(phi) # [G] Standard reinitialization to signed distance

    # 5. Hybrid Combination: Level set influences particle number/density
    for p in particles:
        if abs(phi[p.grid_index]) > threshold:
            particles.remove(p)
        if particle_count_near_surface(phi) < threshold:
            particles.append(create_particle())

    # 6. Conditional Update: Calm vs Turbulent
    if compute_velocity_variance(particles, velocity) > threshold:
        phi = phi + particle_density_contribution(particles) # [S1, unofficial] Turbulent: particles influence local values
    # Else: calm, use level set and ignore particles [S1, unofficial]

    # 7. Symmetrical Particles & Velocity Extrapolation
    velocity_extrapolated = extrapolate_into_dry_cells(velocity, phi) # [G] Standard extrapolation
    for p in particles:
        if p.type == "atmosphere":
            p.position += interpolate_velocity(grid, p.position) * dt

    # 8. Solid Object Interaction
    for p in particles:
        if grid.is_full(p.position):
            p.position = reflect_across_boundary(p.position)
            normal = -normalize(gradient(phi))
            velocity_at_grid(p.grid_index) = velocity_at_grid(p.grid_index) - dot(velocity_at_grid(p.grid_index), normal) * normal

    # 9. Control Flow: Fake object influence
    apply_moving_boundary_conditions(grid, velocity, particles) # [G] Standard boundary application

    # Navier-Stokes Solve (Standard Steps from Parent)
    velocity = semi_lagrangian_advect(velocity, dt)
    velocity = solve_diffusion_system(velocity, dt)
    pressure, velocity = solve_poisson_and_correct(velocity, pressure, dt)

    return velocity, pressure, particles, phi

# Helper definitions (standard operations or comments where sources lack detail)
def interpolate_velocity(grid, pos): return trilinear_interpolation(grid.velocity, pos)
def compute_isocontour(particles): return marching_cubes(particles) # [G] Standard isocontour generation
def smooth_isocontour(isocontour): return apply_smoothing_equation(isocontour) # [S1, unofficial] Special smoothing equation not detailed in sources
def reinitialize_level_set(phi): return solve_poisson(phi) # [G] Standard reinitialization
def particle_count_near_surface(phi): return count_cells_in_range(phi, -threshold, threshold)
def create_particle(): return Particle() # [G] Standard particle instantiation
def compute_velocity_variance(particles, velocity): return compute_statistical_variance(particles, velocity) # [G] Standard turbulence metric
def particle_density_contribution(particles): return compute_particle_density_field(particles) # [S1, unofficial]
def extrapolate_into_dry_cells(velocity, phi): return extrapolate_across_interface(velocity, phi) # [G] Standard extrapolation
def reflect_across_boundary(pos): return project_to_surface_and_offset(pos) # [G] Standard projection
def apply_moving_boundary_conditions(grid, velocity, particles): return apply_fake_object_velocity_constraints(velocity, particles) # [G] Standard boundary application
def semi_lagrangian_advect(velocity, dt): return trace_back_and_interpolate(velocity, dt) # [G] Standard advection
def solve_diffusion_system(velocity, dt): return solve_implicit_diffusion(velocity, dt) # [G] Standard diffusion
def solve_poisson_and_correct(velocity, pressure, dt): return solve_poisson_equation(velocity, dt) and correct_velocity(velocity, pressure, dt) # [G] Standard projection
```

**Parameters:**
*   $\Delta \tau$: Grid side length. Not given in the sources.
*   $dt$: Time step. Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Smoothness:** Particles alone make it difficult to produce a smooth liquid surface [S1, unofficial].
*   **Volume Loss:** Level sets suffer from volume loss near detailed surface features due to convection changes [S1, unofficial].
*   **Particle Density:** Isocontour methods require a large accumulation of particles near the isocontour for a smooth surface, and particles throughout the liquid even if they don't affect the surface [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides realistic, stable liquids; addresses mass dissipation of Stam's method; allows for high detail and control; explicitly models atmosphere interaction [S1, unofficial].
*   **Limitations:** Requires careful management of particle density; complex to implement due to hybrid nature; potential for volume loss if level set is not properly corrected [S1, unofficial].
*   **When to use:** When realistic liquid animation with volume conservation and detailed surface features is required [S1, unofficial].

## Background
The Hybrid Particle-Level Set Method was introduced by Foster and Fedkiw to address the downsides of previous liquid simulation methods, particularly the gradual mass dissipation associated with Stam’s Semi-Lagrangian method [S1, unofficial]. It builds on the advances of previous works to create a liquid animation that is both realistic and more stable [S1, unofficial]. The method was further developed by Fedkiw, Enright, and Marschner, who contributed to surface tracking and velocity extrapolation techniques [S1, unofficial]. It is widely used in computer graphics for physically based liquid simulation [S1, unofficial].

## Sources
[S1] Efficient computation and rendering of smoke animation, http://hdl.handle.net/2346/16985, fetched 2026-10-26 (unofficial)
