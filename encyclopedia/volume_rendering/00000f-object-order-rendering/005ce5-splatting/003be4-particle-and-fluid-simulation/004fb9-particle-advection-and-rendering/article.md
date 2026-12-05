# Particle Advection and Rendering
Also called: GPU-computed particle advection, Particle-based vector field visualization

## Overview
Particle Advection and Rendering visualizes movement in time-dependent vector fields by emitting discrete particles from user-defined probe volumes and advecting them through the data [S1, unofficial]. It differs from static streamline rendering by explicitly handling temporal evolution, replacing dead particles with new ones to maintain a consistent visual representation of unsteady flows [S1, unofficial].

## How it works
**Inputs:** A time-dependent vector field $\mathbf{V}(\mathbf{x}, t)$, probe volume definitions (position, size), and user-controllable parameters: particle size, color, lifetime, and emission amount [S1, unofficial].
**Outputs:** A rendered image showing flow movement via point primitives or lit billboards [S1, unofficial].

**Data Structures:**
*   **Particle:** A structure containing current position $\mathbf{p}$, velocity $\mathbf{v}$, age $a$, and maximum lifetime $L$ [G].
*   **Probe Volume:** A spatial region (e.g., box or sphere) from which particles are emitted [G].

**Steps:**
1.  **Emission:** For each frame, emit new particles from probe volumes [S1, unofficial]. The number of particles is controlled by the "amount" parameter [S1, unofficial]. Initial positions are sampled within the probe volume [G]. Initial velocities are set to the vector field value at the emission point [G].
2.  **Advection:** For each active particle, update its position based on the vector field [S1, unofficial]. The new position is calculated by integrating the velocity field over a time step [G]. This integration occurs during the particle's lifetime [S1, unofficial].
3.  **Lifecycle Management:** Increment the particle's age $a$ [G]. If $a > L$, the particle is removed and replaced by a new one emitted from a probe volume [S1, unofficial].
4.  **Rendering:** Two methods are implemented [S1, unofficial]. Point primitives render particles as simple points at their calculated positions [S1, unofficial]. Billboards use a geometry shader to create quads around the particle positions [S1, unofficial]. A sphere is calculated based on camera distance and position, and used to perform lighting calculations on the billboards [S1, unofficial].

**Formulas:**
Let $\mathbf{p}_i(t)$ be the position of particle $i$ at time $t$. The advection step updates the position as:
$$ \mathbf{p}_i(t + \Delta t) = \mathbf{p}_i(t) + \mathbf{V}(\mathbf{p}_i(t), t) \cdot \Delta t $$
where $\Delta t$ is the time step [G].

**Parameters:**
User-controllable parameters include particle size, color, lifetime, and emission amount [S1, unofficial]. Typical values are not given in the sources [S1, unofficial].

**Edge Cases:**
Precision limits, boundary handling, and degenerate input are not given in the sources [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_particle_advection(vector_field, probe_volumes, params):
    dt = params.get('dt', 0.01)  # Simulation time step [G]
    active_particles = []
    # 1. Emission
    for probe in probe_volumes:
        for _ in range(params['amount']):
            p = sample_position(probe)
            particle = {'pos': p, 'vel': vector_field(p, 0), 'age': 0.0, 'lifetime': params['lifetime']}
            active_particles.append(particle)
    # 2. Advection and 3. Lifecycle
    next_particles = []
    for particle in active_particles:
        particle['pos'] = particle['pos'] + particle['vel'] * dt
        particle['age'] += dt
        if particle['age'] < particle['lifetime']:
            next_particles.append(particle)
    # 4. Rendering
    for particle in next_particles:
        if params['render_mode'] == 'points':
            # Rasterize point primitive at particle['pos'] with size and color [G]
            pass
        else:
            # Create quads around particle['pos'] using a geometry shader [S1, unofficial]
            # Calculate sphere based on camera distance and position for lighting [S1, unofficial]
            pass

def sample_position(probe):
    # Sample a point uniformly within the probe volume [G]
    return probe.get_random_point()
```

## Subtopics

### [Streamline/Pathline Lifecycle Management](19382-streamline-pathline-lifecycle-management.md)
Manages generation, integration, and removal of particles for time-dependent vector fields, balancing accuracy and visual density by limiting lifespans. It explicitly handles temporal evolution in unsteady flows, replacing dead particles with new ones to maintain consistent visual representation. Choose this when dynamic flow visualization is required over static line rendering.

## Operating characteristics
*   **Performance:** GPU-computed advection is used to improve the display of movement [S1, unofficial]. Performance metrics are not given in the sources [S1, unofficial].
*   **Scaling:** Particle count scales with emission amount and probe volume size [S1, unofficial].
*   **Strengths:** Provides intuitive visualization of time-dependent flow movement [S1, unofficial].
*   **Limitations:** Visual quality depends on particle density and lifetime parameters [S1, unofficial]. Long-term integration without lifecycle management leads to error accumulation [S1, unofficial]. Limitations are not given in the sources [S1, unofficial].
*   **Use Cases:** Interactive visualization of time-dependent flow data [S1, unofficial].

## Background
This method was described by Daniel Suttor in the context of interactive visual data analysis, using GPU-computed particles emitted from probe volumes to display movement in time-dependent data [S1, unofficial]. It is used for visualizing vector fields in scientific and engineering applications [S1, unofficial].

## Sources
[S1] Interactive Visual data analysis | Daniel Suttor, https://dasutt.github.io/stories/interactive-visual-data-analysis/, fetched 2026-10-28 (unofficial)
