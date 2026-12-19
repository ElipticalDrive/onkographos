# Particle Advection and Rendering
Also called: GPU-computed particle advection, Particle-based vector field visualization

## Overview
Particle Advection and Rendering visualizes movement in time-dependent vector fields by emitting discrete particles from user-defined probe volumes and advecting them through the data [S1, unofficial]. It renders particles as point primitives or lit billboards [S1, unofficial].

## How it works
**Inputs:** A time-dependent vector field, probe volume definitions, and user-controllable parameters: particle size, color, lifetime, and emission amount [S1, unofficial].
**Outputs:** A rendered image showing flow movement via point primitives or lit billboards [S1, unofficial].

**Data Structures:**
*   **Particle:** Stores current position, velocity, age, and maximum lifetime [G].
*   **Probe Volume:** A spatial region from which particles are emitted [G].

**Steps:**
1.  **Emission:** Emit new particles from probe volumes each frame [S1, unofficial]. The number of particles is controlled by the "amount" parameter [S1, unofficial]. Initial positions are sampled within the probe volume [G]. Initial velocities are set to the vector field value at the emission point [G].
2.  **Advection:** Update particle positions during their lifetime based on the vector field values [S1, unofficial]. Positions are integrated over a time step [G].
3.  **Lifecycle Management:** Increment particle age [G]. When age exceeds the maximum lifetime, the particle is removed and replaced by a new one emitted from a probe volume [G].
4.  **Rendering:** Two methods are implemented [S1, unofficial]. Point primitives render particles as simple points at their calculated positions [S1, unofficial]. Billboards use a geometry shader to create quads around the particle positions [S1, unofficial]. A sphere is calculated based on camera distance and position, and used to perform lighting calculations on the billboards [S1, unofficial].

**Formulas:**
Let $\mathbf{p}_i(t)$ be the position of particle $i$ at time $t$. The advection step updates the position as:
$$ \mathbf{p}_i(t + \Delta t) = \mathbf{p}_i(t) + \mathbf{V}(\mathbf{p}_i(t), t) \cdot \Delta t $$
where $\Delta t$ is the time step [G].

**Parameters:**
User-controllable parameters include particle size, color, lifetime, and emission amount [S1, unofficial]. Typical values are not given in the sources.

**Edge Cases:**
Not given in the sources.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_particle_advection(vector_field, probe_volumes, params):
    dt = params.get('dt', 0.01)
    active_particles = []
    # 1. Emission
    for probe in probe_volumes:
        for _ in range(params['amount']):
            p = sample_position(probe)
            active_particles.append({'pos': p, 'vel': vector_field(p, 0), 'age': 0.0, 'lifetime': params['lifetime']})
    # 2. Advection and 3. Lifecycle
    next_particles = []
    for p in active_particles:
        p['pos'] = p['pos'] + p['vel'] * dt
        p['age'] += dt
        if p['age'] < p['lifetime']:
            next_particles.append(p)
    # 4. Rendering
    for p in next_particles:
        if params['render_mode'] == 'points':
            rasterize_point(p['pos'], params['size'], params['color'])
        else:
            create_billboard_quad(p['pos'], params['size'])
            compute_lighting(p['pos'], camera_pos, camera_dist)

def sample_position(probe):
    return probe.get_random_point()

def rasterize_point(pos, size, color):
    # Rasterize point primitive at pos with size and color [G]
    pass

def create_billboard_quad(pos, size):
    # Create quads around pos using a geometry shader [S1, unofficial]
    pass

def compute_lighting(pos, cam_pos, cam_dist):
    # Calculate sphere based on camera distance and position for lighting [S1, unofficial]
    pass
```

## Subtopics

### [Streamline/Pathline Lifecycle Management](19382-streamline-pathline-lifecycle-management.md)
Manages generation, integration, and removal of particles for time-dependent vector fields, balancing accuracy and visual density by limiting lifespans. It explicitly handles temporal evolution in unsteady flows, replacing dead particles with new ones to maintain consistent visual representation. Choose this when dynamic flow visualization is required over static line rendering.

## Operating characteristics
*   **Performance:** GPU-computed advection is used to improve the display of movement [S1, unofficial]. Performance metrics are not given in the sources.
*   **Scaling:** Particle count scales with emission amount [S1, unofficial].
*   **Strengths:** Provides intuitive visualization of time-dependent flow movement [S1, unofficial].
*   **Limitations:** Not given in the sources.
*   **Use Cases:** Interactive visualization of time-dependent flow data [S1, unofficial].

## Background
This method was described in the context of interactive visual data analysis, using GPU-computed particles emitted from probe volumes to display movement in time-dependent data [S1, unofficial].

## Sources
[S1] Interactive Visual data analysis | Daniel Suttor, https://dasutt.github.io/stories/interactive-visual-data-analysis/, fetched 2026-10-28 (unofficial)
