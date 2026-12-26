# Particle Systems
Also called: Steam rendering via particles
## Overview
Particle systems model natural phenomena by generating thousands of discrete particles to simulate change over time, rather than displaying the entire volumetric dataset [S1, unofficial]. Unlike volume or surface generation techniques that render all data, this method represents objects as clouds of primitive particles occupying their volumes, allowing for the simulation of dynamic effects like advection and diffusion [S1, unofficial][S2, unofficial].
## How it works
**Inputs and Outputs:**
*   **Inputs:** User-defined particle characteristics (color, initial velocity, lifetime) [S1, unofficial].
*   **Outputs:** A sequence of rendered frames depicting the dynamic phenomenon [S1, unofficial].

**Data Structures:**
Each particle $i$ is defined by:
*   Position $\mathbf{p}_i$
*   Velocity $\mathbf{v}_i$
*   Optical properties (color $\mathbf{c}_i$) [S1, unofficial][S2, unofficial].
*   Lifetime $t_i$ [S1, unofficial].

**Steps:**
1.  **Initialization:** The user defines inherent characteristics of the particle, such as color, initial velocity, and lifetime [S1, unofficial].
2.  **Generation:** The algorithm uses these characteristics to generate thousands of particles [S1, unofficial].
3.  **Simulation:** Particle positions and properties are updated over time to simulate the change of natural phenomena [S1, unofficial]. For steam, this involves simulating advection and diffusion [S2, unofficial].
4.  **Rendering:** Each 3D model or phenomenon component is represented as a particle with its own position, velocity, and optical properties [S2, unofficial]. These particles are rendered to form the visual output [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def particle_system_simulation(initial_conditions, dt, max_steps):
    particles = []
    for _ in range(initial_conditions['count']):
        particles.append({
            'position': list(initial_conditions['initial_position']),
            'velocity': list(initial_conditions['initial_velocity']),
            'color': initial_conditions['color'],
            'lifetime': initial_conditions['lifetime'],
            'age': 0.0
        })
    for step in range(max_steps):
        for p in particles:
            # Update position using Euler integration [G]
            p['position'][0] += p['velocity'][0] * dt
            p['position'][1] += p['velocity'][1] * dt
            p['position'][2] += p['velocity'][2] * dt
            # Update age and handle lifetime
            p['age'] += dt
            if p['age'] > p['lifetime']:
                # Respawn particle at initial conditions
                p['position'] = list(initial_conditions['initial_position'])
                p['velocity'] = list(initial_conditions['initial_velocity'])
                p['age'] = 0.0
        # Rendering is application-specific per source [S1, unofficial]
        # render(particles)
```

**Edge Cases:**
*   **Precision:** Floating-point precision may affect particle accumulation over long lifetimes [G].
*   **Performance:** Rendering thousands of particles requires efficient culling and batching [G].

## Operating characteristics
*   **Time Complexity:** Linear with respect to the number of particles $N$ for simulation and rendering $O(N)$ [G].
*   **Memory Complexity:** Linear with respect to the number of particles $O(N)$ [G].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:** Efficient for simulating dynamic, transient phenomena like fire, smoke, and steam [S1, unofficial].
*   **Limitations:** The renderer is normally application specific [S1, unofficial].
*   **When to use:** When simulating natural phenomena like steam, fire, or terrain features where individual particle dynamics are important [S1, unofficial].
*   **When not to use:** When precise volumetric data representation is required for the entire dataset [S1, unofficial].

## Background
Particle systems were introduced as a technique to model pieces of natural phenomena by generating thousands of particles to simulate change over time [S1, unofficial]. Early applications include stochastic modeling for terrain by Fournier, Fussell, and Carpenter, and probabilistic algorithms for trees and grass by Reeves and Blau in *The Adventures of Andre and Wally B.* [S1, unofficial]. Reeves and Blau also used these techniques to model dynamic environments like fire in *Star Trek II* [S1, unofficial]. The method has been applied to volumetric RCS data rendering [S1, unofficial] and steam rendering via particle systems [S2, unofficial].

## Sources
[S1] DTIC ADA259586: Scientific Visualization of Volumetric Radar Cross Section Data, https://archive.org/details/DTIC_ADA259586, fetched 2026-10-26 (unofficial)
[S2] ChatGPT version of Ct Volume Rendering, https://www.flyriver.com/s/ct-volume-rendering, fetched 2026-10-29 (unofficial)
