# Particle-Based Convective Cloud Simulation (Neyret)
Also called: Bubble Model
## Overview
Particle-Based Convective Cloud Simulation is an early physics-driven procedural method for simulating cumulus clouds by modeling air parcels as 2D particles, or "bubbles" [S1]. It solves the problem of generating realistic, animated cloud shapes and movement on a landscape scale by leveraging high-level physical variables such as buoyancy and condensation [S1]. Unlike later GPU-accelerated particle systems that use position-based dynamics or adaptive splitting/merging [S1], this method explicitly models mixing dynamics, inter-particle attraction, and attached vortices to enhance small-scale shape and movement features [S1].
## How it works
**Inputs and Outputs:**
*   **Inputs:** Simulation domain parameters; atmospheric profiles determining buoyancy and condensation thresholds [S1].
*   **Outputs:** Animated positions, sizes, and shapes of bubbles representing the cloud volume, suitable for volume ray casting in a shader [S1].

**Data Structures:**
Each bubble is characterized by its temperature, density, and velocity in the simulation domain [S1]. The bubbles also track position and undergo size/shape changes termed "blob warping" [S1].

**Numbered Steps:**
1.  **Initialization:** Create initial bubbles based on convective triggers [S1].
2.  **Buoyancy & Rise:** Bubbles rise up due to the buoyancy force [S1].
3.  **Condensation:** A bubble becomes visible upon condensation [S1].
4.  **Mixing Dynamics:** A bubble undergoes mixing dynamics with the surrounding atmosphere and its surrounding bubbles [S1].
5.  **Inter-particle Forces:** A bubble exerts an attractive force toward these neighbors [S1].
6.  **Vortex Application:** Vortices attached to the bubbles enhance small-scale shape and movement features on the clouds [S1].
7.  **Advection & Diffusion:** Blobs change in size and shape (blob warping) and are advected as a result of the diffusion process [S1].
8.  **Dynamic Creation/Destruction:** Bubbles can be dynamically created or destroyed with the cloud evolution [S1].
9.  **Rendering:** Generate the animated cloud cover through volume ray casting in the shader [S1].

**Formulas:**
*   **Buoyant Force:** The specific formula is not provided in the sources [S1].
*   **Blob Warping:** The change in size and shape is a result of the diffusion process and mixing dynamics [S1]. Exact warping functions are not detailed in the provided text [S1].

**Parameters:**
*   The method operates in 2D for the particle representation [S1].
*   Typical values for physical constants are not given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Precision:** Not given in the sources [S1].
*   **Boundaries:** Not given in the sources [S1].
*   **Degenerate Input:** Not given in the sources [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
SEARCH_RADIUS = 10.0

class Atmosphere:
    def __init__(self, temp, dew_point):
        self.temp = temp
        self.dew_point = dew_point
    def temp_at(self, pos): return self.temp
    def dew_point_at(self, pos): return self.dew_point

class Bubble:
    def __init__(self, x, y, vx, vy, temp, density, size):
        self.pos = (x, y)
        self.vel = (vx, vy)
        self.temp = temp
        self.density = density
        self.size = size
        self.visible = False

    def step(self, atm, neighbors, dt):
        # 1. Buoyancy: Bubbles rise due to buoyancy force [S1]
        # Formula not provided in sources [S1]
        # self.vel[1] += compute_buoyancy(self.temp, self.density, atm) * dt

        # 2. Condensation: Becomes visible upon condensation [S1]
        if self.temp < atm.dew_point_at(self.pos):
            self.visible = True

        # 3. Mixing Dynamics: Mix with atmosphere and neighbors [S1]
        # Standard mixing step [G]
        self.temp = (self.temp + atm.temp_at(self.pos)) * 0.5
        for n in neighbors:
            self.temp = (self.temp + n.temp) * 0.5
            self.density = (self.density + n.density) * 0.5

        # 4. Inter-particle Forces: Attractive force toward neighbors [S1]
        # Formula not provided in sources [S1]
        # self.vel[0] += compute_attraction(self.pos, neighbors) * dt

        # 5. Vortex Application: Enhance small-scale features [S1]
        # Implementation not provided in sources [S1]
        # self.vel[0] += compute_vortex(self.pos, neighbors) * dt

        # 6. Advection & Diffusion: Advect position, update size/shape [S1]
        self.pos = (self.pos[0] + self.vel[0] * dt, self.pos[1] + self.vel[1] * dt)
        # Blob warping: size/shape change due to diffusion/mixing [S1]
        # Formula not provided in sources [S1]
        # self.size *= compute_warping(self.temp, self.density, dt)

        # 7. Dynamic Creation/Destruction: Handled externally [S1]
        # if self.should_destroy(): return False
        return True

def simulate_clouds(bubbles, atm, dt):
    new_bubbles = []
    for b in bubbles:
        neighbors = []
        for n in bubbles:
            if n is b: continue
            dx = n.pos[0] - b.pos[0]
            dy = n.pos[1] - b.pos[1]
            if dx*dx + dy*dy < SEARCH_RADIUS**2:
                neighbors.append(n)
        if b.step(atm, neighbors, dt):
            new_bubbles.append(b)
    return new_bubbles
```
## Subtopics

### Sounding Data Based Cloud Simulation
Simulates real-time cumulus clouds based on data from SkewT/LogP diagrams, obtaining physical parameters from sounding data instead of determining them or setting initial conditions [S1]. The data provide the buoyant force to solve the equation of motion of the air parcels without solving differential equations [S1]. It ensures the evolution of parcels from birth to death through explicit steps, whereas other methods may handle this naturally as part of the simulation [S1].

## Operating characteristics
*   **Time and Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** Not given in the sources [S1].
*   **Scaling:** Not given in the sources [S1].
*   **Strengths and Limitations:** The method is one of the earliest to use high-level physics variables for convective cloud simulation [S1]. It enhances small-scale shape and movement features via vortices [S1]. It operates on 2D particles [S1].
*   **When to Use:** Not given in the sources [S1].
*   **When Not to Use:** Not given in the sources [S1].
## Background
Origin: This method is attributed to Neyret [S1]. It is one of the earliest works to obtain a simulation of convective clouds based on high-level physics variables, modeling parcels as 2D particles (bubbles) [S1].
## Sources
[S1] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
