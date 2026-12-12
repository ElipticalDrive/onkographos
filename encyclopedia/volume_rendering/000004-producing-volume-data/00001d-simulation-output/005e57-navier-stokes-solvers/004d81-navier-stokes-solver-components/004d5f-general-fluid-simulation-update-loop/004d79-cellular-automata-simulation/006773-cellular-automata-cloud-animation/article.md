# Cellular Automata Cloud Animation

Also called: Dobashi et al. CA method

## Overview
A method employing cellular automata for cloud growth and extinction using a 3D grid and Boolean transition rules [S1]. It differs from physics-based solvers by using discrete state transitions rather than differential equations, allowing for real-time performance through simple bit operations [S2, unofficial]. It builds on [Cellular Automata Simulation](13499-cellular-automata-simulation.md) [S1].

## How it works
**Inputs:**
- A 3D simulation grid [S1].
- A content-aware wind field incorporating mean flow and turbulence to advect clouds [S1].
- Ellipsoid parameters to control physical properties, shapes, and sizes [S1].

**Outputs:**
- Updated grid state at time $t+1$ [S1].
- Rendered cloud image via point sprites or volume rendering [S2, unofficial].

**Data Structures:**
The simulation space is a 3D grid. Each grid cell stores three physical variables, each being a Boolean state (0 or 1) [S1]:
1. `hum` (humidity): Indicates if the cell has sufficient moisture.
2. `cld` (cloud): Indicates if a cloud is present.
3. `act` (phase transition): Indicates if a phase transition (growth/extinction) is occurring.

**Algorithm:**
1. **Initialization:** Initialize the grid. Empty regions with extinguished clouds are reinitialized with new values to allow cloud regeneration [S1].
2. **Advection:** Apply the content-aware wind field to move cloud structures across the grid [S1].
3. **State Update:** For each cell, evolve the variables `hum`, `cld`, and `act` from time $t$ to $t+1$ using simple Boolean transition rules [S1]. These rules determine cloud growth, extinction, and movement based on neighbor states and environmental factors [S1].
4. **Shape Control:** Use ellipsoids to modulate the physical properties and constrain the shapes and sizes of the cloud formations [S1].
5. **Rendering:** Render the resulting cloud distribution. A common implementation renders a point sprite in each voxel containing a cloud, alpha-blending sprites that are slightly larger than the voxel to ensure smooth blending [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def update_cloud_grid(grid, wind_field, ellipsoids, t):
    """
    Evolve the cellular automata cloud simulation for one time step.
    grid: 3D list of shape (W, H, D), each cell is [hum, cld, act] (0 or 1)
    wind_field: 3D list of (vx, vy, vz)
    ellipsoids: list of dicts with center (cx, cy, cz) and radii (rx, ry, rz)
    t: current time step
    """
    W, H, D = len(grid), len(grid[0]), len(grid[0][0])
    next_grid = [[[0, 0, 0] for _ in range(D)] for _ in range(H)]

    for x in range(W):
        for y in range(H):
            for z in range(D):
                hum, cld, act = grid[x][y][z]
                
                # Get 3D neighbors with boundary checks
                neighbors = []
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            if dx == 0 and dy == 0 and dz == 0: continue
                            nx, ny, nz = x + dx, y + dy, z + dz
                            if 0 <= nx < W and 0 <= ny < H and 0 <= nz < D:
                                neighbors.append(grid[nx][ny][nz])

                # Apply Boolean transition rules [G]
                # Sources specify simple Boolean rules but do not list exact logic [S1]
                wind = wind_field[x][y][z]
                new_cld = 0
                for n in neighbors:
                    if n[1] == 1:
                        if (wind[0] > 0 and x > 0) or (wind[0] < 0 and x < W-1) or \
                           (wind[1] > 0 and y > 0) or (wind[1] < 0 and y < H-1) or \
                           (wind[2] > 0 and z > 0) or (wind[2] < 0 and z < D-1):
                            new_cld = 1
                            break
                new_hum = 1 if (cld == 1 or any(n[0] == 1 for n in neighbors)) else 0
                new_act = 1 if (new_cld != cld) else 0

                # Reinitialize empty/extinguished regions [S1]
                if new_cld == 0 and new_hum == 0:
                    new_hum, new_cld, new_act = 1, 0, 1

                # Apply ellipsoid constraints [S1]
                for ell in ellipsoids:
                    dx = (x - ell['cx']) / ell['rx']
                    dy = (y - ell['cy']) / ell['ry']
                    dz = (z - ell['cz']) / ell['rz']
                    if dx*dx + dy*dy + dz*dz <= 1.0:
                        new_cld = 1

                next_grid[x][y][z] = [new_hum, new_cld, new_act]
    return next_grid
```

## Subtopics

### Finite State Machine Cloud Animation
A variant representing the atmosphere as a voxel grid where each voxel is associated with a finite state machine (FSM) to determine cloud presence [S2, unofficial]. It uses simple bit operations to handle the FSMs, minimizing computational effort and making animation speedy [S2, unofficial]. The FSM determines the presence of clouds in a voxel [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Linear with respect to the number of grid cells, $O(W \times H \times D)$, due to per-cell Boolean updates [S1][S2, unofficial].
- **Memory Complexity:** $O(W \times H \times D)$ to store the grid state [S1].
- **Performance:** Capable of real-time results when simulation and rendering are combined [S1]. The use of bit operations makes it very speedy [S2, unofficial].
- **Strengths:** Simple implementation, low computational cost, real-time capability [S1][S2, unofficial].
- **Limitations:** Limited variation between frames compared to physics-based methods [S1].
- **When to use:** Real-time cloud animation where performance is critical and physical accuracy is secondary [S1][S2, unofficial].
- **When not to use:** When realistic, physically accurate cloud dynamics are required [S1].

## Background
The method was first employed by Dobashi et al. for cloud growth and extinction using cellular automata [S1]. It is cited in surveys of cloud modeling and rendering [S1].

## Sources
[S1] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S2] Cloud Animation and Rendering, Final Project for CSC570 by Kendall Merriman, http://users.csc.calpoly.edu/~zwood/teaching/csc570/final07/kmerrima/, fetched 2026-10-30 (unofficial)
