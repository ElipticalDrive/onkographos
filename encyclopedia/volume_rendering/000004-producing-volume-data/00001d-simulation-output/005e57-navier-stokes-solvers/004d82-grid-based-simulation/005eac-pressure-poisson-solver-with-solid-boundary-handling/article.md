# Pressure Poisson Solver with Solid Boundary Handling

Also called: Pressure Poisson Solver

## Overview
This method computes a single iteration of the pressure Poisson equation on a 3D grid to enforce incompressibility in fluid simulations [G]. It differs from standard solvers by replacing neighbor pressure values with the center cell's pressure when a neighbor is solid, effectively enforcing a zero-gradient boundary condition at solid interfaces [S1, unofficial].

## How it works
**Inputs:**
- `divergence`: 3D texture/array of divergence values ($d$) [S1, unofficial].
- `pressure`: 3D texture/array of current pressure estimates ($p$) [S1, unofficial].
- `is_solid`: 3D texture/array of boolean flags indicating solid cells [S1, unofficial].

**Outputs:**
- `pressure_new`: 3D texture/array of updated pressure values [S1, unofficial].

**Data Structures:**
- The simulation domain is a 3D grid where each cell $(i, j, k)$ has six immediate neighbors at $(i\pm1, j, k)$, $(i, j\pm1, k)$, and $(i, j, k\pm1)$ [S1, unofficial].
- `IsSolidCell(coord)` returns true if the cell at `coord` is marked as solid [S1, unofficial].

**Steps:**
1. For each cell in the grid, sample the divergence $d_C$ and current pressure $p_C$ at the center using a point clamp sampler [S1, unofficial].
2. Sample the pressure $p_N$ from each of the six neighbors ($N \in \{L, R, B, T, D, U\}$) using the same sampler [S1, unofficial].
3. If a neighbor cell is solid, replace its pressure value $p_N$ with the center pressure $p_C$ to ignore the solid cell's pressure contribution [S1, unofficial].
4. Compute the new pressure using the discrete Poisson equation: $p_{new} = \frac{p_L + p_R + p_B + p_T + p_D + p_U - d_C}{6.0}$, where $p_L, p_R, p_B, p_T, p_D, p_U$ are the (possibly modified) neighbor pressures and $d_C$ is the center divergence [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_pressure_poisson_step(divergence, pressure, is_solid, grid_dims):
    """
    Computes one iteration of the pressure Poisson solver with solid boundary handling.
    Replicates samPointClamp behavior for out-of-bounds coordinates.
    """
    def allocate_3d_array(dims):
        return [[[0.0 for _ in range(dims[2])] for _ in range(dims[1])] for _ in range(dims[0])]
        
    new_pressure = allocate_3d_array(grid_dims)
    
    neighbors = [
        (-1, 0, 0), (1, 0, 0),
        (0, -1, 0), (0, 1, 0),
        (0, 0, -1), (0, 0, 1)
    ]
    
    for x in range(grid_dims[0]):
        for y in range(grid_dims[1]):
            for z in range(grid_dims[2]):
                d_c = divergence[x][y][z]
                p_c = pressure[x][y][z]
                
                sum_neighbors = 0.0
                
                for dx, dy, dz in neighbors:
                    nx, ny, nz = x + dx, y + dy, z + dz
                    nx = max(0, min(grid_dims[0] - 1, nx))
                    ny = max(0, min(grid_dims[1] - 1, ny))
                    nz = max(0, min(grid_dims[2] - 1, nz))
                    
                    p_n = pressure[nx][ny][nz]
                    
                    if is_solid[nx][ny][nz]:
                        p_n = p_c
                        
                    sum_neighbors += p_n
                
                new_pressure[x][y][z] = (sum_neighbors - d_c) / 6.0
                
    return new_pressure
```

**Parameters:**
- $d_C$: The divergence value at the center cell, used as the source term in the Poisson equation [S1, unofficial].

**Edge Cases:**
- **Solid Cells:** The solver checks neighbors for solidity and substitutes the center pressure when a neighbor is solid, effectively skipping pressure updates from solid regions [S1, unofficial].
- **Boundaries:** The implementation uses a point clamp sampler, which clamps out-of-bounds coordinates to the grid edges, treating the domain boundary as a solid wall with zero pressure gradient [S1, unofficial].

## Subtopics

### [Pressure Gradient Flow Control](20270-pressure-gradient-flow-control.md)
Manipulates surface flow direction by setting pressure values in surface cells. It allows direct artistic control over topology without altering viscosity, distinct from internal pressure controllers.

## Operating characteristics
- **Complexity:** $O(N)$ per iteration, where $N$ is the number of grid cells [G].
- **Limitations:** A single iteration provides only an approximation of the pressure field; convergence requires multiple iterations or a multigrid solver for high accuracy [G]. The zero-gradient solid boundary handling is approximate and may not capture complex solid geometries perfectly without higher resolution [G].

## Background
This method originates from real-time 3D fluid simulation techniques for computer graphics, specifically detailed in GPU Gems 3 [S1, unofficial].

## Sources
[S1] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
