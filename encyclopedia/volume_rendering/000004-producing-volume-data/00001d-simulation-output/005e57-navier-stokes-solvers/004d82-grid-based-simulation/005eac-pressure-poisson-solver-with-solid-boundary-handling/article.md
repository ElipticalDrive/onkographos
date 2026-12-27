# Pressure Poisson Solver with Solid Boundary Handling

Also called: Pressure Poisson Solver

## Overview
This method computes a single Jacobi iteration step for the pressure Poisson equation to enforce the incompressibility constraint in grid-based fluid simulations, explicitly handling solid boundaries by replacing solid neighbor pressures with the center cell pressure [S1, unofficial]. It builds on [Grid-Based Simulation](13502-grid-based-simulation.md) by integrating solid obstacle checks directly into the pressure update stencil [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A 3D grid of divergence values ($d$), a 3D grid of pressure values ($p$), and a boolean mask indicating solid cells [S1, unofficial].
- Output: An updated 3D grid of pressure values ($p_{new}$) [S1, unofficial].

**Data Structures:**
- `divergence`: 3D grid of floats, sampled at cell centers [S1, unofficial].
- `pressure`: 3D grid of floats, sampled at cell centers [S1, unofficial].
- `is_solid`: 3D boolean grid indicating solid cells [S1, unofficial].

**Steps:**
1. For each cell $(i, j, k)$ in the grid:
   a. Sample the divergence at the center cell: $d_C = \text{divergence}(i, j, k)$ [S1, unofficial].
   b. Sample the current pressure at the center cell: $p_C = \text{pressure}(i, j, k)$ [S1, unofficial].
   c. Sample the pressure values from the six immediate neighbors: Left ($p_L$), Right ($p_R$), Bottom ($p_B$), Top ($p_T$), Down ($p_D$), and Up ($p_U$) using a point clamp sampler [S1, unofficial].
   d. For each neighbor, if the neighbor cell is solid, replace its pressure value with the center cell's pressure value $p_C$ [S1, unofficial].
   e. Compute the new pressure value using the arithmetic mean of the (possibly modified) neighbor pressures minus the divergence source term, divided by 6:
      $$ p_{new} = \frac{p_L + p_R + p_B + p_T + p_D + p_U - d_C}{6.0} $$
      [S1, unofficial]
   f. Store $p_{new}$ in the output pressure grid [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_pressure_poisson_with_solid_boundaries(divergence_grid, pressure_grid, is_solid_grid, grid_dims):
    """
    Solves the pressure Poisson equation with solid boundary handling.
    
    Args:
        divergence_grid: 3D array of divergence values.
        pressure_grid: 3D array of current pressure values.
        is_solid_grid: 3D boolean array indicating solid cells.
        grid_dims: Tuple (nx, ny, nz) defining the grid dimensions.
        
    Returns:
        new_pressure_grid: 3D array of updated pressure values.
    """
    nx, ny, nz = grid_dims
    new_pressure_grid = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                d_c = divergence_grid[x][y][z]
                p_c = pressure_grid[x][y][z]
                
                neighbors = [
                    (x - 1, y, z), (x + 1, y, z),
                    (x, y - 1, z), (x, y + 1, z),
                    (x, y, z - 1), (x, y, z + 1)
                ]
                
                p_sum = 0.0
                for dx, dy, dz in neighbors:
                    # Point clamp boundary condition
                    ix = max(0, min(nx - 1, dx))
                    iy = max(0, min(ny - 1, dy))
                    iz = max(0, min(nz - 1, dz))
                    
                    p_neighbor = pressure_grid[ix][iy][iz]
                    if is_solid_grid[ix][iy][iz]:
                        p_neighbor = p_c
                    p_sum += p_neighbor
                
                new_pressure_grid[x][y][z] = (p_sum - d_c) / 6.0
                
    return new_pressure_grid
```

**Parameters:**
- $d_C$: Divergence at the center cell, used as the source term in the Poisson equation [S1, unofficial].

**Edge Cases and Pitfalls:**
- Boundary conditions: The method uses a point clamp sampler for grid edges, which repeats the edge cell values [G].
- Solid cell handling: Replacing solid neighbor pressures with the center cell pressure effectively ignores the solid cell's pressure contribution during the averaging step [S1, unofficial].
- Convergence: This computes a single Jacobi iteration step; an outer iterative solver (e.g., Gauss-Seidel, Conjugate Gradient) is required for full convergence [G].

## Subtopics

### [Pressure Gradient Flow Control](20270-pressure-gradient-flow-control.md)
Manipulates fluid surface flow by explicitly setting pressure values in Surface cells, causing fluid to move from high-pressure regions to low-pressure regions. It is distinct from the Internal Pressure Controller, which adds internal pressure to existing pressures to influence bulk fluid behavior rather than defining the gradient direction for surface flow.

## Operating characteristics
- Time complexity: $O(N)$ per iteration, where $N$ is the number of grid cells, as each cell is processed once [G].
- Memory complexity: $O(N)$ for storing the divergence, pressure, and solid mask grids [G].
- Measured performance: Not given in the sources [G].
- Scaling: Not given in the sources [G].
- Strengths: Simple to implement, handles solid boundaries explicitly [S1, unofficial].
- Limitations: Only performs one Jacobi iteration step; requires an iterative solver (e.g., Gauss-Seidel, Conjugate Gradient) for convergence [G].
- When to use: Not given in the sources [G].
- When not to use: Not given in the sources [G].

## Background
- Origin: Described in "Real-Time Simulation and Rendering of 3D Fluids" [S1, unofficial].
- History: Not given in the sources [G].
- Usage: Used in real-time 3D fluid simulations [S1, unofficial].

## Sources
[S1] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
