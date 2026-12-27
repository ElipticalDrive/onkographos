# Divergence Grid Computation

Also called: Divergence Calculation with Obstacle Velocity Boundary Conditions, Divergence Computation, Finite Difference Divergence

## Overview
Computes the divergence $\nabla \cdot \mathbf{v}$ of a vector field grid using central finite differences [S1, unofficial]. It quantifies local expansion or compression in fluid simulations by approximating the sum of partial derivatives [G]. It is distinguished from [Laplacian Grid Computation](3160-laplacian-grid-computation.md) by operating on vector fields rather than scalar fields, and from [Mean Curvature Grid Computation](3126-mean-curvature-grid-computation.md) by computing the trace of the Jacobian rather than the mean curvature of an isosurface [G].

## How it works
**Inputs**: A 3D grid of velocity vectors $\mathbf{v}$ and a method to identify boundary cells [S1, S2, unofficial].
**Outputs**: A 3D grid of scalar divergence values [S1, unofficial].

**Data Structures**:
*   **Velocity Grid**: Stores $\mathbf{v}_i = (v_x, v_y, v_z)$ at each voxel index $i$ [S2, unofficial].
*   **Boundary Mask**: Boolean or integer flag indicating if a cell is an obstacle [S2, unofficial].
*   **Obstacle Velocity Grid**: Stores the fixed velocity $\mathbf{v}_{obs}$ for boundary cells (often zero for static obstacles) [S2, unofficial].

**Steps**:
1.  Initialize a stencil context with the grid tree [S1, unofficial].
2.  Iterate over all active voxel coordinates $c = (x, y, z)$ in the grid tree [S1, unofficial].
3.  Identify the six immediate neighbors: Left ($L$), Right ($R$), Bottom ($B$), Top ($T$), Down ($D$), Up ($U$) [S2, unofficial].
4.  For each neighbor direction, sample the velocity $\mathbf{v}_d$ from the neighbor cell [S2, unofficial]. If the neighbor cell is a boundary cell, replace $\mathbf{v}_d$ with the obstacle velocity $\mathbf{v}_{obs, d}$ at that location [S2, unofficial].
5.  Compute the divergence using central differences:
    $$ \text{div} = 0.5 \times \left[ (v_{R,x} - v_{L,x}) + (v_{T,y} - v_{B,y}) + (v_{U,z} - v_{D,z}) \right] $$
    Where $v_{R,x}$ is the x-component of the velocity at the Right neighbor, etc. [S2, unofficial]. The scalar multiplier $0.5$ represents $1/(2 \cdot \Delta x)$ in index space, where $\Delta x$ is the voxel size [S1, unofficial].
6.  Store the result in the output grid at coordinate $c$ [S1, unofficial].

**Pseudocode**:
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_divergence_grid(velocity_grid, boundary_mask, obstacle_velocity_grid, active_voxels, voxel_size):
    """
    Computes divergence of a vector field with obstacle boundary conditions.
    """
    # Initialize output grid with zeros
    max_x = max(c[0] for c in active_voxels)
    max_y = max(c[1] for c in active_voxels)
    max_z = max(c[2] for c in active_voxels)
    divergence_grid = [[[0.0 for _ in range(max_x + 1)] for _ in range(max_y + 1)] for _ in range(max_z + 1)]
    
    # Scaling factor: 0.5 represents 1/(2 * voxel_size) in index space [S1, unofficial]
    scale = 0.5 / voxel_size
    
    for c in active_voxels:
        x, y, z = c
        
        # Helper to sample velocity and apply boundary conditions [S2, unofficial]
        def get_vel(nx, ny, nz):
            if boundary_mask[nx][ny][nz]:
                return obstacle_velocity_grid[nx][ny][nz]
            return velocity_grid[nx][ny][nz]
        
        # Sample neighbors: L, R, B, T, D, U [S2, unofficial]
        vL = get_vel(x - 1, y, z)
        vR = get_vel(x + 1, y, z)
        vB = get_vel(x, y - 1, z)
        vT = get_vel(x, y + 1, z)
        vD = get_vel(x, y, z - 1)
        vU = get_vel(x, y, z + 1)
        
        # Compute component differences
        vx_diff = vR[0] - vL[0]
        vy_diff = vT[1] - vB[1]
        vz_diff = vU[2] - vD[2]
        
        # Apply scaling and store result [S1, unofficial]
        div = scale * (vx_diff + vy_diff + vz_diff)
        divergence_grid[z][y][x] = div
        
    return divergence_grid
```

**Parameters**:
*   `voxel_size`: Physical spacing between grid cells. The scalar multiplier $0.5$ represents $1/(2 \cdot \Delta x)$ in index space [S1, unofficial].

**Edge Cases**:
*   **Boundary Cells**: The method explicitly handles boundaries by substituting obstacle velocities [S2, unofficial].
*   **Static Obstacles**: For static obstacles, `obstacle_velocity_grid` is zero [G].

## Subtopics

### Projection Step with Free-Slip Boundary Conditions
A variant used in fluid simulation to enforce incompressibility ($\nabla \cdot \mathbf{v} = 0$) while respecting free-slip boundaries [S2, unofficial]. It computes the pressure gradient $\nabla p$ and subtracts it from the velocity [S2, unofficial]. If a cell is a boundary, it returns the obstacle velocity immediately [S2, unofficial]. Otherwise, it samples pressure from the center and six neighbors. For neighbors that are boundaries, the pressure is set to the center pressure, and the corresponding velocity component is masked out and replaced by the obstacle velocity [S2, unofficial].
Formula:
$$ \nabla p = 0.5 \times (p_R - p_L, p_T - p_B, p_U - p_D) $$
$$ \mathbf{v}_{new} = \mathbf{v}_{old} - \nabla p $$
$$ \mathbf{v}_{final} = (\mathbf{v}_{new} \odot \mathbf{v}_{mask}) + \mathbf{v}_{obst} $$
Where $\mathbf{v}_{mask}$ is $(1,1,1)$ for interior neighbors and $(0,0,0)$ for boundary neighbors in the respective axis, and $\mathbf{v}_{obst}$ accumulates the obstacle velocity components for boundary neighbors [S2, unofficial].

## Operating characteristics
*   **Time Complexity**: $O(N)$ where $N$ is the number of active voxels, as each voxel requires a constant number of memory accesses (6 neighbors) and arithmetic operations [G].
*   **Memory Complexity**: $O(N)$ for the output divergence grid [G].
*   **Strengths**: Simple, efficient, and easily parallelizable. Handles complex obstacle geometries via boundary substitution [S2, unofficial].
*   **Limitations**: First-order accurate in space (central difference is second-order accurate for the derivative, but the stencil is small). Sensitive to noise in the velocity field, which is typical for derivative operations [G].
*   **When to use**: When a divergence field is needed for visualization or as an input to a pressure solver in fluid simulation [S2, unofficial].
*   **When not to use**: When high-order accuracy is required without smoothing, or when the grid is extremely sparse and a sparse data structure with different boundary handling is more efficient [G].

## Background
Originated in computational fluid dynamics (CFD) for solving the Navier-Stokes equations on staggered or collocated grids [G]. The specific implementation with obstacle velocity boundary conditions for free-slip conditions is described in GPU Gems 3 [S2, unofficial].

## Sources
[S1] Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S2] Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
