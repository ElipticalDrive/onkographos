# GPU-based Fluid Simulation with Voxel Rendering

Also called: Integrating Real-Time Fluid Simulation with a Voxel Engine, Poxels Fluid Integration

## Overview
This method integrates real-time incompressible fluid simulation with sparse voxel-based rasterization on graphics hardware, specifically using Direct3D geometry shaders for rendering and compute shaders for simulation [S1]. It solves the incompressible Navier-Stokes equations on a structured 3D grid, mapping the resulting velocity fields directly to a voxel engine [S1]. It differs from CPU-mediated approaches by moving voxel activation and color ramping into the geometry shader, eliminating costly CPU-GPU data transfers, and from particle-based methods by maintaining a fixed Eulerian grid that maps directly to 3D textures for efficient GPU rasterization [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Simulation grid size ($N \times N \times N$), time step $dt$, kinematic viscosity $\nu$, external forces, and initial velocity/pressure fields [S1].
*   **Output:** A 3D speed grid texture filled with single precision floats representing the fluid velocity field, which drives the voxel rendering engine [S1].

**Data Structures:**
The simulation uses GPU compute textures composed of single precision float 4 types (`float4`) [S1].
*   **Velocity Textures:** Three textures store velocity data for current, previous, and intermediate states during advection and stabilization [S1].
*   **Pressure Textures:** Two textures store pressure and temporary values for the projection step [S1].
*   **Active Voxel Texture:** A texture containing only non-zero velocity values to optimize rendering [S1].
*   **Staging Texture:** A 3D texture used to transfer data from GPU to CPU memory in the baseline approach [S1].

**Algorithm Steps:**
The simulation advances the velocity field $\mathbf{u}$ and pressure $p$ over a time step $dt$ through the following sequential operations [S1]:
1.  **Advection:** Transport the velocity field by itself using the convective term $(\mathbf{u} \cdot \nabla) \mathbf{u}$ [S1].
2.  **Diffusion:** Solve for viscous forces $\nu \nabla^2 \mathbf{u}$ [S1].
3.  **Force Application:** Apply external forces (e.g., gravity, user input) to the velocity field [S1].
4.  **Pressure Projection:** Compute the divergence of the tentative velocity field $\nabla \cdot \mathbf{u}^{\text{tentative}}$ [S1]. Solve for pressure $p$ using a Poisson solver (e.g., Jacobi iteration) [S1]. Subtract the pressure gradient from the velocity field to enforce incompressibility $\mathbf{u}^{\text{new}} = \mathbf{u}^{\text{tentative}} - \frac{dt}{\rho} \nabla p$ [S1].

**Rendering Pipeline (GPU-Optimized):**
To avoid CPU-GPU synchronization bottlenecks, the rendering logic moves to the GPU [S1]. The compute shader generates a texture containing only non-zero velocity values [S1]. The geometry shader receives this data, determines active voxels, and applies a color ramp function mapping a float between 0 and 1 to an RGB color [S1]. The geometry shader continuously outputs vertex data via stream-out to a cached vertex buffer, guaranteeing deterministic ordering of rendered primitives [S1]. Regular triangle geometry is rasterized using the generated vertex buffer [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simulate_fluid_step(dt, viscosity, forces, velocity_textures, pressure_textures, grid_size):
    # 1. Advection: Semi-Lagrangian backtrace
    u_prev = velocity_textures[0]
    u_advected = [0.0] * (grid_size ** 3)
    for z in range(grid_size):
        for y in range(grid_size):
            for x in range(grid_size):
                bx = x - dt * u_prev[z, y, x].x
                by = y - dt * u_prev[z, y, x].y
                bz = z - dt * u_prev[z, y, x].z
                u_advected[z, y, x] = interpolate(u_prev, bx, by, bz)
    
    # 2. Diffusion: Standard explicit stencil [G]
    # Source does not specify the exact diffusion solver implementation [S1].
    u_diffused = [0.0] * (grid_size ** 3)
    for z in range(1, grid_size - 1):
        for y in range(1, grid_size - 1):
            for x in range(1, grid_size - 1):
                laplacian = (
                    u_advected[z, y+1, x] + u_advected[z, y-1, x] +
                    u_advected[z, y, x+1] + u_advected[z, y, x-1] +
                    u_advected[z+1, y, x] + u_advected[z-1, y, x] -
                    6 * u_advected[z, y, x]
                )
                u_diffused[z, y, x] = u_advected[z, y, x] + dt * viscosity * laplacian
    
    # 3. Force Application
    u_forced = [0.0] * (grid_size ** 3)
    for z in range(grid_size):
        for y in range(grid_size):
            for x in range(grid_size):
                u_forced[z, y, x] = u_diffused[z, y, x] + dt * forces
    
    # 4. Pressure Projection
    divergence = calculate_divergence(u_forced, grid_size)
    pressure = solve_poisson(divergence, pressure_textures[0], pressure_textures[1], grid_size)
    u_projected = [0.0] * (grid_size ** 3)
    for z in range(grid_size):
        for y in range(grid_size):
            for x in range(grid_size):
                grad_p = gradient(pressure, x, y, z, grid_size)
                u_projected[z, y, x] = u_forced[z, y, x] - dt * grad_p
    
    velocity_textures[0] = u_projected
    return u_projected

def render_voxels(active_voxel_texture, vertex_buffer, grid_size):
    for z in range(grid_size):
        for y in range(grid_size):
            for x in range(grid_size):
                if active_voxel_texture[z, y, x] != 0.0:
                    color = color_ramp(active_voxel_texture[z, y, x])
                    vertices = generate_voxel_geometry((x, y, z), color)
                    vertex_buffer.append(vertices)
    rasterize(vertex_buffer)

def color_ramp(value):
    return map(value, 0.0, 1.0, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
```

**Parameters:**
*   **Simulation Grid Size:** Must match the size of the 3D voxel staging texture (if using CPU approach) or the active voxel texture (GPU approach) [S1]. Typical tested sizes: $32^3$, $64^3$, $96^3$, $128^3$ [S1].
*   **Time Step ($dt$):** Not explicitly given in the sources [S1].
*   **Viscosity ($\nu$):** Not explicitly given in the sources [S1].

**Edge Cases and Pitfalls:**
*   **Obstacle Detection:** The described simulation does not detect or respond to obstacles [S1].
*   **CPU-GPU Transfer:** In the CPU approach, copying data from the staging texture to CPU memory is the primary performance bottleneck [S1].
*   **Memory Alignment:** CPU memory buffers require appropriate memory address alignment when mapping staging textures [S1].
*   **Single Chunk:** The simulation is currently limited to a single chunk; extension to multiple chunks is noted as future work [S1].

## Subtopics

### [Stable Fluids (GPU Implementation)](7906-stable-fluids-gpu-implementation.md)
Adapts Jos Stam's solver for real-time GPU execution, using semi-Lagrangian advection and implicit diffusion. Chosen when numerical stability with large time steps is required.

## Operating characteristics
*   **Time Complexity:** The simulation steps (advection, diffusion, projection) scale as $O(N^3)$ per time step, where $N$ is the grid dimension [S1].
*   **Memory Complexity:** $O(N^3)$ for storing velocity and pressure fields [S1].
*   **Measured Performance:** The CPU approach on a GTX 950M with a $64^3$ chunk achieves 100 FPS (10.000 ms frame time), with the staging copy taking 23,088,969 ns and voxel activation/rendering taking 976,276 ns [S1]. The GPU-optimized approach on a GT 540M with a $64^3$ chunk achieves 180 FPS (5.556 ms frame time) [S1]. Performance scales linearly with the number of voxels in the CPU approach [S1]. The GPU optimization yields a significant improvement, reaching up to 1100 FPS on the GT 540M [S1].
*   **Strengths:** Real-time performance on GPU, efficient voxel rendering, and elimination of CPU-GPU bottlenecks in the optimized version [S1].
*   **Limitations:** Lack of obstacle detection, single-chunk scope, and dependency on Direct3D geometry shaders [S1].
*   **When to Use:** Real-time fluid visualization in voxel engines where performance is critical and obstacle interaction is unnecessary [S1].
*   **When Not to Use:** When obstacle interaction is required or when Direct3D geometry shader support is unavailable [S1].

## Background
This method was proposed by Miller et al. in 2016, integrating GPU voxel-based rendering (Poxels) with Stam's Stable Fluids Navier-Stokes solver [S1]. It addresses the hurdles of efficiently integrating these two technologies, which had been developed separately [S1]. The work builds on GPU-accelerated fluid simulation (Crane et al. 2007, Harris 2004) and voxel-based rendering (Miller et al. 2014) [S1]. It is used to generate realistic fluid behaviors in voxel engines for games and simulations [S1].

## Sources
[S1] Integrating Real-Time Fluid Simulation with a Voxel Engine, https://doi.org/10.1007/s40869-016-0020-5, fetched 2026-10-26
