# Smoke Advection
Also called: Tracking additional quantities like density and temperature, MacCormack routine for smoke

## Overview
Smoke advection tracks scalar quantities, such as density and temperature, to visualize fluid motion that is otherwise invisible when only the velocity field is rendered [S1, unofficial]. It solves the visualization problem by advecting these scalars using the same numerical routine applied to the velocity field [S1, unofficial]. Unlike [General Fluid Simulation Update Loop](13472-general-fluid-simulation-update-loop.md), which handles momentum and pressure solves, smoke advection specifically transports passive or buoyant scalars to create visual smoke [S1, unofficial]. It differs from [MacCormack Advection Scheme](4952-maccormack-advection-scheme.md) in that the scheme is the numerical method, while smoke advection is the application of that method to specific visual quantities [S1, unofficial][S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Velocity field $\mathbf{u}$, current scalar field $\phi$ (density, temperature, or color), time step $dt$, grid dimensions [G].
- Output: Updated scalar field $\phi^{n+1}$ [G].

**Data Structures:**
- For each additional quantity $\phi$, allocate an additional texture with the same dimensions as the velocity grid [S1, unofficial].
- Velocity field $\mathbf{u}$ is stored in a staggered or collocated layout consistent with the solver backend [G].

**Steps:**
1. **Allocation:** For each additional quantity $\phi$ to be tracked, allocate a texture matching the velocity field dimensions [S1, unofficial].
2. **Source Injection:** Inject a source term into the scalar field each frame. A common technique is injecting a 3D Gaussian "splat" into a color texture to provide a smoke source [S1, unofficial].
3. **Advection:** Advect the scalar field $\phi$ using the velocity field $\mathbf{u}$ over the time step $dt$. The evolution is governed by the advection equation:
   $$ \frac{\partial \phi}{\partial t} = -(\mathbf{u} \cdot \nabla) \phi $$
   [S1, unofficial]. The same MacCormack advection routine used for velocity is applied to $\phi$ [S1, unofficial].
4. **Buoyancy (Optional):** If temperature $T$ is tracked, it influences fluid dynamics via a buoyant force, requiring coupling the scalar back into the velocity solver [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def advect_smoke(phi, u, dt, grid_dims):
    """
    Advect a scalar field phi using velocity u via MacCormack scheme.
    phi: 3D array (nx, ny, nz)
    u: 3D vector field (nx, ny, nz, 3) with components (u_x, u_y, u_z)
    dt: float, time step
    grid_dims: tuple (nx, ny, nz)
    """
    nx, ny, nz = grid_dims
    dx, dy, dz = 1.0, 1.0, 1.0  # Grid spacing; not given in sources [G]
    phi_pred = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    
    # Predictor step: forward differencing
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Forward differences for spatial derivatives
                dphi_dx = (phi[min(i+1, nx-1)][j][k] - phi[i][j][k]) / dx
                dphi_dy = (phi[i][min(j+1, ny-1)][k] - phi[i][j][k]) / dy
                dphi_dz = (phi[i][j][min(k+1, nz-1)] - phi[i][j][k]) / dz
                
                # u . grad phi
                u_dot_grad_phi = u[i][j][k][0] * dphi_dx + u[i][j][k][1] * dphi_dy + u[i][j][k][2] * dphi_dz
                
                phi_pred[i][j][k] = phi[i][j][k] - dt * u_dot_grad_phi
                
    # Corrector step: backward differencing
    phi_next = [[[0.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Backward differences for spatial derivatives
                dphi_dx = (phi_pred[i][j][k] - phi_pred[max(i-1, 0)][j][k]) / dx
                dphi_dy = (phi_pred[i][j][k] - phi_pred[i][max(j-1, 0)][k]) / dy
                dphi_dz = (phi_pred[i][j][k] - phi_pred[i][j][max(k-1, 0)]) / dz
                
                u_dot_grad_phi = u[i][j][k][0] * dphi_dx + u[i][j][k][1] * dphi_dy + u[i][j][k][2] * dphi_dz
                
                phi_next[i][j][k] = 0.5 * (phi[i][j][k] + phi_pred[i][j][k] - dt * u_dot_grad_phi)
                
    return phi_next
```

**Parameters:**
- $dt$: Time step. Must satisfy CFL stability for the explicit MacCormack scheme [S2, unofficial].
- Grid resolution: Must match the velocity field dimensions [S1, unofficial].

**Edge Cases and Pitfalls:**
- Boundary conditions: The MacCormack scheme uses one-sided differencing in predictor/corrector steps, requiring careful handling at domain boundaries to avoid bias [S2, unofficial].
- Precision: The second-order MacCormack scheme avoids excessive numerical smoothing inherent in first-order methods, but coarse grids may still lose detail if the scheme is not implemented correctly [S1, unofficial].

## Subtopics

### [MacCormack Advection Scheme](4952-maccormack-advection-scheme.md)
The MacCormack advection scheme is a higher-order numerical method used to advect scalar fields (such as smoke density or temperature) and vector fields (velocity) in fluid simulations. It solves the problem of excessive numerical smoothing inherent in standard first-order semi-Lagrangian advection, which causes low-resolution grids to lose visual detail and appear overly viscous. By combining a forward semi-Lagrangian step with a backward correction step, it achieves second-order accuracy, providing significantly sharper details on coarse grids compared to standard semi-Lagrangian methods. Choose this scheme when visual fidelity on coarse grids is prioritized over the simplicity of first-order methods. See [MacCormack Advection Scheme](4952-maccormack-advection-scheme.md).

### [Realtime Smoke Volume (Ex1604)](13477-realtime-smoke-volume-ex1604.md)
Realtime Smoke Volume (Ex1604) is a hybrid rendering technique that combines low-resolution velocity projection with high-resolution density advection to visualize smoke in real-time. It solves the performance bottleneck of simulating and rendering dense volumetric smoke by decoupling the fluid dynamics resolution from the visual density resolution. Unlike its sibling [MacCormack Advection Scheme](4952-maccormack-advection-scheme.md), it explicitly separates the velocity projection resolution from the density advection resolution, and it builds on the tracking approach of [Smoke Advection](4639-smoke-advection.md) by ray marching the density in a volume pixel shader. Choose this technique when real-time performance is critical and the visual density resolution can be higher than the simulation resolution. See [Realtime Smoke Volume (Ex1604)](13477-realtime-smoke-volume-ex1604.md).

## Operating characteristics
- **Scaling:** Scales linearly with grid resolution and number of tracked scalars. The explicit nature of the MacCormack scheme facilitates parallelization by subdividing the data domain into blocks exchanged between nearest neighbors [S2, unofficial].
- **Strengths:** Second-order accuracy reduces numerical diffusion, preserving sharp details in smoke visualization on coarse grids [S1, unofficial]. Simple to implement and parallelize [S2, unofficial].
- **Limitations:** The explicit scheme may require smaller time steps for stability compared to implicit methods. Boundary handling requires care to avoid bias from one-sided differencing [S2, unofficial].

## Background
Smoke advection was introduced by Fedkiw et al. in 2001 as a method to visualize fluid flow by tracking additional quantities like density and temperature [S1, unofficial]. The MacCormack scheme, used for advection, is a classical finite-difference method for solving unsteady compressible Navier-Stokes equations, chosen for its ease of parallelization and second-order accuracy in both time and space [S2, unofficial].

## Sources
[S1] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S2] DTIC ADA302573: Runtime Volume Visualization for Parallel CFD., https://archive.org/details/DTIC_ADA302573, fetched 2026-10-26 (unofficial)
