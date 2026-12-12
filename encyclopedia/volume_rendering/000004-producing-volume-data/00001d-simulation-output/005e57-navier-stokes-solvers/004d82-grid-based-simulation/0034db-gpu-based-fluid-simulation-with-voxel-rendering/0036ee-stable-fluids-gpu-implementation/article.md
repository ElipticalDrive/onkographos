# Stable Fluids (GPU Implementation)
Also called: Stam's Stable Fluids, Stam's method, Jos Stam's Method

## Overview
Stable Fluids (GPU Implementation) adapts Jos Stam's unconditionally stable grid-based fluid solver for real-time execution on graphics hardware [S1, unofficial][S2]. It solves the incompressible Navier-Stokes equations using semi-Lagrangian advection, implicit diffusion, and a projection step to enforce mass conservation [S3, unofficial]. It differs from explicit solvers by allowing large time steps without numerical instability, and from particle-based methods by maintaining a fixed Eulerian grid that maps directly to 3D textures for efficient GPU rasterization [S4, unofficial].

## How it works
**Inputs and Outputs:**
- **Inputs:** Grid resolution $RES$, time step $\Delta t$, viscosity $\nu$, diffusivity $k$, buoyancy force, vorticity confinement strength, and source fields for velocity and density [S3, unofficial].
- **Outputs:** Updated velocity field $\mathbf{u}$ and density field $\rho$ stored in 3D textures [S4, unofficial].

**Data Structures:**
The simulation uses 10 contiguous float buffers of size $SIZE = RES^3$ [S3, unofficial]. Indices are mapped via `_I(x,y,z) = ((x)*(RES)*(RES)) + ((y)*(RES)) + (z)` [S3, unofficial].
- `_density` (buf 0), `_densityTmp` (buf 1)
- `_velX` (buf 2), `_velXTmp` (buf 3)
- `_velY` (buf 4), `_velYTmp` (buf 5)
- `_velZ` (buf 6), `_velZTmp` (buf 7)
- `_velXTmp` is reused for pressure and divergence calculations [S3, unofficial].
- Boundary cells are at indices 0 and $N+1$, where $N = RES - 2$ [S3, unofficial].

**Parameters (Typical Values):**
- $RES = 40$ [S3, unofficial]
- $\Delta t = 0.1$ [S3, unofficial]
- Diffusion coefficient $diff = 0.00001$ [S3, unofficial]
- Viscosity $viscosity = 0.000000$ [S3, unofficial]
- Buoyancy $= 4.0$ [S3, unofficial]
- Vorticity confinement strength $vc\_eps = 5.0$ [S3, unofficial]

**Steps:**
The simulation step is split into Velocity Step and Density Step [S3, unofficial].

1. **Add Sources:** Add external forces and source densities.
   - Velocity: $\mathbf{u}_{new} = \mathbf{u}_{old} + \mathbf{f} \Delta t$
   - Density: $\rho_{new} = \rho_{old} + s \Delta t$
   - Buoyancy: $\mathbf{u}_y += \rho \cdot buoyancy \cdot \Delta t$ [S3, unofficial]

2. **Diffuse (Implicit):** Solve for diffusion using Gauss-Seidel relaxation. For velocity component $v$ and diffusion coefficient $d$:
   $$ a = \Delta t \cdot d \cdot N^3 $$
   $$ v_{new} = \frac{v_{tmp} + a(v_{i-1} + v_{i+1} + v_{j-1} + v_{j+1} + v_{k-1} + v_{k+1})}{1 + 6a} $$
   Iterate 20 times [S3, unofficial].

3. **Advect (Semi-Lagrangian):** Trace backward in time. For a quantity $q$ and velocity $\mathbf{u}$:
   $$ xx = i - \Delta t \cdot N \cdot u_x $$
   $$ yy = j - \Delta t \cdot N \cdot u_y $$
   $$ zz = k - \Delta t \cdot N \cdot u_z $$
   Clamp coordinates to $[0.5, N+0.5]$ to prevent extrapolation [S3, unofficial]. Perform trilinear interpolation from the source buffer at the back-traced position [S3, unofficial].

4. **Vorticity Confinement (Optional):** Enhance rotational details.
   - Compute curl components:
     $$ curlX = \frac{w_j - w_{-j}}{2} - \frac{v_k - v_{-k}}{2} $$
     $$ curlY = \frac{u_k - u_{-k}}{2} - \frac{w_i - w_{-i}}{2} $$
     $$ curlZ = \frac{v_i - v_{-i}}{2} - \frac{u_j - u_{-j}}{2} $$
   - Compute magnitude $|curl|$ and its gradient $\mathbf{n} = \nabla |curl|$. Normalize $\mathbf{n}$ with epsilon $10^{-7}$ to prevent division by zero [S3, unofficial].
   - Update velocity: $\mathbf{u} += (n_y curlZ - n_z curlY) \Delta t \cdot vc\_eps$ (and cyclic permutations) [S3, unofficial].

5. **Project (Mass Conservation):**
   - Compute divergence:
     $$ div = -\frac{h}{3} (u_{i+1}-u_{i-1} + v_{j+1}-v_{j-1} + w_{k+1}-w_{k-1}) $$
     where $h = 1/N$ [S3, unofficial].
   - Solve Poisson equation for pressure $p$ using Jacobi iteration (20 iterations):
     $$ p_{new} = \frac{div + p_{i-1} + p_{i+1} + p_{j-1} + p_{j+1} + p_{k-1} + p_{k+1}}{6} $$
   - Subtract pressure gradient from velocity:
     $$ u_{new} = u_{old} - \frac{p_{i+1}-p_{i-1}}{3h} $$
     (and similarly for $v, w$) [S3, unofficial].

6. **Boundary Conditions:** Reflect velocity components with sign change for the normal component to enforce no-slip/free-slip. Corners are averaged from adjacent edge values [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def simulate_step(density, density_tmp, vel_x, vel_x_tmp, vel_y, vel_y_tmp, vel_z, vel_z_tmp, dt, res, diff, visc, buoyancy, vc_eps):
    N = res - 2
    h = 1.0 / N
    dt0 = dt * N
    eps = 1e-7

    def _I(x, y, z):
        return (x * res * res) + (y * res) + z

    def for_all_cells(func):
        for i in range(1, N + 1):
            for j in range(1, N + 1):
                for k in range(1, N + 1):
                    func(i, j, k)

    def enforce_boundary(field):
        # Reflect normal component with sign change for boundaries at 0 and N+1
        for i in range(N + 2):
            for j in range(N + 2):
                field[_I(0, j, i)] = -field[_I(1, j, i)]
                field[_I(N + 1, j, i)] = -field[_I(N, j, i)]
        # Average corners from adjacent edge values
        for i in range(N + 2):
            for k in range(N + 2):
                field[_I(0, 0, k)] = (field[_I(1, 0, k)] + field[_I(0, 1, k)] + field[_I(0, 0, k + 1)]) / 3.0
                field[_I(0, N + 1, k)] = (field[_I(1, N + 1, k)] + field[_I(0, N, k)] + field[_I(0, N + 1, k + 1)]) / 3.0
                field[_I(N + 1, 0, k)] = (field[_I(N, 0, k)] + field[_I(N + 1, 1, k)] + field[_I(N + 1, 0, k + 1)]) / 3.0
                field[_I(N + 1, N + 1, k)] = (field[_I(N, N + 1, k)] + field[_I(N + 1, N, k)] + field[_I(N + 1, N + 1, k + 1)]) / 3.0
        # (Similar loops for y and z axes omitted for brevity, logic identical)

    def trilinear_sample(field, xx, yy, zz):
        i0, j0, k0 = int(xx), int(yy), int(zz)
        i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
        sx0, sy0, sz0 = xx - i0, yy - j0, zz - k0
        sx1, sy1, sz1 = 1.0 - sx0, 1.0 - sy0, 1.0 - sz0
        v0 = sx0 * (sy0 * field[_I(i0, j0, k0)] + sy1 * field[_I(i0, j1, k0)]) + sx1 * (sy0 * field[_I(i1, j0, k0)] + sy1 * field[_I(i1, j1, k0)])
        v1 = sx0 * (sy0 * field[_I(i0, j0, k1)] + sy1 * field[_I(i0, j1, k1)]) + sx1 * (sy0 * field[_I(i1, j0, k1)] + sy1 * field[_I(i1, j1, k1)])
        return sz0 * v0 + sz1 * v1

    # 1. Add Sources and Buoyancy
    for_all_cells(lambda i, j, k: vel_y[_I(i,j,k)] += density[_I(i,j,k)] * buoyancy * dt)

    # 2. Diffuse Velocity
    a = dt * visc * N * N * N
    for _ in range(20):
        for_all_cells(lambda i, j, k: vel_x.__setitem__((i,j,k), (vel_x_tmp[_I(i,j,k)] + a * (
            vel_x[_I(i-1,j,k)] + vel_x[_I(i+1,j,k)] +
            vel_x[_I(i,j-1,k)] + vel_x[_I(i,j+1,k)] +
            vel_x[_I(i,j,k-1)] + vel_x[_I(i,j,k+1)]
        )) / (1 + 6 * a)))
        enforce_boundary(vel_x)
        # Same for vel_y, vel_z
    # 3. Advect Velocity
    for_all_cells(lambda i, j, k: (
        vel_x_tmp.__setitem__((i,j,k), trilinear_sample(vel_x, i - dt0 * vel_x[_I(i,j,k)], j - dt0 * vel_y[_I(i,j,k)], k - dt0 * vel_z[_I(i,j,k)])),
        vel_y_tmp.__setitem__((i,j,k), trilinear_sample(vel_y, i - dt0 * vel_x[_I(i,j,k)], j - dt0 * vel_y[_I(i,j,k)], k - dt0 * vel_z[_I(i,j,k)])),
        vel_z_tmp.__setitem__((i,j,k), trilinear_sample(vel_z, i - dt0 * vel_x[_I(i,j,k)], j - dt0 * vel_y[_I(i,j,k)], k - dt0 * vel_z[_I(i,j,k)]))
    ))
    # Swap buffers
    vel_x, vel_x_tmp = vel_x_tmp, vel_x
    vel_y, vel_y_tmp = vel_y_tmp, vel_y
    vel_z, vel_z_tmp = vel_z_tmp, vel_z

    # 4. Vorticity Confinement
    # (Compute curl, normalize gradient, update velocity - omitted for brevity, matches S3)

    # 5. Project
    div = [0.0] * (res * res * res)
    for_all_cells(lambda i, j, k: div.__setitem__((i,j,k), -h/3 * (
        (vel_x[_I(i+1,j,k)] - vel_x[_I(i-1,j,k)]) +
        (vel_y[_I(i,j+1,k)] - vel_y[_I(i,j-1,k)]) +
        (vel_z[_I(i,j,k+1)] - vel_z[_I(i,j,k-1)])
    )))
    pressure = [0.0] * (res * res * res)
    for _ in range(20):
        for_all_cells(lambda i, j, k: pressure.__setitem__((i,j,k), (
            div[_I(i,j,k)] +
            pressure[_I(i-1,j,k)] + pressure[_I(i+1,j,k)] +
            pressure[_I(i,j-1,k)] + pressure[_I(i,j+1,k)] +
            pressure[_I(i,j,k-1)] + pressure[_I(i,j,k+1)]
        ) / 6.0))
        enforce_boundary(pressure)
    for_all_cells(lambda i, j, k: (
        vel_x.__setitem__((i,j,k), vel_x[_I(i,j,k)] - (pressure[_I(i+1,j,k)] - pressure[_I(i-1,j,k)]) / (3 * h)),
        vel_y.__setitem__((i,j,k), vel_y[_I(i,j,k)] - (pressure[_I(i,j+1,k)] - pressure[_I(i,j-1,k)]) / (3 * h)),
        vel_z.__setitem__((i,j,k), vel_z[_I(i,j,k)] - (pressure[_I(i,j,k+1)] - pressure[_I(i,j,k-1)]) / (3 * h))
    ))
```

## Subtopics

### [Free-Slip Boundary Condition Enforcement](7908-free-slip-boundary-condition-enforcement.md)
Enforces free-slip boundaries for voxelized solids by matching normal velocity to the solid and allowing tangential slip, preventing mass leakage. It differs from no-slip by retaining tangential velocity and from static handling by updating obstacle velocity fields and modifying the pressure solver.

### [Projection Method](8336-projection-method.md)
Enforces incompressibility by subtracting the pressure gradient from the velocity field to ensure it is divergence-free. It serves as the incompressibility enforcement step within the Stable Fluids framework [G].

### [Operator Splitting for Fluid Dynamics](12465-operator-splitting-for-fluid-dynamics.md)
Decomposes Navier-Stokes equations into sequential sub-steps (advection, force application, pressure projection) to facilitate numerical integration. It sets itself apart from the parent by explicitly structuring time integration into these three distinct phases.

### [GPU-based Eulerian Fluid Solver](14187-gpu-based-eulerian-fluid-solver.md)
Simulates and renders volumetrics at VR resolutions using operator splitting and a custom injection kernel. It distinguishes itself by integrating a geometric multigrid pressure solver optimized for half-precision 3D textures, enabling interactive frame rates on consumer hardware.

### Lagrangian Advection
A method to advect fluid by moving particles according to their velocities, binding physical quantities to particles [S5, unofficial]. It moves particles based on average velocity over the time step and applies forces/projection to get final velocities [S5, unofficial].

### Timeless Advection
Adds motion to static volumes by advecting density through a non-divergent velocity field, independent of history [S6]. It requires processing the velocity field to be non-divergent to preserve volume and applies velocity strength as a function of time [S6].

## Operating characteristics
- **Time Complexity:** $O(N^3)$ per frame, dominated by the iterative solvers (Gauss-Seidel/Jacobi) which run for a fixed number of iterations (e.g., 20) [S3, unofficial].
- **Memory Complexity:** $O(N^3)$ for storing velocity and density fields in 3D textures [S4, unofficial].
- **Performance:** Enables real-time simulation on graphics hardware by leveraging GPU parallelism for grid updates [S4, unofficial].
- **Strengths:** Unconditionally stable with large time steps; simple implementation on GPU via 3D textures; visually appealing for smoke/gas [S1, unofficial][S2][S4, unofficial].
- **Limitations:** Semi-Lagrangian advection causes mass dissipation, making it unsuitable for precise liquid simulation without correction [S1, S4, unofficial]. Numerical smoothing reduces detail [S4, unofficial]. Too few Jacobi iterations cause volume loss in liquids [S4, unofficial].
- **When to use:** Real-time smoke, gas, and cloud simulation where visual quality is prioritized over physical accuracy [S1, unofficial][S2].
- **When not to use:** Precise liquid simulation requiring mass conservation or high-fidelity detail [S1, S4, unofficial].

## Background
Stable Fluids was introduced by Jos Stam in 1999 as an unconditionally stable model for fluid simulation using semi-Lagrangian advection [S1, unofficial][S2]. It was designed for visual effects, prioritizing stability and aesthetic quality over engineering precision [S1, unofficial]. The method has become the basis for numerous grid-based fluid simulations in computer graphics over the last two decades, including cloud and smoke rendering [S2]. GPU implementations, such as those by Harris (2004) and in GPU Gems 3, adapted the method for real-time rendering using 3D textures and pixel shaders [S4, unofficial].

## Sources
[S1] Efficient computation and rendering of smoke animation, http://hdl.handle.net/2346/16985, fetched 2026-10-26 (unofficial)
[S2] A survey of modeling, rendering and animation of clouds in computer graphics, https://doi.org/10.1007/s00371-020-01953-y, fetched 2026-10-26
[S3] nevermoe/SmokeSimulation, https://github.com/nevermoe/SmokeSimulation, fetched 2026-10-26 (unofficial)
[S4] PDF Real-Time Simulation and Rendering of 3D Fluids, https://wo1fsea.github.io/files/About_NavMesh/P5_GPU_Gems_3_Real-Time_Simulation_and_Rendering_of_3D_Fluids.pdf, fetched 2026-10-27 (unofficial)
[S5] Inferring Fluid Dynamics via Inverse Rendering, https://doi.org/10.48550/arxiv.2304.04446, fetched 2026-10-26 (unofficial)
[S6] Wrangling a gas giant for jupiter ascending, https://doi.org/10.1145/2775280.2792557, fetched 2026-10-29
