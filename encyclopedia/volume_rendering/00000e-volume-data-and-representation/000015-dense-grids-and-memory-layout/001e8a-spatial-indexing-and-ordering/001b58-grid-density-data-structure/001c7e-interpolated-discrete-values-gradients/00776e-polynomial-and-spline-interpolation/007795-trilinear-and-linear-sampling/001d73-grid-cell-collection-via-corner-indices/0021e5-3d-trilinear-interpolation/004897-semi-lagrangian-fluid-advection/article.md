# Semi-Lagrangian Fluid Advection

Also called: Advection in Eulerian View, Backtracing, Semi-Lagrangian Advection

## Overview
Semi-Lagrangian Fluid Advection is a method to advect physical quantities (volume and velocity) on a fixed Eulerian grid by back-tracing from the current grid center to the previous time step using the velocity field, then interpolating the value [S1, S3, unofficial]. It solves the problem of updating scalar and vector fields on a static grid without requiring complex particle tracking or remeshing [G]. It sets itself apart from Lagrangian methods by maintaining a fixed spatial domain, and from pure Eulerian finite-difference schemes by being unconditionally stable for large time steps, relying on interpolation to handle transport [S1, S3, unofficial].

## How it works
**Inputs:**
*   Current grid dimensions: $W \times H \times D$ (width, height, depth) [S2, unofficial].
*   Previous time step fields: Volume field $V_{t-1}$, Velocity field $U_{t-1}$ (comprising $u, v, w$ components) [S1, unofficial].
*   Time step size: $\Delta t$ (referred to as `gGridFluidStep.y` in implementation notes) [S3, unofficial].
*   Grid step size (cell size): $h$ (referred to as `gGridFluidStep.x` in implementation notes) [S3, unofficial].
*   Boundary type flags: `gGridFluidCellTypes` indicating active/inactive cells [S3, unofficial].

**Outputs:**
*   Updated Volume field $V_t$ [S3, unofficial].
*   Updated Velocity field $U_t$ (before pressure projection) [S1, unofficial].

**Data Structures:**
*   Fluid data is stored in a 1D flat array (e.g., `std::vector<float>`) [S2, unofficial].
*   Index calculation for coordinate $(x, y, z)$:
    $$ \text{index} = z \cdot (W \cdot H) + y \cdot W + x $$
*   Coordinates are assumed to be cell-centered [S3, unofficial]. The world position of a cell center $(x, y, z)$ is:
    $$ \mathbf{p}_t = (x + 0.5, y + 0.5, z + 0.5) \cdot h $$

**Algorithm Steps:**

1.  **Thread Dispatch:** Map compute threads to grid cells $(x, y, z)$ [S3, unofficial].
2.  **Boundary/Type Check:** If the cell is outside the fluid domain or `gGridFluidCellTypes[index] != 0` (indicating a non-fluid or static type), skip processing and write $0.0$ to the output scalar $V_t[\text{index}]$ [S3, unofficial].
3.  **World Position Calculation:** Calculate the world coordinates of the current cell center:
    $$ \mathbf{p}_t = (x + 0.5, y + 0.5, z + 0.5) \cdot h $$
4.  **Velocity Sampling at Center:** Sample the velocity vector $\mathbf{u}_{center}$ at $\mathbf{p}_t$ using trilinear interpolation of the $u, v, w$ grids [S3, unofficial].
5.  **Midpoint Position:** Calculate the midpoint position by stepping back half a time step from $\mathbf{p}_t$ using the center velocity:
    $$ \mathbf{p}_{mid} = \mathbf{p}_t - 0.5 \cdot \Delta t \cdot \mathbf{u}_{center} $$
6.  **Velocity Sampling at Midpoint:** Sample the velocity vector $\mathbf{u}_{mid}$ at $\mathbf{p}_{mid}$ using trilinear interpolation [S3, unofficial].
7.  **Back-tracing (Source Position):** Calculate the final source position $\mathbf{p}_{source}$ at time $t-1$ by stepping back a full time step from the cell center using the midpoint velocity:
    $$ \mathbf{p}_{source} = \mathbf{p}_t - \Delta t \cdot \mathbf{u}_{mid} $$
8.  **Volume Advection:** Sample the volume field $V_{t-1}$ at $\mathbf{p}_{source}$ using trilinear interpolation and assign it to $V_t[\text{index}]$ [S3, unofficial].
9.  **Velocity Advection:** Advect the velocity components similarly by sampling each component of $U_{t-1}$ at $\mathbf{p}_{source}$ using trilinear interpolation and assigning to $U_t$ [S1, unofficial].
10. **Post-Processing:** Apply external forces and pressure projection to the advected velocities to ensure the velocity field is divergence-free (incompressible) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def semi_lagrangian_advection(V_t_minus_1, U_t_minus_1, W, H, D, h, dt, cell_types):
    """
    Advects volume and velocity fields using semi-Lagrangian method.
    V_t_minus_1: 1D array of size W*H*D, volume field at t-1
    U_t_minus_1: tuple of 3 arrays (u, v, w) of size W*H*D, velocity components at t-1
    W, H, D: Grid dimensions
    h: Cell size (grid step)
    dt: Time step size
    cell_types: 1D array indicating cell types (0 = fluid, != 0 = skip)
    """
    V_t = [0.0] * (W * H * D)
    U_t_u = [0.0] * (W * H * D)
    U_t_v = [0.0] * (W * H * D)
    U_t_w = [0.0] * (W * H * D)

    def idx(x, y, z):
        return z * (W * H) + y * W + x

    def clamp(val, min_val, max_val):
        return max(min_val, min(val, max_val))

    def trilinear_interpolate(field, x, y, z):
        x0 = int(x); x1 = x0 + 1
        y0 = int(y); y1 = y0 + 1
        z0 = int(z); z1 = z0 + 1
        sx = x - x0; sy = y - y0; sz = z - z0
        
        def get_val(ix, iy, iz):
            return field[clamp(iz, 0, D-1) * (W * H) + clamp(iy, 0, H-1) * W + clamp(ix, 0, W-1)]
            
        c000 = get_val(x0, y0, z0); c100 = get_val(x1, y0, z0)
        c010 = get_val(x0, y1, z0); c110 = get_val(x1, y1, z0)
        c001 = get_val(x0, y0, z1); c101 = get_val(x1, y0, z1)
        c011 = get_val(x0, y1, z1); c111 = get_val(x1, y1, z1)
        
        c00 = c000 + sx * (c100 - c000); c01 = c010 + sx * (c110 - c010)
        c10 = c001 + sx * (c101 - c001); c11 = c011 + sx * (c111 - c011)
        c0 = c00 + sy * (c01 - c00); c1 = c10 + sy * (c11 - c10)
        return c0 + sz * (c1 - c0)

    for z in range(D):
        for y in range(H):
            for x in range(W):
                i = idx(x, y, z)
                if cell_types[i] != 0:
                    V_t[i] = 0.0
                    continue

                px = (x + 0.5) * h
                py = (y + 0.5) * h
                pz = (z + 0.5) * h

                u_curr = trilinear_interpolate(U_t_minus_1[0], px, py, pz)
                v_curr = trilinear_interpolate(U_t_minus_1[1], px, py, pz)
                w_curr = trilinear_interpolate(U_t_minus_1[2], px, py, pz)

                p_mid_x = px - 0.5 * dt * u_curr
                p_mid_y = py - 0.5 * dt * v_curr
                p_mid_z = pz - 0.5 * dt * w_curr

                u_mid = trilinear_interpolate(U_t_minus_1[0], p_mid_x, p_mid_y, p_mid_z)
                v_mid = trilinear_interpolate(U_t_minus_1[1], p_mid_x, p_mid_y, p_mid_z)
                w_mid = trilinear_interpolate(U_t_minus_1[2], p_mid_x, p_mid_y, p_mid_z)

                source_x = px - dt * u_mid
                source_y = py - dt * v_mid
                source_z = pz - dt * w_mid

                V_t[i] = trilinear_interpolate(V_t_minus_1, source_x, source_y, source_z)
                U_t_u[i] = trilinear_interpolate(U_t_minus_1[0], source_x, source_y, source_z)
                U_t_v[i] = trilinear_interpolate(U_t_minus_1[1], source_x, source_y, source_z)
                U_t_w[i] = trilinear_interpolate(U_t_minus_1[2], source_x, source_y, source_z)

    return V_t, (U_t_u, U_t_v, U_t_w)
```

**Parameters:**
*   $\Delta t$: Time step size. Typical values depend on the CFL condition, but semi-Lagrangian methods allow larger steps than explicit Eulerian schemes [G].
*   $h$: Grid cell size.
*   `gGridFluidStep`: Implementation-specific naming for step sizes where `x` denotes cell size and `y` denotes time step [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** When sampling near grid edges, coordinates may fall outside $[0, W-1] \times [0, H-1] \times [0, D-1]$ [S2, unofficial]. The implementation uses clamping: $x = \text{clamp}(x, 0, W-1)$ [S2, unofficial].
*   **Cell Types:** Cells marked with non-zero types in `gGridFluidCellTypes` are skipped and written as 0.0 [S3, unofficial].
*   **Velocity Averaging:** The velocity field $u_{t-1}$ represents the average velocity over the interval $(t-1) \to t$ [S1, unofficial]. Using the midpoint velocity improves accuracy compared to using the velocity at the start or end of the step [G].

## Subtopics

### Level Set Tracking with Dynamic Narrow Band
Implicit representation of a flame front as the zero contour of a signed-distance field $\phi$, stored on a narrow band of active voxels around the interface [S4, unofficial]. Each timestep performs four steps: (i) dilate the band so the next advect has source voxels to read from, (ii) semi-Lagrangian advects $\phi$ along the flame-front velocity, (iii) reinitializes $\phi$ inside the band with a few iterations of a WENO-discretized Hamilton–Jacobi update, and (iv) prunes voxels whose $|\phi|$ has grown past a band-width threshold [S4, unofficial]. The Eikonal equation is iteratively solved over the sparse narrow band using a stencil operation that visits $\pm 3$ voxels in each of the 3 cardinal directions, for a total of 18 adjacent voxel visits in addition to the one central voxel visit [S4, unofficial]. The WENO scheme is described as both computationally and arithmetically complex, achieving optimally fifth-order accuracy [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of grid cells, as each cell is processed once with a constant number of interpolations [G].
*   **Memory Complexity:** $O(N)$ for storing the fields [G].
*   **Stability:** Unconditionally stable for advection, allowing larger time steps than explicit methods [S1, unofficial].
*   **Accuracy:** First-order accurate in time if using simple back-tracing, but improved by midpoint velocity sampling [S3, unofficial]. Spatial accuracy depends on the interpolation scheme (trilinear is first-order) [S1, unofficial].
*   **Strengths:** Simple to implement, stable, efficient on GPUs due to regular memory access patterns [G].
*   **Limitations:** Numerical diffusion can smooth out sharp features over time. Requires careful handling of boundary conditions [S2, unofficial].
*   **When to use:** Suitable for large-scale fluid simulations where stability is more critical than high-fidelity preservation of sharp interfaces, or when used in conjunction with reinitialization steps (as in level set methods) [G].

## Background
The semi-Lagrangian method is a standard technique in computational fluid dynamics for advecting quantities on Eulerian grids [G]. In the context of volume rendering and inverse rendering, it is used to simulate fluid dynamics that drive the visual appearance of fluids [S1, unofficial]. The use of narrow bands and WENO schemes for level set advection is described in recent work on dynamic GPU sparse grids [S4, unofficial].

## Sources
[S1] Inferring Fluid Dynamics via Inverse Rendering, https://doi.org/10.48550/arxiv.2304.04446, fetched 2026-10-26 (unofficial)
[S2] tzhazuma/Fluid_simulation, https://github.com/tzhazuma/Fluid_simulation, fetched 2026-10-26 (unofficial)
[S3] HiroSakuraba/destructible-voxel-engine, https://github.com/HiroSakuraba/destructible-voxel-engine, fetched 2026-10-28 (unofficial)
[S4] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
