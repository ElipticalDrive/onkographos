# Semi-Lagrangian Fluid Advection

Also called: Advection in Eulerian View, Backtracing, Semi-Lagrangian Advection

## Overview
Semi-Lagrangian Fluid Advection is a method to advect physical quantities (volume and velocity) on a fixed Eulerian grid by back-tracing from the current grid center to the previous time step using the velocity field, then interpolating the value [S1, S3, unofficial]. It solves the problem of updating scalar and vector fields on a static grid without requiring complex particle tracking or remeshing. It sets itself apart from Lagrangian methods by maintaining a fixed spatial domain, and from pure Eulerian finite-difference schemes by being unconditionally stable for large time steps, relying on the interpolation step (specifically [3D Trilinear Interpolation](2613-3d-trilinear-interpolation.md)) to handle the transport [S1, unofficial].

## How it works
**Inputs:**
*   Current grid dimensions: $W \times H \times D$ (width, height, depth).
*   Previous time step fields: Volume field $V_{t-1}$, Velocity field $U_{t-1}$ (comprising $u, v, w$ components).
*   Time step size: $\Delta t$ (referred to as `gGridFluidStep.y` in implementation notes).
*   Grid step size (cell size): $h$ (referred to as `gGridFluidStep.x` in implementation notes).
*   Boundary type flags: `gGridFluidCellTypes` indicating active/inactive cells.

**Outputs:**
*   Updated Volume field $V_t$.
*   Updated Velocity field $U_t$ (before pressure projection).

**Data Structures:**
*   Fluid data is stored in a 1D `std::vector<float>` (or equivalent flat array) [S2, unofficial].
*   Index calculation for coordinate $(x, y, z)$:
    $$ \text{index} = z \cdot (W \cdot H) + y \cdot W + x $$
*   Coordinates are assumed to be cell-centered. The world position of a cell center $(x, y, z)$ is:
    $$ \text{worldPosition} = (x + 0.5, y + 0.5, z + 0.5) \cdot h $$

**Algorithm Steps:**

1.  **Thread Dispatch:** Map compute threads to grid cells $(x, y, z)$.
2.  **Boundary/Type Check:** If the cell is outside the fluid domain or `gGridFluidCellTypes[index] != 0` (indicating a non-fluid or static type), skip processing and write $0.0$ to the output scalar $V_t[\text{index}]$ [S3, unofficial].
3.  **World Position Calculation:** Calculate the world coordinates of the current cell center:
    $$ \mathbf{p}_t = (x + 0.5, y + 0.5, z + 0.5) \cdot h $$
4.  **Velocity Sampling:** Sample the velocity vector $\mathbf{u}_{mid}$ at the midpoint of the time step. This is done by back-tracing half a time step from $\mathbf{p}_t$ using the velocity at $\mathbf{p}_t$ (or an initial estimate), then sampling the velocity field $U_{t-1}$ at that midpoint [S3, unofficial].
    *   First, estimate the source for the midpoint:
        $$ \mathbf{p}_{mid\_est} = \mathbf{p}_t - 0.5 \cdot \Delta t \cdot \mathbf{u}_{t}(\mathbf{p}_t) $$
        *Note: In practice, $\mathbf{u}_{t}(\mathbf{p}_t)$ is often approximated by the velocity at the current cell center from the previous step or an intermediate solve. The source [S3, unofficial] specifies calculating the midpoint position by stepping back half a time step.*
    *   Sample the velocity at this estimated midpoint position $\mathbf{p}_{mid\_est}$ using trilinear interpolation of the $u, v, w$ grids:
        $$ \mathbf{u}_{mid} = \text{TrilinearInterpolate}(U_{t-1}, \mathbf{p}_{mid\_est}) $$
5.  **Back-tracing (Source Position):** Calculate the final source position $\mathbf{p}_{source}$ at time $t-1$ by stepping back a full time step from the cell center using the midpoint velocity [S3, unofficial]:
    $$ \mathbf{p}_{source} = \mathbf{p}_t - \Delta t \cdot \mathbf{u}_{mid} $$
6.  **Volume Advection:** Sample the volume field $V_{t-1}$ at $\mathbf{p}_{source}$ using trilinear interpolation and assign it to $V_t[\text{index}]$ [S1, S3, unofficial]:
    $$ V_t[\text{index}] = \text{TrilinearInterpolate}(V_{t-1}, \mathbf{p}_{source}) $$
7.  **Velocity Advection:** Similarly, advect the velocity components. For each component ($u, v, w$), sample the respective grid at $\mathbf{p}_{source}$ using trilinear interpolation and assign to $U_t$ [S1, S3, unofficial].
    $$ U_t[\text{index}] = \text{TrilinearInterpolate}(U_{t-1}, \mathbf{p}_{source}) $$
8.  **Post-Processing:** Apply external forces and pressure projection to the advected velocities to ensure the velocity field is divergence-free (incompressible) [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def semi_lagrangian_advection(V_t_minus_1, U_t_minus_1, W, H, D, h, dt, cell_types):
    """
    Advects volume and velocity fields using semi-Lagrangian method.
    V_t_minus_1: 1D array of size W*H*D, volume field at t-1
    U_t_minus_1: 3 arrays (u, v, w) of size W*H*D, velocity components at t-1
    W, H, D: Grid dimensions
    h: Cell size (grid step)
    dt: Time step size
    cell_types: 1D array indicating cell types (0 = fluid, != 0 = skip)
    """
    V_t = [0.0] * (W * H * D)
    U_t_u = [0.0] * (W * H * D)
    U_t_v = [0.0] * (W * H * D)
    U_t_w = [0.0] * (W * H * D)

    # Helper to convert 3D coord to 1D index
    def idx(x, y, z):
        return z * (W * H) + y * W + x

    # Helper for trilinear interpolation with clamping
    def sample_scalar(field, x, y, z):
        # Clamp coordinates to valid range [0, W-1], [0, H-1], [0, D-1]
        x = clamp(x, 0, W - 1)
        y = clamp(y, 0, H - 1)
        z = clamp(z, 0, D - 1)
        return trilinear_interpolate(field, x, y, z, W, H, D)

    def sample_velocity_component(field, x, y, z):
        return sample_scalar(field, x, y, z)

    for z in range(D):
        for y in range(H):
            for x in range(W):
                i = idx(x, y, z)

                # Step 2: Boundary/Type Check
                if cell_types[i] != 0:
                    V_t[i] = 0.0
                    continue

                # Step 3: World Position
                px = (x + 0.5) * h
                py = (y + 0.5) * h
                pz = (z + 0.5) * h
                p_t = (px, py, pz)

                # Step 4: Velocity Sampling at Midpoint
                # Estimate midpoint position by stepping back half dt from current pos
                # Initial velocity estimate at p_t
                u_curr = sample_velocity_component(U_t_minus_1[0], px, py, pz)
                v_curr = sample_velocity_component(U_t_minus_1[1], px, py, pz)
                w_curr = sample_velocity_component(U_t_minus_1[2], px, py, pz)
                
                p_mid_est_x = px - 0.5 * dt * u_curr
                p_mid_est_y = py - 0.5 * dt * v_curr
                p_mid_est_z = pz - 0.5 * dt * w_curr
                
                # Sample velocity at midpoint
                u_mid = sample_velocity_component(U_t_minus_1[0], p_mid_est_x, p_mid_est_y, p_mid_est_z)
                v_mid = sample_velocity_component(U_t_minus_1[1], p_mid_est_x, p_mid_est_y, p_mid_est_z)
                w_mid = sample_velocity_component(U_t_minus_1[2], p_mid_est_x, p_mid_est_y, p_mid_est_z)

                # Step 5: Back-tracing (Source Position)
                source_x = px - dt * u_mid
                source_y = py - dt * v_mid
                source_z = pz - dt * w_mid

                # Step 6: Volume Advection
                V_t[i] = sample_scalar(V_t_minus_1, source_x, source_y, source_z)

                # Step 7: Velocity Advection
                U_t_u[i] = sample_velocity_component(U_t_minus_1[0], source_x, source_y, source_z)
                U_t_v[i] = sample_velocity_component(U_t_minus_1[1], source_x, source_y, source_z)
                U_t_w[i] = sample_velocity_component(U_t_minus_1[2], source_x, source_y, source_z)

    # Step 8: Post-processing (Pressure Projection) would be called externally
    return V_t, (U_t_u, U_t_v, U_t_w)

def trilinear_interpolate(field, x, y, z, W, H, D):
    # Get integer coordinates
    x0 = int(x)
    y0 = int(y)
    z0 = int(z)
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1
    
    # Fractional parts
    sx = x - x0
    sy = y - y0
    sz = z - z0
    
    # Helper to get value with clamping
    def get_val(ix, iy, iz):
        ix = clamp(ix, 0, W - 1)
        iy = clamp(iy, 0, H - 1)
        iz = clamp(iz, 0, D - 1)
        return field[iz * (W * H) + iy * W + ix]

    c000 = get_val(x0, y0, z0)
    c100 = get_val(x1, y0, z0)
    c010 = get_val(x0, y1, z0)
    c110 = get_val(x1, y1, z0)
    c001 = get_val(x0, y0, z1)
    c101 = get_val(x1, y0, z1)
    c011 = get_val(x0, y1, z1)
    c111 = get_val(x1, y1, z1)
    
    # Lerp along x
    c00 = lerp(c000, c100, sx)
    c01 = lerp(c010, c110, sx)
    c10 = lerp(c001, c101, sx)
    c11 = lerp(c011, c111, sx)
    
    # Lerp along y
    c0 = lerp(c00, c01, sy)
    c1 = lerp(c10, c11, sy)
    
    # Lerp along z
    return lerp(c0, c1, sz)

def lerp(a, b, t):
    return a + t * (b - a)

def clamp(val, min_val, max_val):
    if val < min_val: return min_val
    if val > max_val: return max_val
    return val
```

**Parameters:**
*   $\Delta t$: Time step size. Typical values depend on the CFL condition, but semi-Lagrangian methods allow larger steps than explicit Eulerian schemes.
*   $h$: Grid cell size.
*   `gGridFluidStep`: Implementation-specific structure containing step sizes [S3, unofficial].

**Edge Cases and Pitfalls:**
*   **Boundary Conditions:** When sampling near grid edges, coordinates may fall outside $[0, W-1] \times [0, H-1] \times [0, D-1]$. The implementation uses clamping: $x = \text{clamp}(x, 0, W-1)$ [S2, unofficial].
*   **Cell Types:** Cells marked with non-zero types in `gGridFluidCellTypes` are skipped and written as 0.0 [S3, unofficial].
*   **Velocity Averaging:** The velocity field $u_{t-1}$ represents the average velocity over the interval $(t-1) \to t$ [S1, unofficial]. Using the midpoint velocity improves accuracy compared to using the velocity at the start or end of the step.

## Subtopics

### Level Set Tracking with Dynamic Narrow Band
Implicit representation of a flame front as the zero contour of a signed-distance field $\phi$, stored on a narrow band of active voxels around the interface [S4, unofficial]. Each timestep performs four steps: (i) dilate the band so the next advect has source voxels to read from, (ii) semi-Lagrangian advects $\phi$ along the flame-front velocity, (iii) reinitializes $\phi$ inside the band with a few iterations of a WENO-discretized Hamilton–Jacobi update, and (iv) prunes voxels whose $|\phi|$ has grown past a band-width threshold [S4, unofficial]. The Eikonal equation is iteratively solved over the sparse narrow band using a stencil operation that visits $\pm 3$ voxels in each of the 3 cardinal directions, for a total of 18 adjacent voxel visits in addition to the one central voxel visit [S4, unofficial]. The WENO scheme is described as both computationally and arithmetically complex, achieving optimally fifth-order accuracy [S4, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of grid cells, as each cell is processed once with a constant number of interpolations.
*   **Memory Complexity:** $O(N)$ for storing the fields.
*   **Stability:** Unconditionally stable for advection, allowing larger time steps than explicit methods [S1, unofficial].
*   **Accuracy:** First-order accurate in time if using simple back-tracing, but improved by midpoint velocity sampling [S3, unofficial]. Spatial accuracy depends on the interpolation scheme (trilinear is first-order).
*   **Strengths:** Simple to implement, stable, efficient on GPUs due to regular memory access patterns.
*   **Limitations:** Numerical diffusion can smooth out sharp features over time. Requires careful handling of boundary conditions.
*   **When to use:** Suitable for large-scale fluid simulations where stability is more critical than high-fidelity preservation of sharp interfaces, or when used in conjunction with reinitialization steps (as in level set methods).

## Background
The semi-Lagrangian method is a standard technique in computational fluid dynamics for advecting quantities on Eulerian grids. It was popularized for its stability and ease of implementation. In the context of volume rendering and inverse rendering, it is used to simulate fluid dynamics that drive the visual appearance of fluids [S1, unofficial]. The specific implementation details provided here are derived from recent research in inverse rendering of fluids [S1, unofficial] and open-source fluid simulation projects [S2, S3, unofficial]. The use of narrow bands and WENO schemes for level set advection is described in recent work on dynamic GPU sparse grids [S4, unofficial].

## Sources
[S1] Inferring Fluid Dynamics via Inverse Rendering, https://doi.org/10.48550/arxiv.2304.04446, fetched 2026-10-26 (unofficial)
[S2] tzhazuma/Fluid_simulation, https://github.com/tzhazuma/Fluid_simulation, fetched 2026-10-26 (unofficial)
[S3] HiroSakuraba/destructible-voxel-engine, https://github.com/HiroSakuraba/destructible-voxel-engine, fetched 2026-10-28 (unofficial)
[S4] Dynamic GPU Sparse Grids and Voxel-sequential ..., https://research.nvidia.com/labs/prl/sifakis2026dynamic/dynamic_grids.pdf, fetched 2026-10-29 (unofficial)
