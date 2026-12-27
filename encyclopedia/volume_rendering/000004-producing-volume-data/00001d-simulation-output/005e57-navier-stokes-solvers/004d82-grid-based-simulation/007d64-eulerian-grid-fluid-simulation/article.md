# Eulerian Grid Fluid Simulation

Also called: Volumetric Fluid Simulation (Eulerian Grid), grid-based fluid solver

## Overview
This method implements a GPU-accelerated Eulerian fluid simulation that advects velocity, density, and vorticity on a structured 3D grid using finite differences for curl and vorticity confinement [S1, unofficial]. It couples an external noise-based force field with emitter logic to generate volumetric data [S1, unofficial]. It is distinguished from general Navier-Stokes solvers by its specific implementation of vorticity confinement to preserve rotational energy and its use of a unified `vec4` buffer for state storage, optimized for direct rendering pipelines [S1, unofficial].

## How it works
**Inputs and Outputs:**
The simulation operates on a cubic grid of resolution $N \times N \times N$ (denoted as `p_n`) [S1, unofficial].
*   **Input State:** A buffer `b_field` of size $N^3$ containing `vec4<f32>` values [S1, unofficial]. Components are $(u, v, w, \rho)$ representing velocity components and density [S1, unofficial]. A separate buffer `b_curls` of size $N^3$ containing `vec4<f32>` stores curl data (only the `.w` component is actively used for magnitude calculation in the core loop) [S1, unofficial].
*   **Parameters:** Time step $dt$, simulation time $t$, grid size $N$, vorticity strength, buoyancy, and emitter parameters [S1, unofficial].
*   **Output State:** An updated `b_output` buffer of size $N^3$ with the same layout [S1, unofficial].

**Data Structures:**
The primary state vector $\mathbf{V}_i$ at linear index $i$ is a `vec4<f32>`:
*   $\mathbf{V}_i.x$: Velocity $u$ (x-component)
*   $\mathbf{V}_i.y$: Velocity $v$ (y-component)
*   $\mathbf{V}_i.z$: Velocity $w$ (z-component)
*   $\mathbf{V}_i.w$: Density $\rho$

The grid coordinate $(x, y, z)$ is mapped to linear index $i$ using clamped boundary indexing:
$$ i = \text{clamp}(z, 0, N-1) \cdot N^2 + \text{clamp}(y, 0, N-1) \cdot N + \text{clamp}(x, 0, N-1) $$
where $\text{clamp}(v, min, max) = \max(min, \min(max, v))$ [S1, unofficial].

**Algorithm Steps:**
Each thread processes one grid cell. The following steps are performed per time step:

1.  **Index Decomposition:** Compute linear thread index $i$. If $i \ge N^3$, terminate. Decompose $i$ into integer coordinates $(x, y, z)$ using modulo and division by $N$ [S1, unofficial].
2.  **State Loading:** Load $\mathbf{V} = \text{b\_field}[i]$ and curl data $\mathbf{C} = \text{b\_curls}[i]$ [S1, unofficial].
3.  **Vorticity Confinement:**
    *   Compute the curl vector $\mathbf{c} = (c_x, c_y, c_z)$ using central differences on the curl buffer's `.w` component relative to neighbors in x, y, and z directions [S1, unofficial].
    *   Normalize $\mathbf{c}$: $\mathbf{\hat{c}} = \mathbf{c} / \max(0.0001, \|\mathbf{c}\|)$ [S1, unofficial].
    *   Calculate vorticity strength $\sigma = \text{vorticity\_param}(t) \cdot dt$ [S1, unofficial].
    *   Update velocity: $\mathbf{V}.xyz \leftarrow \mathbf{V}.xyz + (\mathbf{\hat{c}} \times \mathbf{C}_{xyz}) \cdot \sigma$, where $\mathbf{C}_{xyz}$ are the raw x, y, z components from the curl buffer at the current cell [S1, unofficial].
4.  **External Force Application:**
    *   Map grid coordinates to physical space $(-2, 2)$: $x_{phys} = (\frac{x}{N} - 0.5) \cdot 4.0$ [S1, unofficial].
    *   Evaluate 3D noise-based force field $\mathbf{F}_{ext}$ using `f_node_2` [S1, unofficial]. This involves three offset noise evaluations with scale 2.7, speed 0.4, and strength 0.58 [S1, unofficial].
    *   Scale force application: $S_F = \frac{dt \cdot 45.0 \cdot \text{sat}(\rho) \cdot N}{64.0}$ [S1, unofficial].
    *   Update velocity: $\mathbf{V}.xyz \leftarrow \mathbf{V}.xyz + \mathbf{F}_{ext} \cdot S_F$ [S1, unofficial].
5.  **Buoyancy:**
    *   Evaluate buoyancy parameter $B = \text{buoyancy\_param}(t)$ [S1, unofficial].
    *   Update vertical velocity: $\mathbf{V}.y \leftarrow \mathbf{V}.y + \frac{dt \cdot B \cdot \rho \cdot 3.0 \cdot N}{64.0}$ [S1, unofficial].
6.  **Emitter Logic (Density & Lift):**
    *   Calculate emitter shape factor $S_E = \text{emitter\_shape}(x_{phys}, y_{phys}, z_{phys}, t) \cdot \text{sat}(\text{noise}(\dots) \cdot 3.5)$ [S1, unofficial].
    *   Calculate emission density puff $P = 0.6 + 0.4 \cdot \text{noise}(x_{phys} \cdot 7, y_{phys} \cdot 7 - t \cdot 1.2, z_{phys} \cdot 7)$ [S1, unofficial].
    *   Update density: $\rho \leftarrow \min(4.0, \rho + S_E \cdot P \cdot \text{emitter\_density\_param}(t) \cdot dt \cdot 4.0)$ [S1, unofficial].
    *   Apply emitter lift to vertical velocity: $\mathbf{V}.y \leftarrow \mathbf{V}.y + \frac{S_E \cdot dt \cdot \text{emitter\_lift\_param}(t) \cdot 22.0 \cdot N}{64.0}$ [S1, unofficial].
7.  **Dissipation and Boundary Conditions:**
    *   Apply global velocity damping: $\mathbf{V}.xyz \leftarrow \mathbf{V}.xyz \cdot 0.998$ [S1, unofficial].
    *   Apply density dissipation: $\rho \leftarrow \rho \cdot \exp(-dt \cdot \text{dissipation\_param}(t))$ [S1, unofficial].
    *   Apply boundary damping near edges: If any coordinate is within distance 2 of the boundary ($0$ or $N-1$), multiply $\rho$ by $0.85$ [S1, unofficial].
    *   Enforce zero velocity at boundaries: If $x \in \{0, N-1\}$, $\mathbf{V}.x = 0$. If $y \in \{0, N-1\}$, $\mathbf{V}.y = 0$. If $z \in \{0, N-1\}$, $\mathbf{V}.z = 0$ [S1, unofficial].
8.  **Output:** Write $\mathbf{V}$ to `b_output[i]` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def eulerian_grid_fluid_step(b_field, b_curls, b_output, N, dt, time):
    # Helper: clamp value between min and max
    def clamp(v, mn, mx):
        return max(mn, min(mx, v))

    # Helper: 3D hash function
    def f_hash3(x, y, z):
        v_h = (x * 374761393 + y * 668265263 + z * 2246822519)
        v_h = (v_h ^ (v_h >> 13)) * 1274126177
        return ((v_h ^ (v_h >> 16)) & 65535) / 65535.0

    # Helper: Smoothstep
    def smoothstep(t):
        return t * t * (3.0 - 2.0 * t)

    # Helper: Trilinear interpolation
    def f_mixf(a, b, t):
        return a + (b - a) * t

    # Helper: Saturate
    def f_sat(x):
        return max(0.0, min(1.0, x))

    # Helper: 3D Noise
    def f_noise3(x, y, z):
        ix, iy, iz = int(x) if x >= 0 else int(x) - 1, int(y) if y >= 0 else int(y) - 1, int(z) if z >= 0 else int(z) - 1
        fx, fy, fz = x - int(x), y - int(y), z - int(z)
        sx, sy, sz = smoothstep(fx), smoothstep(fy), smoothstep(fz)
        
        q0 = f_mixf(f_hash3(ix, iy, iz), f_hash3(ix+1, iy, iz), sx)
        q1 = f_mixf(f_hash3(ix, iy+1, iz), f_hash3(ix+1, iy+1, iz), sx)
        q2 = f_mixf(f_hash3(ix, iy, iz+1), f_hash3(ix+1, iy, iz+1), sx)
        q3 = f_mixf(f_hash3(ix, iy+1, iz+1), f_hash3(ix+1, iy+1, iz+1), sx)
        
        return f_mixf(f_mixf(q0, q1, sy), f_mixf(q2, q3, sy), sz)

    # Helper: External Force Field (f_node_2)
    def f_external_force(x, y, z, t):
        scale = 2.7
        speed = 0.4
        strength = 0.58
        t_shift = t * speed
        
        nx = f_noise3(x * scale, y * scale - t_shift, z * scale) - 0.5
        ny = (f_noise3(x * scale + 19.0, y * scale - t_shift, z * scale + 8.0) - 0.5) * 0.3
        nz = f_noise3(x * scale + 33.0, y * scale - t_shift, z * scale + 12.0) - 0.5
        
        return (nx, ny, nz) * strength

    # Helper: Emitter Shape (source calls f_node_0, implemented as simple mask [G])
    def f_emitter_shape(x, y, z, t):
        return 1.0 if (x*x + y*y + z*z) < 1.0 else 0.0

    # Helper: Linear index
    def get_index(x, y, z, n):
        return clamp(z, 0, n-1) * n * n + clamp(y, 0, n-1) * n + clamp(x, 0, n-1)

    # Simulation Parameters (from source)
    vorticity_strength = 3.0
    buoyancy_strength = 1.25
    emitter_lift = 0.65

    # Placeholder implementations for time-dependent source functions [S1, unofficial]
    def f_p_emitter_density(t): return 1.0
    def f_p_simulation_dissipation(t, *args): return 1.0

    for i in range(N * N * N):
        # Decompose index
        z = i // (N * N)
        rem = i % (N * N)
        y = rem // N
        x = rem % N

        # Load state
        V = b_field[i] # vec4: u, v, w, rho
        C = b_curls[i] # vec4: curl components, .w used for gradient

        # 1. Vorticity Confinement
        idx_xp = get_index(x+1, y, z, N)
        idx_xm = get_index(x-1, y, z, N)
        idx_yp = get_index(x, y+1, z, N)
        idx_ym = get_index(x, y-1, z, N)
        idx_zp = get_index(x, y, z+1, N)
        idx_zm = get_index(x, y, z-1, N)
        
        c_x = (b_curls[idx_xp].w - b_curls[idx_xm].w) / 2.0
        c_y = (b_curls[idx_yp].w - b_curls[idx_ym].w) / 2.0
        c_z = (b_curls[idx_zp].w - b_curls[idx_zm].w) / 2.0
        
        mag = (c_x*c_x + c_y*c_y + c_z*c_z) ** 0.5
        inv_mag = 1.0 / max(0.0001, mag)
        nx, ny, nz = c_x * inv_mag, c_y * inv_mag, c_z * inv_mag
        
        vort = vorticity_strength * dt
        V.x += (ny * C.z - nz * C.y) * vort
        V.y += (nz * C.x - nx * C.z) * vort
        V.z += (nx * C.y - ny * C.x) * vort

        # 2. External Force
        x_phys = ((x / N) - 0.5) * 4.0
        y_phys = ((y / N) - 0.5) * 4.0
        z_phys = ((z / N) - 0.5) * 4.0
        
        F_ext = f_external_force(x_phys, y_phys, z_phys, time)
        force_scale = (dt * 45.0 * f_sat(V.w) * N) / 64.0
        V.x += F_ext[0] * force_scale
        V.y += F_ext[1] * force_scale
        V.z += F_ext[2] * force_scale

        # 3. Buoyancy
        V.y += (dt * buoyancy_strength * V.w * 3.0 * N) / 64.0

        # 4. Emitter
        shape = f_emitter_shape(x_phys, y_phys, z_phys, time)
        puff_noise = f_noise3(x_phys*6 + 10, y_phys*6 - time, z_phys*6) - 0.22
        puff_factor = f_sat(puff_noise * 3.5)
        
        puff_density = 0.6 + 0.4 * f_noise3(x_phys*7, y_phys*7 - time*1.2, z_phys*7)
        
        emit_amount = shape * puff_factor * f_p_emitter_density(time) * dt * 4.0
        V.w = min(4.0, V.w + emit_amount)
        
        # Emitter Lift
        V.y += (shape * dt * emitter_lift * 22.0 * N) / 64.0

        # 5. Dissipation
        V.x *= 0.998
        V.y *= 0.998
        V.z *= 0.998
        V.w *= (2.718281828 ** (-dt * f_p_simulation_dissipation(time)))
        
        # Boundary Damping
        if x < 2 or x > N-3 or y < 2 or y > N-3 or z < 2 or z > N-3:
            V.w *= 0.85

        # 6. Boundary Conditions (Zero Velocity)
        if x == 0 or x == N-1:
            V.x = 0.0
        if y == 0 or y == N-1:
            V.y = 0.0
        if z == 0 or z == N-1:
            V.z = 0.0

        b_output[i] = V
```

## Operating characteristics
*   **Time Complexity:** $O(N^3)$ per time step, as each grid cell is processed by one thread [S1, unofficial].
*   **Memory Complexity:** $O(N^3)$ for the velocity/density buffer and $O(N^3)$ for the curl buffer [S1, unofficial].
*   **Performance:** Optimized for GPU execution via compute shaders (WGSL) [S1, unofficial]. Performance scales with the number of available compute units and memory bandwidth [S1, unofficial].
*   **Strengths:** Real-time capable on modern GPUs; vorticity confinement preserves fine-scale turbulent details that standard diffusion would dissipate; simple boundary handling via clamping and zero-velocity enforcement [S1, unofficial].
*   **Limitations:** Fixed grid resolution limits adaptability; explicit time stepping requires small $dt$ for stability (though damping helps); no explicit pressure projection step is shown in this specific kernel, suggesting it may be a simplified "smoke" solver or relies on external pressure solvers [S1, unofficial].
*   **When to use:** Real-time volumetric effects (smoke, fire, clouds) where visual plausibility is prioritized over strict physical conservation [S1, unofficial].
*   **When not to use:** Scientific simulations requiring strict incompressibility enforcement or high-accuracy conservation laws [S1, unofficial].

## Background
It is a GPU-based Eulerian fluid simulation implementation from the V2Cuda project, designed for real-time rendering pipelines [S1, unofficial]. The approach combines standard Eulerian advection with vorticity confinement to enhance turbulent fluid visuals [S1, unofficial].

## Sources
[S1] SamG-Coder/V2Cuda, https://github.com/SamG-Coder/V2Cuda, fetched 2026-11-04 (unofficial)
