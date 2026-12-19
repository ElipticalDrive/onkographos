# Position Based Fluids

Also called: Position-Based Dynamics Fluids

## Overview
Position Based Fluids (PBF) is a Lagrangian particle-based fluid simulation method that enforces incompressibility by correcting particle positions based on density constraints, allowing real-time simulation without meshing [S1, unofficial][S2]. It builds on [Particle-Based Simulation](17618-particle-based-simulation.md) and uses constraint projections to simulate fluid behavior [S2].

## How it works
**Inputs:** Particle positions $p_i$, velocities $v_i$, masses $m_i$, rest density $\rho_0$, smoothing radius $r$ (or $h$), time step $\Delta t$, and boundary definitions [S1, unofficial][S2].
**Outputs:** Updated particle positions $p_i$ and velocities $v_i$ [S1, unofficial].

**Data Structures:**
*   `positions`: Array of $N$ vectors, layout $[p_{0x}, p_{0y}, p_{0z}, p_{1x}, \dots]$.
*   `velocities`: Array of $N$ vectors, layout $[v_{0x}, v_{0y}, v_{0z}, v_{1x}, \dots]$.
*   `masses`: Array of $N$ floats, layout $[m_0, m_1, \dots]$.
*   `neighbor_list`: Spatial hash or grid mapping particle indices to neighbor indices [S1, unofficial].
*   `lambdas`: Array of $N$ floats for constraint multipliers, initialized to 0 [S1, unofficial].

**Kernel Functions:**
The cubic SPH kernel $W(p, r)$ and its gradient $\nabla_p W(p, r)$ are used for density estimation [S2]. Let $q = \|p\|/r$.
$$
W(p, r) = 
\begin{cases} 
\frac{8}{\pi r^3} (6q^2(q-1)+1) & 0 \le q \le 0.5 \\
\frac{16}{\pi r^3} (1-q)^3 & 0.5 < q \le 1 \\
0 & \text{otherwise}
\end{cases}
$$
$$
\nabla_p W(p, r) = 
\begin{cases} 
\frac{48}{\pi r^5} (3q-2)p & 0 \le \|p\|/r \le 0.5 \\
-\frac{48}{\pi r^5} q p & 0.5 < \|p\|/r \le 1 \\
0 & \text{otherwise}
\end{cases}
$$

**Algorithm Steps:**
1. **Initialization:** For each particle $i$ in range $N$: set `positions[i]` based on a grid scaled by $h \times 0.8$ and boundary offsets [S1, unofficial]; set `velocities[i]` to random values between $-2$ and $2$ [S1, unofficial]; set `masses[i]` to a constant value [S2].
2. **Simulation Loop:** Call `prologue()` [S1, unofficial]; loop `pbf_num_iters` times calling `substep()` [S1, unofficial]; call `epilogue()` [S1, unofficial].
3. **Density Constraint Correction (Substep):** For each particle $i$: initialize `pos_delta_i` to zero [S1, unofficial]; iterate over neighbors $p_j$ of particle $p_i$ [S1, unofficial]; if $p_j < 0$ break [S1, unofficial]; compute $\lambda_j$ from `lambdas` array [S1, unofficial]; compute $pos_{ji} = p_i - \text{positions}[p_j]$ [S1, unofficial]; compute $scorr_{ij} = \text{compute\_scorr}(pos_{ji})$ [S1, unofficial]; update `pos_delta_i` += $(\lambda_i + \lambda_j + scorr_{ij}) \times \text{spiky\_gradient}(pos_{ji}, h)$ [S1, unofficial]; finally divide `pos_delta_i` by $\rho_0$ [S1, unofficial].
4. **Apply Position Deltas:** For each particle $i$, update $\text{positions}[i] \leftarrow \text{positions}[i] + \text{pos\_delta}_i$ [S1, unofficial].
5. **Boundary Confinement:** For each particle $i$, update $\text{positions}[i] \leftarrow \text{confine\_position\_to\_boundary}(\text{positions}[i])$ [S1, unofficial].
6. **Velocity Update:** For each particle $i$, update $\text{velocities}[i] \leftarrow (\text{positions}[i] - \text{old\_positions}[i]) / \Delta t$ [S1, unofficial].
7. **Surface Tension (Optional Variant):** Surface particles are detected via occlusion estimation, where each particle is enclosed in a spherical screen and neighbors are projected; a particle is classified as surface if cumulative projection area is below a threshold [S2]. For surface particles: calculate normal $n_i = \text{normalize}(-\nabla_{p_i} C_{i\rho})$ [S2]; triangulate neighbors on the plane perpendicular to $n_i$ [S2]; enforce area constraint $C_{iA} = \sum_{t \in T(i)} \frac{1}{2} \|(p_{t2} - p_{t1}) \times (p_{t3} - p_{t1})\|$ [S2]; enforce distance constraint $C_{ij}^D = \min\{0, \|p_i - p_j\| - d_0\}$ [S2]; solve for position corrections using Jacobians of $C_{iA}$ and $C_{ij}^D$ [S2]; surface particles are updated every two time steps [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cubic_sph_kernel(p, r, q):
    if 0 <= q <= 0.5: return (8.0 / (math.pi * r**3)) * (6 * q**2 * (q - 1) + 1)
    if 0.5 < q <= 1.0: return (16.0 / (math.pi * r**3)) * (1 - q)**3
    return 0.0

def cubic_sph_gradient(p, r, q):
    if 0 <= q <= 0.5: return (48.0 / (math.pi * r**5)) * (3 * q - 2) * p
    if 0.5 < q <= 1.0: return -(48.0 / (math.pi * r**5)) * q * p
    return Vector3(0, 0, 0)

def simulate_pbf(positions, velocities, masses, neighbor_list, rho0, h, time_delta, boundary, num_iters):
    # Initialization [S1, unofficial]
    for i in range(len(positions)):
        positions[i] = grid_init(i, h * 0.8, boundary) # [G] Standard grid placement
        velocities[i] = random_vector(-2.0, 2.0)        # [S1, unofficial]

    for step in range(num_steps):
        old_positions = positions.copy()
        for iteration in range(num_iters):
            lambdas = [0.0] * len(positions)
            pos_deltas = [Vector3(0, 0, 0)] * len(positions)
            for i in range(len(positions)):
                for j in neighbor_list[i]:
                    if j < 0: break
                    pos_ji = positions[i] - positions[j]
                    q = length(pos_ji) / h
                    scorr_ij = cubic_sph_kernel(pos_ji, h, q)
                    grad = cubic_sph_gradient(pos_ji, h, q)
                    lambda_i = lambdas[i]
                    lambda_j = lambdas[j]
                    pos_deltas[i] += (lambda_i + lambda_j + scorr_ij) * grad
                pos_deltas[i] /= rho0
            for i in range(len(positions)):
                positions[i] += pos_deltas[i]

        # Boundary confinement [S1, unofficial]
        for i in range(len(positions)):
            positions[i] = confine_to_boundary(positions[i], boundary)

        # Velocity update [S1, unofficial]
        for i in range(len(positions)):
            velocities[i] = (positions[i] - old_positions[i]) / time_delta

        # Surface tension every two steps [S2]
        if step % 2 == 0:
            update_surface_constraints(positions, neighbor_list)
```

**Parameters:**
*   $\rho_0$: Rest density [S2].
*   $r$ (or $h$): Smoothing radius [S2].
*   $\Delta t$: Time step [S1, unofficial].
*   Solver Iterations: 10 for fluids [S2].
*   $d_0$: Distance threshold for particle repulsion [S2].

**Edge Cases and Pitfalls:**
*   **2D Context:** Vorticity confinement and XSPH correction are disabled in 2D contexts because cross products cannot be performed [S1, unofficial].
*   **Precision:** Boundary checks must handle floating point inaccuracies [G].
*   **Degenerate Input:** Empty neighbor lists or zero mass particles must be guarded against [G].

## Subtopics

### [XPBD Simulation Loop](7968-xpbd-simulation-loop.md)
The XPBD simulation loop is a time-stepping method that treats a dynamic system as a set of $N$ vertices and $M$ constraints, converting variational energy minimization into sequential constraint projections. It is widely used for fluid simulation, rigid bodies, and hyperelastic objects.

### Surface Tension Application
This variant applies position-based tension models to simulate fluid surface dynamics [S2]. It detects surface particles via occlusion estimation (spherical screen projection) and enforces area and distance constraints to minimize surface area and prevent particle clustering [S2]. It is chosen when surface effects like droplet formation or coalescence are critical [S2].

## Operating characteristics
*   **Time Complexity:** $O(N)$ per frame for particle updates, assuming spatial hashing for neighbor search. The constraint solver iterates $K$ times, so $O(K \cdot N)$ [S1, unofficial][S2].
*   **Memory Complexity:** $O(N)$ for particle data and neighbor lists [S1, unofficial][S2].
*   **Strengths:** Stable incompressibility, no pressure solving required, easy to implement, handles large deformations [S2].
*   **Limitations:** Energy dissipation (viscosity), less accurate pressure fields than SPH, surface tension implementation is complex [S2].
*   **When to use:** Real-time games, interactive applications, visual effects where stability is prioritized over physical accuracy of pressure [S2].
*   **When not to use:** Scientific simulations requiring precise pressure gradients or compressible flows [S2].

## Background
Position Based Fluids is employed as a Lagrangian fluid synthesizer in modern rendering pipelines [S2]. It was developed to provide a stable simulation method that avoids numerical instability of traditional pressure solvers [S2]. It is widely used in computer graphics for visual effects and games [S2].

## Sources
[S1] ShengzhiWu/taichi-volume-renderer, https://github.com/ShengzhiWu/taichi-volume-renderer, fetched 2026-10-26 (unofficial)
[S2] Gaussian Splashing: Unified Particles for Versatile Motion Synthesis and Rendering, https://doi.org/10.1109/CVPR52734.2025.00057, fetched 2026-10-29
