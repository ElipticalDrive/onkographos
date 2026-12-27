# Steady-State Nonlinear Beam Radiance Estimation
Also called: Beam radiance estimation with curved beams, Nonlinear beam estimation of basic radiance

## Overview
Steady-State Nonlinear Beam Radiance Estimation is a technique for estimating basic radiance along curved beam trajectories in continuously refractive (heterogeneous) participating media [S1]. It solves the problem of accurately computing in-scattering light transport when the medium's refractive index varies spatially, which causes light paths to curve [S1]. Unlike its sibling [Beam × Beam 1D estimate](4776-beam-beam-1d-estimate.md), which assumes straight-line propagation, this method integrates transmittance and scattering along numerically computed curved ray trajectories, accounting for the spatially varying $n^{-2}$ term in the radiative transfer equation [S1]. It builds on [Beam × Beam 1D estimate](4776-beam-beam-1d-estimate.md) by extending the beam query to handle non-linear paths [S1].

## How it works
The method operates in two main phases: trajectory computation and radiance estimation [S1]. It relies on a pre-computed photon map containing scattered photons with associated flux weights [S1].

**Inputs:**
- A list of curved beam trajectories, where each beam is defined by a sequence of nodes $\mathbf{x}_i$ [S1].
- A photon map containing photons $j=1 \dots N$, each with position $\mathbf{x}_j$, flux weight $\Delta \Phi_j$, direction $\boldsymbol{\omega}_j$, and radius $r_j$ [S1].
- Medium properties: extinction coefficient $\sigma_t(\mathbf{x})$, refractive index $n(\mathbf{x})$, and phase function $P(\boldsymbol{\omega}_{in}, \boldsymbol{\omega}_{out})$ [S1].
- A smoothing function $K(r, d)$ [S1].

**Outputs:**
- For each point $\mathbf{x}$ along each curved beam and viewing direction $\boldsymbol{\omega}$, the final beam radiance $L_b(\mathbf{x}, \boldsymbol{\omega})$ [S1].

**Data Structures:**
1.  **Beam Node List:** For each curved beam, a list of nodes [S1]. Each node stores:
    -   Position $\mathbf{x}_i$ (3D vector) [S1].
    -   Cumulative transmittance $\tau(\mathbf{x}_0, \mathbf{x}_i)$ from the beam origin to the node [S1].
2.  **Photon Map:** Stores photons with position, flux weight, direction, and radius [S1].

**Step 1: Compute Beam Trajectories and Transmittance**
For each curved beam:
1.  Compute the trajectory using a 4th-order Runge-Kutta (RK4) solver [S1].
2.  Store the node positions $\mathbf{x}_i$ in a list [S1].
3.  Compute the cumulative transmittance $\tau(\mathbf{x}_0, \mathbf{x}_i)$ for each node using the composite Simpson's rule [S1].
4.  Store the transmittance values associated with the nodes in the list [S1].

**Step 2: Estimate Basic Radiance**
For each point $\mathbf{x}$ along the curved beam and viewing direction $\boldsymbol{\omega}$:
1.  Identify the $k$ photons that contribute to the curved beam based on their radius $r_j$ and distance $d_j$ to the beam [S1].
2.  For each contributing photon $j$:
    -   Determine $\mathbf{u}_j$, the projected location of the $j$-th photon onto the closest curve segment of the beam [S1].
    -   Look up and interpolate the transmittance $\tau(\mathbf{u}_j, \mathbf{x})$ from the previously computed list of node transmittances [S1].
    -   Evaluate the medium properties at $\mathbf{u}_j$: $\sigma_t(\mathbf{u}_j)$ and $n(\mathbf{u}_j)$ [S1].
    -   Compute the contribution using the smoothing function $K(r_j, d_j)$ and the phase function $P(\boldsymbol{\omega}_j, \boldsymbol{\omega}'(\mathbf{u}_j))$, where $\boldsymbol{\omega}'(\mathbf{u}_j)$ is the tangent direction of the beam at $\mathbf{u}_j$ [S1].
3.  Sum the contributions to estimate the basic radiance $\tilde{L}_b(\mathbf{x}, \boldsymbol{\omega})$:
    $$ \tilde{L}_b(\mathbf{x}, \boldsymbol{\omega}) \approx \sum_{j=1}^k \tau(\mathbf{u}_j, \mathbf{x}) \frac{\sigma_t(\mathbf{u}_j)}{n(\mathbf{u}_j)^2} K(r_j, d_j) \Delta \Phi_j P(\boldsymbol{\omega}_j, \boldsymbol{\omega}'(\mathbf{u}_j)) $$
    [S1]

**Step 3: Convert to Final Radiance**
Transform the estimated basic radiance to final beam radiance $L_b(\mathbf{x}, \boldsymbol{\omega})$ using the local refractive index at the query point $\mathbf{x}$:
$$ L_b(\mathbf{x}, \boldsymbol{\omega}) = n^2(\mathbf{x}) \tilde{L}_b(\mathbf{x}, \boldsymbol{\omega}) $$
[S1]

**Pitfalls:**
-   The term $n^2(\mathbf{x})$ in the final conversion (Eq. 44) does **not** cancel out with the $1/n^2(\mathbf{u}_j)$ term in the integral (Eq. 43) because they depend on different positions along the ray ($\mathbf{x}$ vs $\mathbf{u}_j$) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_beam_trajectory(start_point, end_point, medium, num_nodes):
    nodes = []
    current_pos = start_point
    current_dir = normalize(end_point - start_point)
    current_tau = 1.0
    step = distance(start_point, end_point) / num_nodes

    for _ in range(num_nodes):
        nodes.append({'pos': current_pos, 'tau': current_tau})
        # Coupled RK4 integration for position and direction [G]
        k1_pos, k1_dir = medium.ray_step(current_pos, current_dir, step)
        k2_pos, k2_dir = medium.ray_step(current_pos + 0.5 * step * k1_pos, current_dir + 0.5 * step * k1_dir, step)
        k3_pos, k3_dir = medium.ray_step(current_pos + 0.5 * step * k2_pos, current_dir + 0.5 * step * k2_dir, step)
        k4_pos, k4_dir = medium.ray_step(current_pos + step * k3_pos, current_dir + step * k3_dir, step)
        current_pos += (step / 6.0) * (k1_pos + 2.0 * k2_pos + 2.0 * k3_pos + k4_pos)
        current_dir = normalize(current_dir + (step / 6.0) * (k1_dir + 2.0 * k2_dir + 2.0 * k3_dir + k4_dir))

        # Transmittance via composite Simpson's rule [S1]
        p0 = current_pos - step * current_dir
        p1 = current_pos - 0.5 * step * current_dir
        p2 = current_pos
        t0 = medium.extinction_coefficient(p0)
        t1 = medium.extinction_coefficient(p1)
        t2 = medium.extinction_coefficient(p2)
        segment_tau = exp(-step * (t0 + 4.0 * t1 + t2) / 6.0)
        current_tau *= segment_tau
    return nodes

def project_photon_to_beam(photon_pos, beam_nodes):
    min_dist = float('inf')
    u_j = beam_nodes[0]['pos']
    seg_idx = 0
    for i in range(len(beam_nodes) - 1):
        p1 = beam_nodes[i]['pos']
        p2 = beam_nodes[i+1]['pos']
        seg_vec = p2 - p1
        t = dot(photon_pos - p1, seg_vec) / dot(seg_vec, seg_vec)
        t = max(0.0, min(1.0, t))
        closest = p1 + seg_vec * t
        d = distance(photon_pos, closest)
        if d < min_dist:
            min_dist = d
            u_j = closest
            seg_idx = i
    return u_j, min_dist, seg_idx

def interpolate_transmittance(u_j, query_point, beam_nodes):
    # Find segment containing u_j
    u_j_seg_idx = -1
    for i in range(len(beam_nodes) - 1):
        p1 = beam_nodes[i]['pos']
        p2 = beam_nodes[i+1]['pos']
        seg_vec = p2 - p1
        t = dot(u_j - p1, seg_vec) / dot(seg_vec, seg_vec)
        if 0.0 <= t <= 1.0:
            u_j_seg_idx = i
            break
    if u_j_seg_idx == -1:
        for i in range(len(beam_nodes) - 1):
            p1 = beam_nodes[i]['pos']
            p2 = beam_nodes[i+1]['pos']
            seg_vec = p2 - p1
            t = dot(u_j - p1, seg_vec) / dot(seg_vec, seg_vec)
            t = max(0.0, min(1.0, t))
            closest = p1 + seg_vec * t
            d = distance(u_j, closest)
            if d < float('inf'):
                u_j_seg_idx = i

    # Interpolate cumulative transmittance at u_j
    p1 = beam_nodes[u_j_seg_idx]['pos']
    p2 = beam_nodes[u_j_seg_idx+1]['pos']
    seg_vec = p2 - p1
    t = dot(u_j - p1, seg_vec) / dot(seg_vec, seg_vec)
    t = max(0.0, min(1.0, t))
    tau_uj = beam_nodes[u_j_seg_idx]['tau'] * (1.0 - t) + beam_nodes[u_j_seg_idx+1]['tau'] * t

    # Interpolate cumulative transmittance at query_point
    q_seg_idx = -1
    for i in range(len(beam_nodes) - 1):
        p1 = beam_nodes[i]['pos']
        p2 = beam_nodes[i+1]['pos']
        seg_vec = p2 - p1
        t = dot(query_point - p1, seg_vec) / dot(seg_vec, seg_vec)
        if 0.0 <= t <= 1.0:
            q_seg_idx = i
            break
    if q_seg_idx == -1:
        for i in range(len(beam_nodes) - 1):
            p1 = beam_nodes[i]['pos']
            p2 = beam_nodes[i+1]['pos']
            seg_vec = p2 - p1
            t = dot(query_point - p1, seg_vec) / dot(seg_vec, seg_vec)
            t = max(0.0, min(1.0, t))
            closest = p1 + seg_vec * t
            d = distance(query_point, closest)
            if d < float('inf'):
                q_seg_idx = i

    p1 = beam_nodes[q_seg_idx]['pos']
    p2 = beam_nodes[q_seg_idx+1]['pos']
    seg_vec = p2 - p1
    t = dot(query_point - p1, seg_vec) / dot(seg_vec, seg_vec)
    t = max(0.0, min(1.0, t))
    tau_x = beam_nodes[q_seg_idx]['tau'] * (1.0 - t) + beam_nodes[q_seg_idx+1]['tau'] * t

    # Transmittance between u_j and x is ratio of cumulative transmittances [G]
    if tau_uj == 0.0:
        return 0.0
    return tau_x / tau_uj

def estimate_basic_radiance(query_point, query_direction, beam_nodes, photon_map, smoothing_kernel):
    basic_radiance = 0.0
    for photon in photon_map:
        u_j, d_j, _ = project_photon_to_beam(photon.pos, beam_nodes)
        if d_j > smoothing_kernel.radius:
            continue
        tau_uj_x = interpolate_transmittance(u_j, query_point, beam_nodes)
        sigma_t_u_j = medium.extinction_coefficient(u_j)
        n_u_j = medium.refractive_index(u_j)
        beam_tangent_u_j = get_beam_tangent(u_j, beam_nodes)
        phase = medium.phase_function(photon.direction, beam_tangent_u_j)
        k_value = smoothing_kernel.evaluate(photon.radius, d_j)
        contribution = tau_uj_x * (sigma_t_u_j / (n_u_j ** 2)) * k_value * photon.flux * phase
        basic_radiance += contribution
    return basic_radiance

def get_beam_tangent(u_j, beam_nodes):
    for i in range(len(beam_nodes) - 1):
        p1 = beam_nodes[i]['pos']
        p2 = beam_nodes[i+1]['pos']
        seg_vec = p2 - p1
        t = dot(u_j - p1, seg_vec) / dot(seg_vec, seg_vec)
        if 0.0 <= t <= 1.0:
            return normalize(seg_vec)
    return normalize(beam_nodes[-1]['pos'] - beam_nodes[-2]['pos'])
```

## Subtopics

### [Transient Nonlinear Beam Radiance Estimation](16482-transient-nonlinear-beam-radiance-estimation.md)
An extension of steady-state beam estimation to include time-dependent light transport by reconstructing emission signals using time-of-flight (TOF) data stored in the photon map.

## Operating characteristics
-   **Time Complexity:** Not given in the sources [S1].
-   **Memory Complexity:** Not given in the sources [S1].
-   **Strengths:** Accurately handles spatially varying refractive indices and curved light paths without ray marching [S1].
-   **Limitations:** Requires pre-computing and storing curved beam trajectories and cumulative transmittance lists [S1].
-   **When to use:** Steady-state and transient rendering in continuously refractive (heterogeneous) participating media [S1].
-   **When not to use:** Homogeneous media or scenes where light paths are straight, where simpler beam or point estimators suffice [S1].

## Background
The method extends the beam radiance estimation technique by Jarosz et al. [2008] to include basic radiance and curved beams in heterogeneous media [S1]. It addresses the need to integrate the spatially varying nonlinear term $n(\mathbf{u})^{-2}$ along the curved beam, which is not present in standard radiance computation [S1]. The approach builds on the relationship between scattered flux and radiance established by Jensen and Christensen [1998] [S1].

## Sources
[S1] Refractive radiative transfer equation, https://doi.org/10.1145/2557605, fetched 2026-10-31
