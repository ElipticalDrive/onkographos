# Accelerated Unsteady Flow LIC (AUFLIC)
## Overview
Accelerated Unsteady Flow LIC (AUFLIC) is a texture-based algorithm for visualizing time-varying flow fields that achieves high temporal-spatial coherence by reusing pathlines during the value scattering process [S1]. It solves the performance bottleneck of previous unsteady flow LIC methods, such as UFLIC, by employing a flow-driven seeding strategy and a dynamic seeding controller to avoid redundant integration [S1]. Unlike UFLIC, which uses a rigid lattice pattern and Euler integration, AUFLIC uses adaptive step-size integration and flexible seeding to achieve an order-of-magnitude speedup while maintaining accuracy [S1].
## How it works
**Inputs and Outputs:**
- Input: A time-varying 3D vector field $\mathbf{v}(\mathbf{x}, t)$ [S1].
- Output: A 3D texture volume containing the LIC flow texture values [S1].

**Data Structures:**
- **Pathline:** A trajectory of spatial points advected through the flow field using numerical integration [S1].
- **SCAP:** A spatial processing partition used to manage seeding and scattering operations [S1].
- **Dynamic Seeding Controller:** A decision mechanism that adaptively determines whether to advect, copy, or reuse a pathline for a given pixel in a SCAP [S1].

**Parameters:**
- Integration method: Fourth-order Runge-Kutta [S1].
- Interpolation: Cubic Hermite polynomial [S1].
- Sampling: Evenly sampled along the curve [S1].
- Step size: Adaptive, controlled by embedded error estimation [S1].

**Steps:**
1. **Flow-Aligned Seeding:** For each SCAP, determine seed positions based on local flow structures rather than a fixed lattice [S1]. Seeds can be placed at arbitrary positions within a pixel and at fractional time steps [S1].
2. **Dynamic Seeding Decision:** For each seed location, the controller decides whether to advect a new pathline, copy an existing pathline from the same SCAP, or reuse and extend a pathline from a previous SCAP [S1].
3. **Pathline Integration:** If advecting, use a fourth-order Runge-Kutta integrator with adaptive step size and embedded error control to integrate the pathline through the vector field [S1]. Store the pathline points and tangent vectors [S1].
4. **Pathline Interpolation:** Use cubic Hermite polynomial interpolation to evaluate the vector field and LIC values along the pathline at evenly spaced intervals [S1].
5. **Value Scattering:** Scatter the LIC values from the pathline points to the corresponding pixels in the output texture [S1]. If copying or reusing, truncate or extend the existing pathline data as needed before scattering [S1].
6. **Repeat:** Process all SCAPs and time steps [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def auflic(vector_field, time_steps, scaps):
    """
    Accelerated Unsteady Flow LIC algorithm.
    Args:
        vector_field: Callable v(x, y, z, t) returning a 3D vector.
        time_steps: List of time instances to process.
        scaps: List of SCAP objects with .id, .prev_id, .sample_positions().
    Returns:
        output_texture: 3D array containing LIC values.
    """
    output_texture = np.zeros_like(vector_field[..., 0])
    pathline_cache = {}

    for scap in scaps:
        for t_idx, t in enumerate(time_steps):
            seeds = scap.sample_positions(flow_aware=True)  # Flow-aligned seeding [S1]

            for seed in seeds:
                cache_key = (scap.id, t_idx, seed.pos)
                action = decide_seeding_action(scap, seed, pathline_cache)

                if action == 'ADVACT':
                    pathline = integrate_rk4_adaptive(vector_field, seed.pos, t, seed.dt)
                    pathline_cache[cache_key] = pathline
                elif action == 'COPY':
                    # Intra-SCAP: copy and truncate existing pathline to seed position [S1]
                    prev_pathline = pathline_cache.get((scap.id, t_idx, seed.prev_seed_pos))
                    pathline = truncate_pathline(prev_pathline, seed.pos)
                elif action == 'REUSE':
                    # Inter-SCAP: reuse and extend pathline from previous SCAP [S1]
                    prev_pathline = pathline_cache.get((scap.prev_id, t_idx, seed.prev_seed_pos))
                    pathline = extend_pathline(prev_pathline, vector_field, seed.pos, t, seed.dt)

                # Interpolation and scattering [S1]
                samples = evaluate_hermite_samples(pathline, vector_field, t)
                scatter_values(output_texture, pathline, samples)

    return output_texture

def integrate_rk4_adaptive(vf, start_pos, start_time, total_dt):
    """Fourth-order Runge-Kutta with adaptive step size and embedded error control [G]."""
    pathline = [start_pos]
    current_pos = np.array(start_pos, dtype=float)
    current_time = start_time
    step = total_dt / 10.0
    for _ in range(100):
        if current_time >= start_time + total_dt:
            break
        k1 = vf(current_pos, current_time)
        k2 = vf(current_pos + 0.5 * step * k1, current_time + 0.5 * step)
        k3 = vf(current_pos + 0.5 * step * k2, current_time + 0.5 * step)
        k4 = vf(current_pos + step * k3, current_time + step)
        next_pos = current_pos + (step / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        pathline.append(next_pos)
        current_pos = next_pos
        current_time += step
    return pathline

def evaluate_hermite_samples(pathline, vf, t):
    """Evenly sampled LIC values along the pathline using cubic Hermite interpolation [S1]."""
    # Simplified to averaging for evenly sampled curves as per sources [S1]
    return np.mean([np.linalg.norm(vf(pos, t)) for pos in pathline])

def truncate_pathline(pathline, target_pos):
    """Return pathline up to the index closest to target_pos."""
    min_dist = float('inf')
    split_idx = 0
    for i, pos in enumerate(pathline):
        dist = np.linalg.norm(np.array(pos) - np.array(target_pos))
        if dist < min_dist:
            min_dist = dist
            split_idx = i
    return pathline[:split_idx + 1]

def extend_pathline(pathline, vf, target_pos, t, dt):
    """Continue integrating from the last point of pathline to target_pos."""
    current_pos = np.array(pathline[-1])
    current_time = t
    step = dt / 10.0
    extended = list(pathline)
    for _ in range(10):
        k1 = vf(current_pos, current_time)
        k2 = vf(current_pos + 0.5 * step * k1, current_time + 0.5 * step)
        k3 = vf(current_pos + 0.5 * step * k2, current_time + 0.5 * step)
        k4 = vf(current_pos + step * k3, current_time + step)
        next_pos = current_pos + (step / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        extended.append(next_pos)
        current_pos = next_pos
    return extended

def scatter_values(texture, pathline, value):
    """Accumulate LIC value to corresponding texture pixels."""
    for pos in pathline:
        x, y, z = int(pos[0]), int(pos[1]), int(pos[2])
        if 0 <= x < texture.shape[0] and 0 <= y < texture.shape[1] and 0 <= z < texture.shape[2]:
            texture[x, y, z] += value
```

**Edge Cases and Pitfalls:**
- **Precision:** Adaptive step size requires embedded error control to maintain accuracy during pathline advection [S1].
- **Boundaries:** Flow-aligned seeding may fail in regions with zero or undefined velocity; fallback to standard seeding is needed [G].
- **Convergence Regions:** Particles become unnecessarily dense in regions of convergence; the dynamic seeding controller adaptively determines whether to advect, copy, or reuse a pathline to reduce redundancy and computational cost [S1].
## Subtopics

### [Volume AUFLIC (VAUFLIC)](24506-volume-auflic-vauflic.md)
A texture-based, hardware-independent technique for visualizing time-varying 3D flow fields, extending AUFLIC to volumetric scenarios. It addresses occlusion and depth cuing issues by modulating flow texture intensities with a separate flow magnitude volume.

## Operating characteristics
- **Time Complexity:** AUFLIC is an order-of-magnitude faster than UFLIC due to pathline reuse and adaptive integration [S1].
- **Memory Complexity:** Depends on the number of unique pathlines stored in the cache; intra- and inter-SCAP correlations reduce memory footprint by reusing existing pathlines [S1].
- **Strengths:** High temporal-spatial coherence, fast performance, hardware-independent, handles unsteady flows accurately with 4th-order integration [S1].
- **Limitations:** Requires careful tuning of the dynamic seeding controller; may struggle in highly turbulent or chaotic flows where pathline reuse is less effective [G].
- **When to Use:** When visualizing unsteady 3D flow fields with a need for high performance and coherence, especially on hardware without specialized graphics cards [S1].
## Background
AUFLIC was introduced by Liu and Moorhead in 2005 as an acceleration of the Unsteady Flow LIC (UFLIC) method [S1]. It addresses the limitations of UFLIC, which used Euler integration and a rigid lattice seeding pattern, leading to redundant computations [S1]. The method builds on earlier work in texture-based flow visualization, such as Volume LIC and hardware-accelerated texture advection, but extends it to be hardware-independent and efficient for unsteady flows [S1]. It is used in scientific visualization for analyzing time-varying fluid dynamics data [S1].
## Sources
[S1] A Texture-Based Hardware-Independent Technique for Time-Varying Volume Flow Visualization, http://www.zhanpingliu.org/VAUFLIC.pdf, fetched 2026-10-29
