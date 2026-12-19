# Accelerated Unsteady Flow LIC (AUFLIC)
## Overview
Accelerated Unsteady Flow LIC (AUFLIC) is a texture-based algorithm for visualizing time-varying 3D flow fields that achieves high temporal-spatial coherence by reusing pathlines during the value scattering process [S1]. It solves the performance bottleneck of previous unsteady flow LIC methods, such as UFLIC, by employing a flow-driven seeding strategy and a dynamic seeding controller to avoid redundant integration [S1]. Unlike its predecessor UFLIC, which uses a rigid lattice pattern and Euler integration, AUFLIC uses adaptive step-size integration and flexible seeding to achieve an order-of-magnitude speedup while maintaining accuracy [S1].
## How it works
**Inputs and Outputs:**
- Input: A time-varying 3D vector field $\mathbf{v}(\mathbf{x}, t)$ defined on a grid [S1].
- Output: A 3D texture volume containing the LIC flow texture values [S1].

**Data Structures:**
- **Pathline:** A sequence of points $\{\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_n\}$ and their corresponding LIC values [S1].
- **SCAP (Spatial-Computational-Area-Partition):** A subdivision of the rendering domain used to manage seeding and scattering [S1].
- **Dynamic Seeding Controller:** A state machine or lookup structure that determines the action (advect, copy, reuse) for each pixel/voxel in a SCAP [S1].

**Parameters:**
- Integration order: Fourth-order Runge-Kutta [S1].
- Interpolation: Cubic Hermite polynomial [S1].
- Sampling: Evenly sampled along the curve [S1].
- Step size: Adaptive, controlled by embedded error estimation [S1].

**Steps:**
1. **Initialize SCAPs:** Divide the volume into SCAPs for processing [S1].
2. **Flow-Aligned Seeding:** For each SCAP, determine seed positions based on local flow structures rather than a fixed lattice [S1]. Seeds can be placed at arbitrary positions within a pixel/voxel and at fractional time steps [S1].
3. **Dynamic Seeding Decision:** For each seed location, the controller decides whether to:
   - **Advect:** Integrate a new pathline from scratch.
   - **Copy:** Copy an existing pathline from the same SCAP (intra-SCAP correlation).
   - **Reuse:** Reuse and extend a pathline from a previous SCAP (inter-SCAP correlation) [S1].
4. **Pathline Integration (if Advecting):** Use a fourth-order Runge-Kutta integrator with adaptive step size and embedded error control to integrate the pathline through the vector field [S1]. Store the pathline points and tangent vectors [S1].
5. **Pathline Interpolation:** Use cubic Hermite polynomial interpolation to evaluate the vector field and LIC values along the pathline at evenly spaced intervals [S1].
6. **Value Scattering:** Scatter the LIC values from the pathline points to the corresponding pixels/voxels in the output texture [S1]. If copying or reusing, truncate or extend the existing pathline data as needed before scattering [S1].
7. **Repeat:** Process all SCAPs and time steps [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def auflic(vector_field, time_steps, scaps):
    """
    Accelerated Unsteady Flow LIC algorithm.
    
    Args:
        vector_field: 4D array (x, y, z, t) or callable function v(x, y, z, t).
        time_steps: List of time instances to process.
        scaps: List of SCAP objects defining spatial regions.
        
    Returns:
        output_texture: 3D array (x, y, z) containing LIC values.
    """
    output_texture = np.zeros_like(vector_field[..., 0])
    pathline_cache = {}
    
    for scap in scaps:
        for t_idx, t in enumerate(time_steps):
            seeds = get_flow_aligned_seeds(scap, vector_field, t)
            
            for seed in seeds:
                action = dynamic_seeding_controller(scap, seed, pathline_cache)
                
                if action == 'ADVACT':
                    pathline = integrate_pathline_rk4(vector_field, seed.pos, t, seed.time_step)
                    cache_key = (scap.id, t, seed.pos)
                    pathline_cache[cache_key] = pathline
                    
                elif action == 'COPY':
                    source_key = find_intra_scap_source(scap, seed)
                    pathline = copy_and_truncate(pathline_cache[source_key], seed)
                    
                elif action == 'REUSE':
                    source_key = find_inter_scap_source(scap, seed)
                    pathline = reuse_and_extend(pathline_cache[source_key], seed, vector_field)
                
                lic_values = interpolate_hermite(pathline, vector_field)
                scatter_to_texture(output_texture, pathline, lic_values)
                
    return output_texture

def get_flow_aligned_seeds(scap, vector_field, t):
    """Return seed positions based on local flow structures within the SCAP."""
    return scap.sample_positions(flow_aware=True)

def dynamic_seeding_controller(scap, seed, pathline_cache):
    """Decide whether to ADVACT, COPY, or REUSE based on flow structure and cache."""
    if seed.pos in pathline_cache:
        return 'REUSE'
    if scap.has_nearby_pathline(seed.pos):
        return 'COPY'
    return 'ADVACT'

def find_intra_scap_source(scap, seed):
    """Find a pathline within the same SCAP that can be truncated."""
    return scap.get_closest_pathline_key(seed.pos)

def copy_and_truncate(existing_pathline, seed):
    """Copy an existing pathline and truncate it to start at the seed position."""
    return existing_pathline[seed.truncate_index:]

def find_inter_scap_source(scap, seed):
    """Find a pathline from a previous SCAP that can be extended."""
    return scap.get_previous_pathline_key(seed.pos)

def reuse_and_extend(existing_pathline, seed, vector_field):
    """Reuse an existing pathline and extend it forward from the seed position."""
    extended = existing_pathline.copy()
    extended.extend(integrate_pathline_rk4(vector_field, seed.pos, seed.time, seed.time_step))
    return extended

def integrate_pathline_rk4(vector_field, start_pos, start_time, dt):
    """Integrate pathline using 4th-order Runge-Kutta with adaptive step size."""
    pathline = [start_pos]
    current_pos = start_pos
    current_time = start_time
    step = dt / 10.0
    while current_time < start_time + dt:
        k1 = vector_field(current_pos, current_time)
        k2 = vector_field(current_pos + 0.5 * step * k1, current_time + 0.5 * step)
        k3 = vector_field(current_pos + 0.5 * step * k2, current_time + 0.5 * step)
        k4 = vector_field(current_pos + step * k3, current_time + step)
        
        next_pos = current_pos + (step / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        pathline.append(next_pos)
        
        current_pos = next_pos
        current_time += step
        step = min(step * 1.1, dt)
    return pathline

def interpolate_hermite(pathline, vector_field):
    """Evaluate LIC values along the pathline using cubic Hermite interpolation, simplified to averaging for evenly sampled curves."""
    lic_samples = [np.linalg.norm(vector_field(pos, 0)) for pos in pathline]
    return np.mean(lic_samples)

def scatter_to_texture(output_texture, pathline, lic_value):
    """Scatter the computed LIC value to the corresponding pixels/voxels."""
    for pos in pathline:
        output_texture[pos] += lic_value
```

**Edge Cases and Pitfalls:**
- **Precision:** Adaptive step size requires careful error control to prevent instability in stiff flow regions [S1].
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
