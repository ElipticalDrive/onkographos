# PAC-NeRF

Also called: Physics Augmented Continuum Neural Radiance Fields

## Overview
PAC-NeRF is a geometry-agnostic system identification method that estimates both the unknown 3D geometry and physical parameters (e.g., Young’s modulus, viscosity) of highly dynamic objects from multi-view videos [S1, unofficial]. It differs from standard dynamic NeRFs by not learning dynamics from scratch; instead, it enforces continuum mechanics conservation laws using a differentiable Material Point Method (MPM) [S1, unofficial]. This hybrid Eulerian-Lagrangian approach allows for robust handling of topology changes and frictional contacts, which are difficult for mesh-based methods [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of posed multi-view video frames $\{\hat{C}(r, t_i)\}$ of a dynamic scene, where $r$ is a ray and $t_i$ is time [S1, unofficial].
*   **Output:** An explicit geometric representation (volume density $\sigma$) and physical parameters (e.g., material constants) that minimize the difference between rendered and observed images [S1, unofficial].

**Data Structures:**
The method uses a hybrid Eulerian-Lagrangian representation [S1, unofficial]:
1.  **Eulerian Grid:** A voxel grid stores the view-independent volume density $\sigma(\mathbf{x}, t)$ and view-dependent color $\mathbf{c}(\mathbf{x}, \boldsymbol{\omega}, t)$ [S1, unofficial]. This grid is discretized using an efficient voxel representation [S1, unofficial].
2.  **Lagrangian Particles:** A set of particles advects the field quantities and carries state information for the MPM simulation [S1, unofficial].
3.  **Physical Parameters:** Learnable parameters characterizing the material, such as Young’s modulus, fluid viscosity, and friction angles [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Initialize the Eulerian voxel NeRF for density $\sigma$ and color $\mathbf{c}$ [S1, unofficial]. Initialize Lagrangian particles and physical parameters [S1, unofficial].
2.  **Particle Binding:** Bind renderable quantities (density and color) from the Eulerian grid to Lagrangian particles using a sampling scheme [S1, unofficial].
3.  **Physics Simulation:** Simulate particle dynamics using a differentiable Material Point Method (MPM) [S1, unofficial]. The velocity field $\mathbf{v}$ evolves according to momentum conservation [S1, unofficial].
4.  **Grid Update (G2P):** Convert particle states back to the Eulerian grid via Grid-to-Particle (G2P) transforms [S1, unofficial]. This step enforces the conservation laws for density and color [S1, unofficial].
5.  **Rendering:** Render images from the updated Eulerian voxel NeRF by sampling points along rays [S1, unofficial].
6.  **Loss Computation:** Compute the rendering loss against ground truth video frames [S1, unofficial].
7.  **Optimization:** Optimize geometry ($\sigma, \mathbf{c}$) and physical parameters via gradient-based optimization [S1, unofficial].

**Formulas:**
*   **Volume Rendering:** The appearance $C(r, t)$ of a pixel specified by ray $r(s)$ with $s \in [s_{min}, s_{max}]$ is:
    $$ C(r, t) = \int_{s_n}^{s_f} T(s, t) \sigma(r(s), t) \mathbf{c}(r(s), \boldsymbol{\omega}, t) ds + \mathbf{c}_{bg} T(s_f, t) $$
    where $T(s, t) = \exp\left(-\int_{s_n}^{s} \sigma(r(\bar{s}), t) d\bar{s}\right)$ is the accumulated transmittance, $\mathbf{c}_{bg}$ is the background color, $s_n$ and $s_f$ are near and far clip distances, and $\boldsymbol{\omega} = (\theta, \phi)$ is the viewing direction [S1, unofficial].
*   **Rendering Loss:** The loss $L_{render}$ minimizes the difference between rendered color $C(r, t_i)$ and ground truth $\hat{C}(r, t_i)$:
    $$ L_{render} = \frac{1}{N} \sum_{i=0}^{N-1} \frac{1}{|\mathcal{R}|} \sum_{r \in \mathcal{R}} \| C(r, t_i) - \hat{C}(r, t_i) \|^2 $$
    where $N$ is the number of frames and $\mathcal{R}$ is the set of rays [S1, unofficial].
*   **Continuum Conservation:** The appearance and volume density fields admit conservation laws characterized by the velocity field $\mathbf{v}$:
    $$ \frac{D\sigma}{Dt} = 0, \quad \frac{D\mathbf{c}}{Dt} = 0 $$
    where $\frac{D\phi}{Dt} = \frac{\partial \phi}{\partial t} + \mathbf{v} \cdot \nabla \phi$ is the material derivative of an arbitrary time-dependent field $\phi(\mathbf{x}, t)$ [S1, unofficial].
*   **Momentum Conservation:** The velocity field evolves as:
    $$ \frac{D\mathbf{v}}{Dt} = \frac{1}{\rho}\nabla \cdot \mathbf{T} + \mathbf{g} $$
    where $\rho$ is the physical density field, $\mathbf{T}$ is the internal Cauchy stress tensor, and $\mathbf{g}$ is the acceleration due to gravity [S1, unofficial].

**Parameters:**
Physical parameters to estimate include Young’s modulus, fluid viscosity, and friction angles [S1, unofficial]. Typical numerical values are Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Topology Changes and Frictional Contacts:** Standard mesh-based methods fail here [S1, unofficial]. PAC-NeRF uses MPM, which naturally handles these cases [S1, unofficial].
*   **Unknown Geometry:** The method does not require watertight mesh representations or known object geometries, unlike many system identification methods [S1, unofficial].
*   **Precision and Boundaries:** Ray marching must correctly handle grid boundaries and near-zero density to avoid division-by-zero or incorrect transmittance accumulation [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pac_nerf_train(video_frames, initial_params):
    # 1. Initialize Eulerian Grid and Lagrangian Particles
    voxel_grid = VoxelGrid(dim=voxel_dim, bounds=scene_bounds)
    particles = ParticleSystem(count=particle_count, grid=voxel_grid)
    physical_params = ParameterSet(values=initial_params)

    for step in range(num_training_steps):
        # 2. Bind Grid to Particles (Sampling)
        particles.sample_from_grid(voxel_grid)

        # 3. Differentiable MPM Simulation
        # Sources do not give MPM internals; standard differentiable MPM advances velocity and position [G]
        velocity = differentiable_mpm_step(particles, physical_params)

        # 4. Grid-to-Particle (G2P) / Particle-to-Grid (P2G)
        # Advect fields using material derivative conservation
        voxel_grid.advect_from_particles(particles, velocity)

        # 5. Render Images
        rendered_frames = []
        for frame_idx, ray_set in enumerate(video_frames.rays):
            color = volume_render(voxel_grid, ray_set)
            rendered_frames.append(color)

        # 6. Compute Loss
        loss = mean_squared_error(rendered_frames, video_frames.gt_colors)

        # 7. Backpropagate and Optimize
        gradients = compute_gradients(loss, [voxel_grid, physical_params])
        optimizer_step(gradients)

    return voxel_grid, physical_params

def volume_render(grid, ray):
    # Ray marching along s from s_min to s_max per the volume rendering integral
    T = 1.0
    accumulated_color = zeros(3)
    s = ray.origin + ray.direction * ray.s_min
    while s < ray.s_max:
        sigma = grid.query_density(s)
        c = grid.query_color(s, ray.direction)
        alpha = 1.0 - exp(-sigma * ray.step_size)
        weight = T * alpha
        accumulated_color += weight * c
        T *= (1.0 - alpha)
        s += ray.direction * ray.step_size
    accumulated_color += T * grid.background_color
    return accumulated_color

def differentiable_mpm_step(particles, params):
    # Sources do not give MPM internals; standard differentiable MPM advances velocity and position [G]
    return particles.advance_velocity_and_position(params)

def mean_squared_error(rendered, ground_truth):
    return mean((rendered - ground_truth) ** 2)

def compute_gradients(loss, variables):
    return gradient(loss, variables)

def optimizer_step(gradients):
    # Standard gradient-based update (e.g., Adam) [G]
    pass
```

## Operating characteristics
*   **Performance:** PAC-NeRF accelerates NeRF rendering by two orders of magnitude compared to standard dynamic NeRFs due to the Eulerian voxel representation [S1, unofficial].
*   **Data Efficiency:** By using a prescriptive physics model (MPM) rather than learning dynamics from scratch, it is more data-efficient and generalizable [S1, unofficial].
*   **Applicability:** Validated on elastic bodies, plasticine, sand, and Newtonian/non-Newtonian fluids [S1, unofficial].
*   **Limitations:** Requires multi-view video input. The method does not require known object geometries or watertight mesh representations [S1, unofficial].

## Background
PAC-NeRF was introduced to address the challenge of inferring geometric and physical properties from visual observations without assuming object geometry or topology [S1, unofficial]. It builds on [Voxel and Grid Representations](18218-voxel-and-grid-representations.md) and the Material Point Method (MPM) for differentiable physics simulation [S1, unofficial]. Previous dynamic NeRF variants (e.g., D-NeRF) learned dynamics from scratch, requiring significant data and lacking interpretability [S1, unofficial]. PAC-NeRF integrates these fields to enable system identification for a wide range of continuum materials [S1, unofficial].

## Sources
[S1] PAC-NeRF: Physics Augmented Continuum Neural Radiance Fields for Geometry-Agnostic System Identification, https://arxiv.org/abs/2303.05512v1, fetched 2026-10-26 (unofficial)
