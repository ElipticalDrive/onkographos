# PhysGaussian

Also called: 3D Gaussian MPM Simulation, MPM over Gaussians

## Overview
PhysGaussian is a physical simulation pipeline that treats reconstructed 3D Gaussian Splatting primitives as Material Point Method (MPM) particles to model the deformation and motion of soft tissue structures [S1]. It solves the problem of performing continuum mechanics simulations on neural rendering representations by coupling 3DGS with physics, allowing a single representation to serve for both high-fidelity rendering and dynamic simulation [S2, S3, unofficial]. Unlike sibling methods that may require complex mesh extraction or separate physics engines, PhysGaussian directly maps Gaussian properties to physical state, enabling the simulation of materials like cloth, jelly, sand, and snow within the Gaussian framework [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of static 3D Gaussians $\{G_i\}$ reconstructed from sparse-view projections (e.g., CT data) [S1].
*   **Output:** A sequence of deformed Gaussian states over time, visualized via voxelization or rasterization [S1].

**Data Structures:**
Each Gaussian $G_i$ is treated as an MPM particle. The particle stores:
*   **Geometric State:** Position $\mathbf{x}_i$, covariance matrix $\Sigma_i$ (defining shape/orientation), and opacity/color attributes [S1].
*   **Physical State:** Mass, velocity, and deformation state tracked per particle [S1].
*   **Voxel Grid:** A spatial hash or voxel grid is used to map particle positions for computing density and force interactions [S1].

**Parameters:**
*   **Young's Modulus ($E$):** $2 \times 10^6$ Pa (used for simplified "jelly" material model) [S1].
*   **Poisson's Ratio ($\nu$):** $0.4$ [S1].
*   **Density ($\rho$):** $200$ kg/m³ [S1].
*   **Environment:** Zero-gravity setting is used in demonstrations to isolate force effects [S1].

**Steps:**
1.  **Reconstruction:** Reconstruct the target object (e.g., coronary artery) from sparse-view projections to obtain a static set of 3D Gaussians [S1].
2.  **Particle Initialization:** Treat each Gaussian $G_i$ as an MPM particle. Assign physical properties (mass, stiffness) based on defined material parameters [S1].
3.  **Voxelization:** Voxelize the particle distribution to compute macroscopic motion and deformation fields. This step aggregates particle data into a grid for continuum mechanics calculations [S1].
4.  **Simulation Loop:**
    *   Compute internal forces using a simplified material model (e.g., "jelly" with Young's modulus $2 \times 10^6$, Poisson's ratio $0.4$) based on the deformation gradient [S1].
    *   Apply external forces (e.g., transient impulsive force) [S1].
    *   Update particle positions and velocities using MPM integration steps (momentum conservation, grid-to-particle transfer) [S1].
    *   Update Gaussian parameters ($\mathbf{x}_i, \Sigma_i$) to reflect the new physical state [S1].
5.  **Rendering:** Render the deformed Gaussians using standard differentiable rasterization [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Inputs: static_gaussians (list of objects with pos, cov, volume), dt, impulse_vector
# Parameters: E = 2e6, nu = 0.4, rho = 200, CELL_SIZE = 1.0, FORCE_X_MIN = 0.0, FORCE_X_MAX = 10.0
particles = []
for g in static_gaussians:
    particles.append({
        'pos': g.pos,
        'vel': [0.0, 0.0, 0.0],
        'F': [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        'mass': rho * g.volume, # Density is 200; volume calculation not specified [G]
        'E': E,
        'nu': nu
    })

def simulate(particles, dt):
    # 1. Voxelize particles to grid
    grid = {}
    for p in particles:
        gx, gy, gz = int(p['pos'][0] / CELL_SIZE), int(p['pos'][1] / CELL_SIZE), int(p['pos'][2] / CELL_SIZE)
        if (gx, gy, gz) not in grid: grid[(gx, gy, gz)] = []
        grid[(gx, gy, gz)].append(p)
        
    # 2. Compute internal forces
    for p in particles:
        # Deformation gradient F is updated from particle displacement relative to grid/neighbors
        # Stress uses simplified "jelly" model; exact constitutive formula not given [G]
        stress = compute_stress(p['F'], p['E'], p['nu'])
        force = compute_force_from_stress(stress, grid)
        p['vel'] += (force / p['mass']) * dt
        
    # 3. Apply external forces
    for p in particles:
        if p['pos'][0] > FORCE_X_MIN and p['pos'][0] < FORCE_X_MAX: # Region check not specified [G]
            p['vel'] += impulse_vector * dt
            
    # 4. Update positions
    for p in particles:
        p['pos'] += p['vel'] * dt
        
    # 5. Update Gaussian parameters
    for p in particles:
        p['gaussian'].pos = p['pos']
        # Covariance update from F is not specified [G]
        p['gaussian'].cov = update_covariance(p['F'])
        
    return particles

# Standard MPM operations (exact implementations not specified in sources [G])
def compute_stress(F, E, nu):
    # Standard linear elastic stress tensor calculation
    return F
def compute_force_from_stress(stress, grid):
    # Standard stress divergence over grid neighbors
    return [0.0, 0.0, 0.0]
def update_covariance(F):
    # Standard covariance update from deformation gradient
    return F
```

**Edge Cases and Pitfalls:**
*   **Precision:** The mapping from continuous Gaussian covariance to discrete MPM particle mass/shape requires careful volume estimation to ensure physical consistency [S1].
*   **Boundaries:** Zero-gravity settings are used to simplify validation; real-world applications may require gravity and boundary conditions [S1].
*   **Degenerate Input:** Sparse-view reconstruction artifacts (e.g., noise from NeRP/NAF) can lead to inaccurate physical properties if not filtered [S1].

## Subtopics

### [GASP](16066-gasp.md)
GASP integrates 3DGS with black-box physics engines by converting Gaussians to triangle faces for MPM simulation, avoiding mesh extraction artifacts.

### [MPM Simulation Framework](18583-mpm-simulation-framework.md)
The underlying physics engine using MPM to track deformation gradients and apply constitutive models for materials like cloth and sand.

## Operating characteristics
*   **Time Complexity:** Simulation performance is reported at ~250 ms per frame for >50,000 particles over 100 frames [S1].
*   **Memory Complexity:** Peak GPU memory usage is approximately 18 GB for the same configuration [S1].
*   **Hardware:** Tested on RTX 3090 GPU [S1].
*   **Strengths:** Enables real-time or near-real-time physical simulation of deformable objects using a single representation; suitable for clinical applications like surgical planning [S1].
*   **Limitations:** Performance scales with particle count; simplified material models (e.g., "jelly") may not capture complex tissue behavior accurately [S1].
*   **When to Use:** When physical interaction and deformation of soft tissues are required alongside high-quality rendering, particularly in medical or VR contexts [S1].

## Background
PhysGaussian was introduced in CVPR'24 [S3, unofficial]. It builds on the explicit nature of 3D Gaussian Splatting, which facilitates physical simulations similar to meshes, addressing the need for personalized treatment and surgical planning in clinical applications [S1]. The method couples 3DGS with continuum mechanics, specifically the Material Point Method (MPM), to handle dynamics such as deformation, fracture, and fluid-like behavior [S2, unofficial].

## Sources
[S1] 3DGR-CT: Sparse-view CT reconstruction with a 3D Gaussian representation, https://doi.org/10.1016/j.media.2025.103585, fetched 2026-10-26
[S2] Neural Rendering — Technologies & Tricks, https://www.chengjianglong.com/ml/3D-Neural_Rendering_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
[S3] Gaussian Splatting — All Variants Cheat Sheet, https://www.chengjianglong.com/ml/3D-Gaussian_Splatting_SOTA_Updated.html, fetched 2026-10-27 (unofficial)
