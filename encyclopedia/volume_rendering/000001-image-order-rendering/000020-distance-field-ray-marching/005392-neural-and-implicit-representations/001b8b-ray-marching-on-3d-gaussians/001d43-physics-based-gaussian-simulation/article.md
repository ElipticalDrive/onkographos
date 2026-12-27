# Physics-based Gaussian Simulation
## Overview
Physics-based Gaussian Simulation integrates continuum mechanics or particle dynamics directly into 3D Gaussian Splatting (3DGS), treating each Gaussian kernel as a discrete physical particle with volume [S1][S2, unofficial][S3, unofficial]. Unlike standard 3DGS which optimizes static appearance, this approach couples physical state (position, velocity, deformation) with radiometric properties to enable physically accurate dynamics, real-time interaction, and editing of high-fidelity virtual content [S1][S2, unofficial][S3, unofficial].

## How it works
**Inputs and Outputs**
**Inputs:**
1. Initial 3DGS representation: A set of $N$ Gaussians $\{G_i\}_{i=1}^N$, where each $G_i$ is defined by mean position $\mu_i$, covariance matrix $\Sigma_i$, opacity $\alpha_i$, and spherical harmonic coefficients for color $c_i$ [S1][S2, unofficial][S3, unofficial].
2. Physical parameters: Mass $m_i$ and velocity $v_i$ learned from input video (Spring-Gaus) [S3, unofficial].

**Outputs:**
1. Updated Gaussian parameters: New positions $\mu'_i$ and velocities $v'_i$ [S1][S2, unofficial][S3, unofficial].
2. Rendered image: Computed via standard 3DGS rasterization using the updated physical state [S1][S2, unofficial][S3, unofficial].

**Data Structures**
The core data structure extends the standard 3DGS attribute list with physics-specific fields:
* **Position ($\mu$):** 3D vector $(x, y, z)$ [S1][S2, unofficial][S3, unofficial].
* **Velocity ($v$):** 3D vector $(v_x, v_y, v_z)$ [S3, unofficial].
* **Mass ($m$):** Scalar value, learned from input video [S3, unofficial].
* **Normals:** Applied to each Gaussian kernel to align with the surface normal and improve simulation and rendering [S1][S2, unofficial][S3, unofficial].

**Steps**
1. **Initialization:** Assign physical properties like mass and velocity learned from input video [S3, unofficial].
2. **Physics Simulation Step:** Compute forces and update state based on the selected physics model:
   * *Continuum Mechanics (PhysGaussian):* Employs discrete particle clouds for physically-based dynamics through continuum deformation of Gaussian kernels [S3, unofficial].
   * *Position-Based Dynamics (Gaussian Splashing):* Combines 3DGS and position-based dynamics (PBD) to manage rendering, view synthesis, and solid/fluid dynamics cohesively [S1][S2, unofficial][S3, unofficial].
   * *Spring-Mass (Spring-Gaus):* Applies the spring–mass model to the modeling of dynamic 3DGS [S3, unofficial].
   * Update velocity and position using a numerical integrator [S3, unofficial].
3. **Rendering Step:** Rasterize the updated Gaussians using standard 3DGS alpha blending [S1][S2, unofficial][S3, unofficial]. VR-GS uses deferred shading to avoid blending artifacts from multiple shading calculations [S3, unofficial]. GaussianShader enriches Gaussians with material parameters (diffusiveness, specularity, roughness, normals) to handle specular and reflective objects and enhance dynamic surface reflections [S1][S2, unofficial][S3, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def physics_based_gaussian_simulation(gaussians, dt, variant):
    """
    Simulate physics for a set of 3D Gaussians.
    
    Args:
        gaussians: List of Gaussian objects with attributes:
            - mu: (3,) position vector
            - v: (3,) velocity vector
            - m: float mass
            - type: str ('continuum', 'pbd', 'spring_mass')
        dt: float time step
        variant: str ('continuum', 'pbd', 'spring_mass')
        
    Returns:
        Updated list of Gaussians
    """
    for g in gaussians:
        # Compute internal/external forces based on the selected physics model
        if variant == 'continuum':
            # PhysGaussian: continuum deformation of Gaussian kernels
            # Force calculation details not given in the sources.
            F = (0.0, 0.0, 0.0)
        elif variant == 'pbd':
            # Gaussian Splashing: Position-Based Dynamics for solid/fluid
            # Constraint projection details not given in the sources.
            F = (0.0, 0.0, 0.0)
        elif variant == 'spring_mass':
            # Spring-Gaus: spring-mass model between neighboring Gaussians
            # Spring force calculation details not given in the sources.
            F = (0.0, 0.0, 0.0)
            
        # Integrate velocity and position using semi-implicit Euler [G]
        if g.m > 0:
            a = (F[0] / g.m, F[1] / g.m, F[2] / g.m)
            g.v = (g.v[0] + a[0] * dt, g.v[1] + a[1] * dt, g.v[2] + a[2] * dt)
        g.mu = (g.mu[0] + g.v[0] * dt, g.mu[1] + g.v[1] * dt, g.mu[2] + g.v[2] * dt)
    return gaussians
```

**Parameters**
* **Time Step ($\Delta t$):** Not given in the sources [S1][S2, unofficial][S3, unofficial].
* **Mass ($m$):** Learned from input video [S3, unofficial].
* **Material Properties:** Not given in the sources [S1][S2, unofficial][S3, unofficial].

**Edge Cases and Pitfalls**
* Not given in the sources [S1][S2, unofficial][S3, unofficial].

## Subtopics

### VR-GS
* **What it is:** A physical dynamics-aware interactive Gaussian Splatting system for VR [S3, unofficial].
* **Difference:** Focuses on real-time editing of high-fidelity virtual content with precise interaction and manipulation controllability [S3, unofficial].
* **When to choose:** When rendering in VR environments requiring physically-based dynamics and deferred shading to avoid blending artifacts [S3, unofficial].
* **Link:** VR-GS

### Spring-Gaus
* **What it is:** A method that applies the spring–mass model to the modeling of dynamic 3DGS [S3, unofficial].
* **Difference:** Learns physical properties like mass and velocity from input video, allowing them to be edited for real-world simulation [S3, unofficial].
* **When to choose:** When simulating deformable objects with spring-based constraints derived from video data [S3, unofficial].
* **Link:** Spring-Gaus

## Operating characteristics
### Time and Memory Complexity
* **Time:** Not given in the sources [S1][S2, unofficial][S3, unofficial].
* **Memory:** Additional memory for velocity, mass, and neighbor lists [S3, unofficial].

### Measured Performance
* **Hardware:** Not given in the sources [S1][S2, unofficial][S3, unofficial].
* **Resolution:** Not given in the sources [S1][S2, unofficial][S3, unofficial].
* **Scene:** Dynamic scenes with interacting objects [S3, unofficial].

### Scaling
* Not given in the sources [S1][S2, unofficial][S3, unofficial].

### Strengths and Limitations
* **Strengths:** Physically accurate dynamics, real-time interaction, high-fidelity rendering [S3, unofficial].
* **Limitations:** Not given in the sources [S1][S2, unofficial][S3, unofficial].

### When to Use
* Use for dynamic, interactive scenes requiring physical realism [S3, unofficial].

## Background
### Origin
* **PhysGaussian:** Integrates physics-based continuum mechanics directly within 3DGS [S1][S2, unofficial].
* **Gaussian Splashing:** Combines 3DGS with Position-Based Dynamics (PBD) for fluids [S1][S2, unofficial].
* **VR-GS:** Physical dynamics-aware interactive Gaussian Splatting for VR [S3, unofficial].
* **Spring-Gaus:** Applies spring-mass model to dynamic 3DGS [S3, unofficial].

### History
* Developed as extensions to 3DGS to enable animation and dynamic content [S1][S2, S3, unofficial].
* Addresses the gap between generated and manually crafted 3D content in VR/AR [S3, unofficial].

### Applications
* VR/AR environments, robotics, autonomous driving, and dynamic scene editing [S3, unofficial].

## Sources
[S1] From Volume Rendering to 3D Gaussian Splatting: Theory and Applications, https://doi.org/10.1109/sibgrapi67909.2025.11223276, fetched 2026-10-26
[S2] From Volume Rendering to 3D Gaussian Splatting, https://www.visgraf.impa.br/Data/RefBib/PS_PDF/tutorial-sib2025/tutorial-sib2025.pdf, fetched 2026-10-28 (unofficial)
[S3] PDF Recent advances in 3D Gaussian splatting - Springer, https://link.springer.com/content/pdf/10.1007/s41095-024-0436-y.pdf, fetched 2026-10-29 (unofficial)
