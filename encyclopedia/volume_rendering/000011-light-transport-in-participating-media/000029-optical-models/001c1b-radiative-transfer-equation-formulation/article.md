# Radiative Transfer Equation Formulation

Also called: Time-dependent Radiative Transfer Equation, Time-dependent RTE, Transient Radiative Transfer Equation, Time-Dependent Radiative Transfer (TDRT), TDRT equation

## Overview
The Radiative Transfer Equation (RTE) is an integro-differential equation that governs the radiation field in a medium that absorbs, emits, and scatters radiation [S1, S2, unofficial][S3][S4, unofficial][S5][S6, unofficial][S7][S8, unofficial][S9][S10, unofficial][S11][S12, book][S13][S14, S15, S16, S17, unofficial][S18][S19, unofficial]. It defines the change of radiance along a direction as a ray propagates through a participating medium, accounting for extinction (absorption and out-scattering) and augmentation (in-scattering and emission) [S1, S2, unofficial][S3][S4, unofficial][S5][S6, unofficial][S7][S8, unofficial][S9][S10, unofficial][S11][S12, book][S13][S14, S15, S16, S17, unofficial][S18][S19, unofficial]. Unlike the [Standard volume rendering equation](1165-standard-volume-rendering-equation.md), which often assumes straight-line ray transport and neglects multiple scattering in its basic form, or the [Refractive Radiative Transfer Equation](15236-refractive-radiative-transfer-equation.md), which accounts for bending light paths, the standard RTE formulation assumes straight-line propagation in homogeneous or spatially varying media where the index of refraction is constant [S1, unofficial][S7][S10, S19, unofficial]. It serves as the foundational physical model for all volume rendering methods, from which the [Volume Rendering Equation](2098-volume-rendering-equation.md) is derived [S2, unofficial][S3][S19, unofficial].

## How it works
**Inputs:**
*   Position $\mathbf{x} \in \mathbb{R}^3$ [S1, S2, unofficial].
*   Direction $\boldsymbol{\omega} \in \mathbb{S}^2$ (unit vector) [S1, unofficial][S5].
*   Time $t$ (for time-dependent form) or path length $s$ (for steady-state formulation) [S7, S13].
*   Medium properties:
    *   Extinction coefficient $\sigma_t(\mathbf{x}) = \sigma_a(\mathbf{x}) + \sigma_s(\mathbf{x})$, where $\sigma_a$ is absorption and $\sigma_s$ is scattering [S1, unofficial][S5][S16, S19, unofficial].
    *   Scattering coefficient $\sigma_s(\mathbf{x})$ [S1, unofficial][S5][S19, unofficial].
    *   Phase function $f_p(\mathbf{x}, \boldsymbol{\omega}', \boldsymbol{\omega})$, normalized such that $\int_{\mathbb{S}^2} f_p(\mathbf{x}, \boldsymbol{\omega}', \boldsymbol{\omega}) d\boldsymbol{\omega}' = 1$ [S1, S19, unofficial].
    *   Emissive term $L_e(\mathbf{x}, \boldsymbol{\omega})$ [S1, S8, S19, unofficial].
    *   External source term $Q(\mathbf{x}, \boldsymbol{\omega})$ [S5, S7, S13].

**Outputs:**
*   Radiance $L(\mathbf{x}, \boldsymbol{\omega})$, the specific intensity of light at position $\mathbf{x}$ in direction $\boldsymbol{\omega}$ [S1, S2, unofficial][S5][S6, S10, unofficial].

**Data Structures:**
*   Radiance field $L$: A 6-dimensional function (3 for position, 2 for direction, 1 for frequency/time) [S2, S6, S10, unofficial]. In discrete implementations, this is often stored as a 3D grid for spatial coordinates and a spherical harmonic basis or discrete directions for angular coordinates [S5][S10, unofficial].
*   Coefficient fields: $\sigma_t(\mathbf{x})$, $\sigma_s(\mathbf{x})$, $L_e(\mathbf{x}, \boldsymbol{\omega})$ stored as 3D grids [S1, unofficial][S5][S19, unofficial].

**Formulas:**
The differential form of the steady-state RTE is given by [S1, unofficial][S5, S7, S9][S12, book][S16, S17, unofficial]:

$$ (\boldsymbol{\omega} \cdot \nabla) L(\mathbf{x}, \boldsymbol{\omega}) = -\sigma_t(\mathbf{x}) L(\mathbf{x}, \boldsymbol{\omega}) + \sigma_s(\mathbf{x}) \int_{\mathbb{S}^2} f_p(\mathbf{x}, \boldsymbol{\omega}', \boldsymbol{\omega}) L(\mathbf{x}, \boldsymbol{\omega}') d\boldsymbol{\omega}' + Q(\mathbf{x}, \boldsymbol{\omega}) $$

Where:
*   $\boldsymbol{\omega} \cdot \nabla$ is the directional derivative along the ray [S1, unofficial][S5, S7, S9][S12, book][S16, S17, unofficial].
*   $-\sigma_t(\mathbf{x}) L(\mathbf{x}, \boldsymbol{\omega})$ represents extinction (loss due to absorption and out-scattering) [S1, unofficial][S5, S7, S9][S12, book][S16, S17, unofficial].
*   $\sigma_s(\mathbf{x}) \int_{\mathbb{S}^2} f_p(\mathbf{x}, \boldsymbol{\omega}', \boldsymbol{\omega}) L(\mathbf{x}, \boldsymbol{\omega}') d\boldsymbol{\omega}'$ represents in-scattering (gain from other directions) [S1, unofficial][S5, S7, S9][S12, book][S16, S17, unofficial].
*   $Q(\mathbf{x}, \boldsymbol{\omega})$ is the source term, often including emission $L_e$ [S5, S7, S13].

The time-dependent RTE (TDRT) introduces an artificial time variable $s$ (units of length, $s=vt$) to formulate the problem as an initial value problem [S7, S13][S14, S15, unofficial]:

$$ \left( \frac{\partial}{\partial s} + \boldsymbol{\omega} \cdot \nabla + \sigma_t(\mathbf{x}) \right) L(s, \mathbf{x}, \boldsymbol{\omega}) = \sigma_s(\mathbf{x}) \int_{\mathbb{S}^2} f_p(\mathbf{x}, \boldsymbol{\omega}', \boldsymbol{\omega}) L(s, \mathbf{x}, \boldsymbol{\omega}') d\boldsymbol{\omega}' + Q(s, \mathbf{x}, \boldsymbol{\omega}) $$

With initial condition $L(0, \mathbf{x}, \boldsymbol{\omega}) = 0$ [S15, unofficial]. The steady-state solution is the limit as $s \rightarrow \infty$ [S15, unofficial].

**Steps to Solve (Integral Form):**
1.  Identify the directional derivative operator $\boldsymbol{\omega} \cdot \nabla$ as $\frac{\partial}{\partial s}$ along the ray [S10, unofficial].
2.  Multiply the differential equation by the integrating factor $e^{\tau(\mathbf{x}_0, \mathbf{x})}$, where $\tau$ is the optical depth [S10, unofficial].
3.  Integrate from the boundary point $\mathbf{x}_0$ (where radiance $L_0$ is known) to the current position $\mathbf{x}$ [S10, S19, unofficial].
4.  Apply the decomposition of optical depth $\tau(\mathbf{x}_0, \mathbf{x}) = \tau(\mathbf{x}_0, \mathbf{x}') + \tau(\mathbf{x}', \mathbf{x})$ to separate the boundary term from the integral term [S10, unofficial].
5.  The resulting integral equation for radiance $L(\mathbf{x}, \boldsymbol{\omega})$ is [S19, unofficial]:

$$ L(\mathbf{x}, \boldsymbol{\omega}) = T(\mathbf{x}_S, \mathbf{x}) L(\mathbf{x}_S, \boldsymbol{\omega}) + \int_0^{\|\mathbf{x} - \mathbf{x}_S\|} T(\mathbf{x}', \mathbf{x}) \left[ L_e(\mathbf{x}', \boldsymbol{\omega}) + \sigma_s(\mathbf{x}') \int_{\mathbb{S}^2} f_p(\mathbf{x}', \boldsymbol{\omega}', \boldsymbol{\omega}) L(\mathbf{x}', \boldsymbol{\omega}') d\boldsymbol{\omega}' \right] ds' $$

Where:
*   $\mathbf{x}_S$ is the intersection point with the opaque surface or medium boundary, found by raycasting from $\mathbf{x}$ in direction $-\boldsymbol{\omega}$ [S19, unofficial].
*   $T(\mathbf{a}, \mathbf{b}) = \exp \left( -\int_0^{\|\mathbf{a} - \mathbf{b}\|} \sigma_e(\mathbf{b} - t\boldsymbol{\omega}_{\mathbf{a}\mathbf{b}}) dt \right)$ is the transmittance from $\mathbf{a}$ to $\mathbf{b}$ [S19, unofficial].
*   $\boldsymbol{\omega}_{\mathbf{a}\mathbf{b}}$ is the unit vector from $\mathbf{b}$ to $\mathbf{a}$ [S19, unofficial].
*   $\sigma_e(\mathbf{x})$ is the extinction coefficient [S19, unofficial].

**Pseudocode:**
The following pseudocode computes the radiance at a point $\mathbf{x}$ along direction $\boldsymbol{\omega}$ by solving the integral form of the RTE, assuming a single scattering approximation for the in-scattering term (or using a pre-computed incident radiance field $L_i$) [S19, unofficial].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def sample_uniform_sphere():
    """Returns a random unit vector uniformly distributed on the sphere."""
    u1 = random.uniform(0, 1)
    u2 = random.uniform(0, 1)
    theta = 2 * math.pi * u1
    phi = math.acos(1 - 2 * u2)
    return (math.sin(phi) * math.cos(theta), math.sin(phi) * math.sin(theta), math.cos(phi))

def solve_rte_integral(x, omega, sigma_t, sigma_s, phase_function, L_emission, L_incident, raycast_func):
    """
    Computes radiance L(x, omega) using the integral form of the RTE.
    
    Args:
        x: Current position (3D vector).
        omega: View direction (unit vector).
        sigma_t: Function returning extinction coefficient at position.
        sigma_s: Function returning scattering coefficient at position.
        phase_function: Function returning phase function value for directions.
        L_emission: Function returning emitted radiance at position.
        L_incident: Function returning incident radiance from other directions (pre-computed or approximated).
        raycast_func: Function to find surface intersection x_S in direction -omega.
        
    Returns:
        Radiance L at x in direction omega.
    """
    # Step 1: Find the boundary/surface intersection
    x_S = raycast_func(x, -omega)
    
    # Step 2: Compute transmittance from surface to current point
    # T(x_S, x) = exp(-integral of sigma_e from x_S to x)
    path_length = math.sqrt(sum((x[i] - x_S[i])**2 for i in range(3)))
    avg_sigma_t = (sigma_t(x) + sigma_t(x_S)) / 2.0
    optical_depth_surface = avg_sigma_t * path_length
    transmittance_surface = math.exp(-optical_depth_surface)
    
    # Step 3: Compute boundary contribution
    # L(x_S, omega) is the radiance entering the volume from the surface
    L_boundary = L_emission(x_S, omega)
    boundary_term = transmittance_surface * L_boundary
    
    # Step 4: Compute volumetric contribution (emission + in-scattering)
    # Integral from 0 to distance from x_S to x
    volumetric_term = 0.0
    num_steps = 100
    step_size = path_length / num_steps
    
    for i in range(num_steps):
        s_prime = i * step_size
        x_prime = tuple(x_S[i] + s_prime * omega[i] for i in range(3))
        
        # Transmittance from x_prime to x
        dist_prime = math.sqrt(sum((x[i] - x_prime[i])**2 for i in range(3)))
        optical_depth_vol = avg_sigma_t * dist_prime
        transmittance_vol = math.exp(-optical_depth_vol)
        
        # Source term at x_prime: Emission + In-scattering
        emission = L_emission(x_prime, omega)
        
        # Approximate in-scattering term: sigma_s * integral(f_p * L_i domega')
        # Using Monte Carlo integration over the sphere
        num_samples = 100
        in_scattering_sum = 0.0
        for _ in range(num_samples):
            omega_prime = sample_uniform_sphere()
            f_p = phase_function(x_prime, omega_prime, omega)
            L_i = L_incident(x_prime, omega_prime)
            in_scattering_sum += f_p * L_i
        in_scattering = sigma_s(x_prime) * (in_scattering_sum / num_samples) * 4 * math.pi
        
        source_term = emission + in_scattering
        volumetric_term += transmittance_vol * source_term * step_size
        
    return boundary_term + volumetric_term
```

**Parameters:**
*   $\sigma_t$: Extinction coefficient, units $m^{-1}$ [S2, S6, S10, unofficial].
*   $\sigma_s$: Scattering coefficient, units $m^{-1}$ [S2, S6, S10, unofficial].
*   $f_p$: Phase function, dimensionless, normalized to $4\pi$ or $1$ depending on convention [S1, unofficial][S5, S13][S19, unofficial].
*   $L_e$: Emissive radiance, units $W/(sr \cdot m^2)$ [S4, S19, unofficial].
*   Albedo $\Lambda = \sigma_s / \sigma_t$, ratio of scattering to extinction [S19, unofficial].

**Edge Cases and Pitfalls:**
*   The RTE is an integro-differential equation with no general analytical solution [S9].
*   Calculating all four types of interactions (emission, in-scattering, absorption, out-scattering) at each differential step is a very expensive process [S18].
*   The model neglects diffraction, interference, wave-character, and polarization, operating on a macroscopic scale based on geometrical optics [S2, S10, unofficial].

## Subtopics

### [Standard volume rendering equation](1165-standard-volume-rendering-equation.md)
The standard volume rendering equation computes the final pixel color by integrating the light emitted or scattered by a participating medium along a camera ray, attenuated by the medium's extinction. It solves the problem of synthesizing images from 3D volumetric data (such as smoke, clouds, or medical scans) by treating the scene as a continuous field of density and color, rather than a collection of surfaces. Unlike [Green's Propagator for Participating Media](1222-green-s-propagator-for-participating-media.md), which focuses on the propagation of light through the medium's internal structure, or [Refractive Radiative Transfer Equation](15236-refractive-radiative-transfer-equation.md), which accounts for bending light paths, the standard equation assumes straight-line ray transport and typically neglects multiple scattering within the volume for its basic form. It serves as the foundational integral for [NeRF Rendering Formula](1362-nerf-rendering-formula.md) and [Discrete Volume Transmittance Integration](3905-discrete-volume-transmittance-integration.md).

### [Green's Propagator for Participating Media](1222-green-s-propagator-for-participating-media.md)
The Green's propagator $G$ is the fundamental solution to the homogeneous time-dependent radiative transfer equation (TDRT), representing the radiance at a point $\mathbf{x}$ in direction $\vec{\omega}$ after traveling a path length $s$, resulting from a point directional light source at $\mathbf{x}'$ in direction $\vec{\omega}'$. It serves as the kernel for computing the full radiance field via convolution with the initial source distribution, effectively decoupling the medium's transport properties from the specific light source configuration. Unlike the [Standard volume rendering equation](1165-standard-volume-rendering-equation.md) which integrates emission and scattering along a single ray, the propagator formulation treats light transport as a linear evolution operator, allowing the superposition of contributions from arbitrary source distributions.

### [Volume Rendering Equation](2098-volume-rendering-equation.md)
The Volume Rendering Equation computes the outgoing radiance at a camera pixel by integrating the emission and scattering of light along a ray passing through a participating medium, attenuated by the accumulated transmittance. It solves the problem of visualizing continuous density fields (such as gas, fog, or clouds) by avoiding the "dots with glow" artifact of discrete particle rendering, instead producing a diffuse, physically plausible gas cloud appearance. Unlike the Standard volume rendering equation which often assumes pre-computed scalar fields and simple compositing, this method explicitly formulates the radiative transfer differential equation, allowing for the construction of emission and absorption fields directly from particle distributions (e.g., SPH) or volume grids.

### [Similarity Theory / High-Order Similarity Relations](10236-similarity-theory-high-order-similarity-relations.md)
Similarity Theory identifies equivalence classes within the Radiative Transfer Equation (RTE) parameter space, where distinct sets of scattering parameters produce identical or approximately identical solution radiance fields, provided the radiance is band-limited in the spherical harmonics domain. It enables the replacement of difficult-to-simulate scattering parameters with equivalent parameters that reduce the number of scattering events required, thereby accelerating forward rendering. Unlike first-order methods like the diffusion approximation, which only preserve the first Legendre moment and assume linear anisotropy, higher-order similarity relations preserve higher angular frequencies of the phase function, offering finer partitions of the parameter space and higher accuracy for complex scattering behaviors.

### [Refractive Radiative Transfer Equation](15236-refractive-radiative-transfer-equation.md)
The Refractive Radiative Transfer Equation (RRTE) is a generalization of the standard Radiative Transfer Equation (RTE) for participating media that possess a spatially varying index of refraction $n(\mathbf{x})$. It solves the problem of modeling light transport in heterogeneous media where light rays follow curved trajectories due to continuous refraction, ensuring strict conservation of energy. Unlike the [Standard volume rendering equation](1165-standard-volume-rendering-equation.md) which assumes straight-line propagation, the RRTE accounts for the bending of light rays and the scaling of radiance by $1/n^2$ along these curved paths. It extends the [Radiative Transfer Equation Formulation](1194-radiative-transfer-equation-formulation.md) by incorporating Hamiltonian optics principles to handle the coupled position-direction dynamics in inhomogeneous refractive media.

## Operating characteristics
*   **Time Complexity:** The RTE is an integro-differential equation, and solving it directly is computationally expensive [S4, unofficial][S18]. The complexity depends on the number of spatial discretization points, angular discretization points (for the integral), and the number of scattering events [G].
*   **Memory Complexity:** Requires storing the radiance field, which is 6-dimensional (3 spatial, 2 angular, 1 frequency/time) [S2, S6, S10, unofficial]. This is often approximated using spherical harmonics or discrete directions to reduce memory usage [S5][S10, unofficial].
*   **Measured Performance:** Solving the full RTE for visualization requires significant computation and memory resources [S4, unofficial]. Approximations are required for interactive frame rates, such as neglecting scattering terms for low albedo media (smoke) [S4, unofficial].
*   **Strengths:** Physically accurate model for light transport in participating media. Accounts for all fundamental interactions: absorption, emission, and scattering [S2, unofficial][S3][S4, unofficial][S5][S6, unofficial][S7][S8, unofficial][S9][S10, unofficial][S11][S12, book][S13][S14, S15, S16, S17, unofficial][S18][S19, unofficial].
*   **Limitations:** Computationally expensive. No general analytical solution. Neglects wave effects (diffraction, interference, polarization) [S2, unofficial][S9][S10, unofficial].
*   **When to Use:** When physically accurate rendering of participating media (smoke, fog, clouds, fire) is required, and computational resources allow for solving the full RTE or its approximations [S2, S4, unofficial][S18].
*   **When Not to Use:** For simple volumetric effects where scattering can be neglected (use [Emission-Absorption Volume Rendering](4040-emission-absorption-volume-rendering.md)), or for real-time applications with limited resources where approximations are necessary [S4, unofficial][S18].

## Background
The Radiative Transfer Equation (RTE) was defined in its modern form by Subrahmanyan Chandrasekhar in the book "Radiative Transfer," published in 1950 [S1, unofficial][S5][S8, unofficial]. It is based on energy conservation principles and linear transport theory [S3][S10, unofficial]. In computer graphics, the equation of transfer for light was introduced by Kajiya in 1986 [S2, S6, S10, unofficial]. Other models include the emission-absorption model by Hege (1993) and the density-emitter model by Sabella (1988) [S2, S6, unofficial]. The RTE is the basis for all volume rendering methods [S2, S6, unofficial]. It is used in various fields, including atmospheric science, astrophysics, and nuclear engineering, as well as in computer graphics for realistic visualization of participating media [S1, S2, unofficial][S3][S4, unofficial][S5][S6, unofficial][S7][S8, unofficial][S9][S10, unofficial][S11][S12, book][S13][S14, S15, S16, S17, unofficial][S18][S19, unofficial].

## Sources
[S1] From the Radiative Transfer Equation to the Volume Rendering Equation, https://scratchapixel.com/lessons/3d-basic-rendering/volume-rendering-for-developers/volume-rendering-summary-equations.html, fetched 2026-10-25 (unofficial)
[S2] Direct Volume Rendering Techniques, https://www.scribd.com/document/853597780/VIS-Modules-06-Direct-Volume-Rendering, fetched 2026-10-25 (unofficial)
[S3] Physics-based differentiable rendering, https://doi.org/10.1145/3388769.3407454, fetched 2026-10-29
[S4] Smokeview (Version 6) A Tool for Visualizing Fire Dynamics Simulation Data Volume II : Technical Reference Guide, https://doi.org/10.6028/nist.sp.1017-2, fetched 2026-10-26 (unofficial)
[S5] High-order similarity relations in radiative transfer, https://doi.org/10.1145/2601097.2601104, fetched 2026-10-26
[S6] [PDF] Direct Volume Rendering | CGL @ ETHZ, https://cgl.ethz.ch/teaching/former/scivis_07/Notes/stuff/StuttgartCourse/VIS-Modules-06-Direct_Volume_Rendering.pdf, fetched 2026-10-26 (unofficial)
[S7] Path Integration for Light Transport in Volumes, https://doi.org/10.2312/egwr/egwr03/052-063, fetched 2026-10-26
[S8] [Graphics] Volume Rendering - GitHub Pages, https://leeyngdo.github.io/blog/computer-graphics/2024-03-28-volume-rendering/, fetched 2026-10-27 (unofficial)
[S9] 14 Rendering Volume and Subsurface Scattering - Foundations of Visual ..., https://learnvisualcomputing.github.io/rendering-rte.html, fetched 2026-10-27
[S10] Volume Rendering Mathematical Models and Algorithmic Aspects, https://core.ac.uk/works/16970577, fetched 2026-10-29 (unofficial)
[S11] Light Transport II: Volume Rendering / The Equation of Transfer, https://pbr-book.org/4ed/Light_Transport_II_Volume_Rendering/The_Equation_of_Transfer.html, fetched 2026-10-27
[S12] Light Transport II: Volume Rendering / The Equation of Transfer, https://www.pbr-book.org/3ed-2018/Light_Transport_II_Volume_Rendering/The_Equation_of_Transfer.html, fetched 2026-10-27 (book)
[S13] PDF Practical Rendering of Multiple Scattering Effects in Participating Media, https://cseweb.ucsd.edu/~ravir/HRPIEG.pdf, fetched 2026-10-28
[S14] PDF Practical Rendering of Multiple Scattering Effects in ParticipatingMedia, https://www.cs.cornell.edu/courses/cs667/2005sp/readings/premoze04.pdf, fetched 2026-10-28 (unofficial)
[S15] Concepts for Volume Rendering, https://jtessen.people.clemson.edu/reports/papers_files/volumerendering.pdf, fetched 2026-10-29 (unofficial)
[S16] PDF Real-Time Light Transport in Analytically Integrable Participating Media, https://cgg.mff.cuni.cz/~tomas/publications/pub-thesis-real-time-scattering/thesis.pdf, fetched 2026-10-29 (unofficial)
[S17] A Null-Scattering Path Integral Formulation of Light Transport, https://www.scribd.com/document/1067625811/A-Null-scattering-Path-Integral-Formulation-of-Light-Transport, fetched 2026-10-29 (unofficial)
[S18] Perceptual rendering of participating media, https://doi.org/10.1145/1278387.1278389, fetched 2026-10-30
[S19] ボリュームレンダリング方程式 (Volume Rendering Equation) 1, https://rayspace.xyz/CG/contents/VLTE1/, fetched 2026-10-30 (unofficial)
