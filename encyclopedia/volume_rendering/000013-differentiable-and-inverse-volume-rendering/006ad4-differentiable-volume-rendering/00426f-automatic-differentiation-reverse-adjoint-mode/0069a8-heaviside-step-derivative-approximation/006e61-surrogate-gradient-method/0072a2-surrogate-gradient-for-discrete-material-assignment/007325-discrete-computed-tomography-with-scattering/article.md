# Discrete Computed Tomography with Scattering

Also called: Discrete CT with Scattering, Discrete assignment with scattering, Inverse CT with scattering, Inverse Rendering for Discrete X-Ray CT with Scattering

## Overview
Discrete Computed Tomography with Scattering extends the discrete material assignment framework to incorporate X-ray scattering effects, treating scattered photons as informative signal rather than noise [S1]. It solves the inverse problem of assigning each voxel to one of $K$ known materials by modeling both absorption and in-scattered radiance, addressing the non-linear coupling where material changes affect local scattering and global transmittance [S1]. Unlike absorptive discrete CT, this method accounts for the angular redistribution of energy via phase functions, enabling reconstruction in scenarios where scattering significantly contributes to the detector signal [S1].

## How it works
**Inputs and Outputs:**
*   **Inputs:** A set of $N$ X-ray projections (detector intensities $I_{\text{det}}$), a dictionary of $K$ candidate materials, each defined by absorption coefficient $\mu_a^{(k)}$, scattering coefficient $\mu_s^{(k)}$, and phase function $p^{(k)}$ [S1]. The geometry is defined by the source position, detector plane, and voxel grid [G].
*   **Outputs:** A discrete assignment map $X_i \in \{1, \dots, K\}$ for each voxel $i$, and the corresponding reconstructed volume [S1].

**Data Structures:**
1.  **Voxel Grid:** A 3D array storing the current material assignment $X_i$ for each voxel [S1].
2.  **Incident Radiance Grid ($L_i$):** A 3D voxel grid storing spherical harmonics (SH) coefficients [S1]. For each voxel, this stores the coefficients for the incident radiance field from the source, excluding direct illumination [S1]. The number of coefficients depends on the SH order $L$ [G].
3.  **Material Dictionary:** A list of $K$ materials, each containing:
    *   $\mu_a^{(k)}$: Absorption coefficient [S1].
    *   $\mu_s^{(k)}$: Scattering coefficient [S1].
    *   $p^{(k)}$: Phase function parameters (e.g., Henyey-Greenstein anisotropy $g$) [S1].
    *   $P^{(k)}$: Precomputed zonal harmonic coefficients for the phase function [S1].

**Precomputation:**
1.  For each material $k \in \{1, \dots, K\}$, expand the phase function $p^{(k)}(\boldsymbol{\omega}, \boldsymbol{\omega}')$ into zonal harmonics up to order $L$ [S1]:
    $$
    p^{(k)}(\boldsymbol{\omega}, \boldsymbol{\omega}') \approx \sum_{\ell=0}^L p_\ell^{(k)} Y_\ell^0(\boldsymbol{\omega} \cdot \boldsymbol{\omega}')
    $$
    where $Y_\ell^0$ are the zonal harmonic basis functions [S1].
2.  Store the coefficients $p_\ell^{(k)}$ for each material [S1].

**Optimization Loop:**
The method uses a surrogate gradient approach, clamping voxels to discrete candidates while optimizing a continuous relaxation for the loss calculation [S1]. The core differentiable step involves evaluating the loss for candidate materials without full re-simulation [S1].
1.  **Initialize:** Start with an initial material assignment or continuous relaxation [G].
2.  **Pass 1: Photon Tracing (Incident Radiance):**
    *   Trace $N_{\text{photons}}$ photons from the X-ray source using random walks [S1].
    *   For each photon, perform a random walk through the volume [G].
    *   At each step, deposit energy into the **Incident Radiance Grid ($L_i$)** based on the scattering events [S1].
    *   Store the deposited energy as spherical harmonics coefficients in the corresponding voxel [S1].
    *   *Note:* Direct illumination from the source is handled analytically and is not stored in $L_i$ [S1].
    *   *Constraint:* In the discrete assignment step, $L_i$ is held fixed to decouple per-voxel loss evaluation from global light transport [S1].
3.  **Pass 2: Camera Ray Tracing (Forward Model):**
    *   For each camera ray (detector pixel), traverse the voxel grid using DDA [S1].
    *   Compute the total intensity $I(\boldsymbol{\theta}, \mathbf{r})$ at the detector position $\mathbf{r}$ and angle $\boldsymbol{\theta}$ using Equation 18 [S1]:
        $$
        I(\boldsymbol{\theta}, \mathbf{r}) = I_{\text{abs}}(\boldsymbol{\theta}, \mathbf{r}) + \int_0^\infty \hat{\mu}_s(\boldsymbol{\theta}, \mathbf{r}(t)) L_s(\mathbf{r}(t)) dt
        $$
        where $I_{\text{abs}}$ is the absorbed intensity (Beer-Lambert law) and $L_s$ is the scattered radiance [S1].
    *   Compute the scattered radiance $L_s$ at each point $\mathbf{x}$ along the ray using the spherical integral of the phase function and incident radiance (Equation 19) [S1]:
        $$
        L_s(\boldsymbol{\theta}, \mathbf{x}, \boldsymbol{\omega}) = \int_{S^2} \hat{p}(\boldsymbol{\theta}, \mathbf{x}, \boldsymbol{\omega}, \boldsymbol{\omega}') L_i(\boldsymbol{\theta}, \mathbf{x}, \boldsymbol{\omega}') d\boldsymbol{\omega}'
        $$
    *   Using the SH expansion, this integral reduces to an inner product $\langle L_i, p \rangle$ [S1].
    *   Rotate the phase function expansion $P^{(k)}$ into the coordinate frame of the current material assignment for the voxel [S1].
4.  **Loss Evaluation and Gradient Step:**
    *   Compute the loss between the simulated detector intensities and the measured projections [G].
    *   For each voxel $i$, evaluate the loss for all $K$ candidate materials $k$ by locally updating the optical depth (Equation 17) [S1]:
        $$
        \tau_i(\boldsymbol{\theta}, \mathbf{r}; k) = \tau(\boldsymbol{\theta}, \mathbf{r}) - \hat{\mu}_i \Delta_i + \mu^{(k)} \Delta_i
        $$
        where $\tau$ is the optical depth, $\hat{\mu}_i$ is the current material's coefficient, $\mu^{(k)}$ is the candidate material's coefficient, and $\Delta_i$ is the voxel length along the ray [S1].
    *   This local update allows evaluating all $m$ candidate losses per voxel without retracing the ray [S1].
    *   Traverse each ray twice via DDA: first to compute the base optical depth and residual, then to accumulate per-voxel gradients [S1].
    *   Clamp each voxel to candidate materials while other voxels use their approximated values [S1].
    *   *Note:* The approximation of holding $L_i$ fixed does not propagate derivatives into the photon tracing portion of the two-pass scheme [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
import random

def discrete_ct_with_scattering(projections, geometry, materials, num_photons, sh_order):
    """
    Reconstructs discrete material assignments incorporating X-ray scattering.
    """
    K = len(materials)
    V = geometry.voxel_count
    voxel_assignments = [0] * V
    incident_radiance_grid = [[0.0] * (sh_order + 1) for _ in range(V)]
    
    phase_coeffs = []
    for mat in materials:
        coeffs = expand_zonal_harmonics(mat.anisotropy, sh_order)
        phase_coeffs.append(coeffs)
        
    for iteration in range(100): # Not given in the sources.
        incident_radiance_grid = trace_photons(geometry.source, geometry.voxels, materials, num_photons, sh_order)
        
        for i in range(V):
            current_k = voxel_assignments[i]
            best_loss = float('inf')
            best_k = current_k
            
            for k in range(K):
                tau_base = compute_base_optical_depth(geometry.rays, i)
                tau_candidate = tau_base - materials[current_k].mu_ext * geometry.voxel_length + materials[k].mu_ext * geometry.voxel_length
                
                scattered_radiance = inner_product_sh(incident_radiance_grid[i], phase_coeffs[k])
                intensity = compute_total_intensity(tau_candidate, scattered_radiance, geometry.source_intensity)
                loss = math.pow(intensity - projections[geometry.voxel_to_pixel(i)], 2)
                
                if loss < best_loss:
                    best_loss = loss
                    best_k = k
            
            voxel_assignments[i] = best_k
            
    return voxel_assignments

def expand_zonal_harmonics(anisotropy_g, L):
    coeffs = []
    for l in range(L + 1):
        coeff = (2 * l + 1) * (anisotropy_g ** l)
        coeffs.append(coeff)
    return coeffs

def trace_photons(source, voxels, materials, num_photons, sh_order):
    grid = [[0.0] * (sh_order + 1) for _ in range(len(voxels))]
    for _ in range(num_photons):
        pos = source.position
        dir_vec = source.direction
        weight = 1.0
        while True:
            voxel_idx = voxels.index_at(pos)
            if voxel_idx is None: break
            mat = materials[voxel_assignments[voxel_idx]]
            mu_ext = mat.mu_a + mat.mu_s
            step = -math.log(random.random()) / mu_ext
            pos = pos + dir_vec * step
            new_voxel_idx = voxels.index_at(pos)
            if new_voxel_idx is None: break
            energy = weight * step
            deposit_sh(grid, new_voxel_idx, dir_vec, energy, sh_order)
            if random.random() < mat.mu_s / mu_ext:
                dir_vec = sample_henyey_greenstein(mat.anisotropy, dir_vec)
                weight *= mat.mu_s / mu_ext
            else: break
    return grid

def deposit_sh(grid, voxel_idx, direction, energy, L):
    for l in range(L + 1):
        cos_theta = direction.z
        coeff = legendre_p(l, cos_theta)
        grid[voxel_idx][l] += energy * coeff

def legendre_p(l, x):
    if l == 0: return 1.0
    if l == 1: return x
    p_prev, p_curr = 1.0, x
    for i in range(2, l + 1):
        p_next = ((2 * i - 1) * x * p_curr - (i - 1) * p_prev) / i
        p_prev, p_curr = p_curr, p_next
    return p_curr

def sample_henyey_greenstein(g, incident_dir):
    cos_theta = ((1 - g**2) / (1 - g + 2*g*random.random())) - g
    sin_theta = math.sqrt(max(0, 1 - cos_theta**2))
    phi = 2 * math.pi * random.random()
    return rotate_vector(incident_dir, sin_theta, cos_theta, phi)

def rotate_vector(v, sin_t, cos_t, phi):
    x, y, z = v
    x_new = x * (cos_t + (1 - cos_t) * (1 - sin_t**2)) + y * (1 - cos_t) * sin_t * math.cos(phi) - z * sin_t * math.sin(phi)
    y_new = x * (1 - cos_t) * sin_t * math.cos(phi) + y * (cos_t + (1 - cos_t) * sin_t**2) + z * (1 - cos_t) * sin_t * math.sin(phi)
    z_new = x * sin_t * math.sin(phi) + y * (1 - cos_t) * sin_t * math.sin(phi) + z * cos_t
    return (x_new, y_new, z_new)
```

**Parameters:**
*   **Spherical Harmonics Order ($L$):** 4 (used in the scattering reconstruction experiment) [S1].
*   **Anisotropy ($g$):** Range $[0.4, 0.5]$ for Henyey-Greenstein phase functions [S1].
*   **Number of Photons:** 5 million (used in the scattering experiment) [S1].

**Edge Cases and Pitfalls:**
*   **Fixed Incident Radiance:** Holding $L_i$ fixed during the discrete assignment step means derivatives are not propagated into the photon tracing portion of the two-pass scheme [S1]. This is an approximation; a fully differentiable scattering implementation is future work [S1].
*   **Non-linearity:** The system is non-linear because changing a voxel's material affects both its local scattering properties and the transmittance of scattered light from other voxels to the camera [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Measured Performance:** The method achieves high-fidelity reconstructions in synthetic experiments with 5 million photons and SH order 4 [S1].
*   **Strengths:** Incorporates scattering information, which can improve reconstruction accuracy compared to absorptive-only methods [S1]. Decouples per-voxel loss evaluation from global light transport, enabling efficient discrete assignment [S1].
*   **Limitations:** The fixed incident radiance approximation limits gradient accuracy [S1].
*   **When to Use:** When X-ray scattering is significant and contributes useful information to the detector signal, and a discrete material assignment is required [S1].

## Background
*   **Origin:** The method extends the work of Geva et al. [2018], who solved an inverse problem for continuous material concentrations incorporating scattering [S1]. This work addresses the discrete assignment problem, building on the framework of [Parent](22571-surrogate-gradient-for-discrete-material-assignment.md) [S1].
*   **History:** X-ray scattering has traditionally been treated as an artifact mitigated by anti-scatter grids, which reduce signal quality [S1]. Geva et al. [2018] demonstrated that scattered photons carry useful information. This method adapts their continuous approach to the discrete setting [S1].
*   **Usage:** Used in X-ray CT reconstruction for multi-material phantoms, showing improved accuracy over methods like SIRT, DART, and TVR-DART [S1].

## Sources
[S1] Inverse Rendering for Discrete X-Ray Computed Tomography, https://doi.org/10.1145/3811391, fetched 2026-11-03
