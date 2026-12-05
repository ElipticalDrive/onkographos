# Adaptive Fluid Sampling (Splitting and Merging)
Also called: Adaptive SPH Sampling, Dynamic Particle Subdivision and Aggregation

## Overview
Adaptive Fluid Sampling is a particle management technique for Smoothed Particle Hydrodynamics (SPH) that dynamically adjusts particle density to balance visual fidelity and computational cost [S1]. It solves the problem of inefficient uniform sampling by splitting particles in geometrically complex surface regions to improve accuracy and merging particles in dense, deep-fluid regions to reduce the particle count [S1]. It differs from uniform sampling by using local neighborhood geometry to drive subdivision and aggregation, and maintains physical consistency through mass-weighted attribute averaging during merging [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of SPH particles, each with position $\mathbf{x}_i$, mass $m_i$, density $\rho_i$, velocity $\mathbf{v}_i$, and smoothing length $h_i$ [S1]. A neighbor search structure is required to identify neighborhoods [S1].
*   **Output:** A modified set of particles where surface particles have been subdivided into sub-particles and inner particles have been aggregated into merged particles [S1].

**Data Structures:**
*   **Particle Buffer:** Stores attributes for all active particles [S1].
*   **Bucket Space:** A 3D grid of voxel cells with grid size $s$ [S1]. Each particle is assigned to the closest voxel cell to facilitate neighbor search and ensure spatial locality for merging [S1].

**Parameters:**
*   $\alpha$: User-defined constant determining the distance from the parent particle to its sub-particles [S1].
*   $\delta$: User-defined parameter to handle extreme cases (e.g., splashes) where symmetric neighbor distribution masks surface status [S1].
*   $s$: Grid size of the bucket space [S1].
*   $\sigma$: Constant related to the smoothing kernel support, used in the smoothing length definition [S1].
*   $\rho$: Fluid density [S1].

**Steps:**

1.  **Compute Center of Mass for Neighborhoods:**
    For each particle $p$, identify its neighborhood particles $i$ [S1]. Compute the corrected mass $m_{c_i}$ for each neighbor (as defined in the parent SPH method) [S1]. Calculate the center of mass $\chi_p$ of the neighborhood:
    $$ \chi_p = \frac{\sum m_{c_i} \mathbf{x}_i}{\sum m_{c_i}} $$
    where $\mathbf{x}_i$ is the position of particle $i$ in $p$'s neighborhood [S1].

2.  **Identify Surface Particles:**
    A particle $p$ is marked as a surface particle if its distance to the center of mass $\chi_p$ exceeds a certain threshold [S1]. To handle extreme cases where neighbors distribute symmetrically (making $p$ appear close to $\chi_p$ despite being on the surface), add the criterion:
    $$ \sum m_{c_i} m_p < \delta $$
    If this condition is met, $p$ is also marked as a surface particle [S1].

3.  **Identify Splittable Particles:**
    A surface particle is splittable if its mass $m_p$ is greater than the minimum mass threshold $\varepsilon_m$ [S1]. The threshold $\varepsilon_m$ is derived to prevent sub-particles from mapping to the same voxel in the bucket space:
    $$ \varepsilon_m \geq \rho \left( \frac{\sqrt{9/8} s}{\alpha \sigma} \right)^3 $$
    [S1].

4.  **Splitting Operation:**
    For each splittable particle $p$:
    a.  **Local Coordinate System:** Construct a local frame centered at $\mathbf{x}_p$:
        *   $\mathbf{Z} = \text{normalize}(\mathbf{x}_p - \chi_p)$ [S1]
        *   $\mathbf{X} = \text{normalize}(-Z_z, 0, Z_x)$ [S1]
        *   $\mathbf{Y} = \text{cross}(\mathbf{X}, \mathbf{Z})$ [S1]
    b.  **Sub-particle Positions:** Generate four sub-particles $p_i$ ($i=1..4$) at the corners of a tetrahedron centered at $\mathbf{x}_p$ [S1]. The distance $d$ from $\mathbf{x}_p$ to each $p_i$ is:
        $$ d = \alpha h_p $$
        where $h_p$ is the smoothing length of particle $p$ [S1]. The positions are $\mathbf{x}_{p_i} = \mathbf{x}_p + d \cdot \mathbf{v}_i$, where $\mathbf{v}_i$ are the four tetrahedral directions in the local frame [S1].
    c.  **Sub-particle Attributes:**
        *   Mass: $m_{p_i} = m_p / 4$ [S1]
        *   Density: $\rho_{p_i} = \rho_p$ [S1]
        *   Velocity: $\mathbf{v}_{p_i} = \mathbf{v}_p$ [S1]
        *   Smoothing Length: $h_{p_i}$ is computed using the standard smoothing kernel length equation $h = \sigma (m/\rho)^{1/3}$ [S1].
    d.  **Replacement:** Remove $p$ and add the four sub-particles to the particle buffer [S1].

5.  **Identify Inner Particles:**
    A particle $p$ is marked as an inner particle if it is **not** a surface particle and its distance to the center of mass $\chi_p$ is below a certain threshold (indicating it is deep inside the fluid, surrounded by neighbors) [S1].

6.  **Merging Operation:**
    Group nearby inner particles $p_i$ into clusters [S1]. For each cluster, create a single aggregate particle $p_{merged}$:
    a.  **Mass:** $m_{merged} = \sum m_i$ [S1]
    b.  **Position:** $\mathbf{x}_{merged} = \frac{\sum m_i \mathbf{x}_i}{\sum m_i}$ (mass-weighted average) [S1]
    c.  **Density:** $\rho_{merged} = \frac{\sum m_i \rho_i}{\sum m_i}$ (mass-weighted average) [S1]
    d.  **Velocity:** $\mathbf{v}_{merged} = \frac{\sum m_i \mathbf{v}_i}{\sum m_i}$ (mass-weighted average) [S1]
    e.  **Smoothing Length:** $h_{merged}$ is computed using the standard smoothing kernel length equation [S1].
    f.  **Replacement:** Remove the original inner particles and add $p_{merged}$ [S1].

**Pitfalls:**
*   **Pressure Artifacts:** Merged particles have larger mass, resulting in increased pressure on neighboring particles [S1]. This repulsive force can prevent other particles from coming close enough to be merged, potentially stalling the merging process [S1].
*   **GPU Implementation:** The splitting operation is straightforward in a geometry shader with stream output [S1]. The merging operation itself is simpler than splitting, but its GPU implementation is more tricky due to the need for efficient neighbor finding and cluster identification without data dependencies [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Performance:** The method is designed for GPU implementation to achieve interactive performance [S1]. By reducing particle count for inner particles deep inside the fluid, it improves computational efficiency compared to uniform sampling [S1].
*   **Strengths:** Improves visualization quality at surfaces; reduces computational cost in deep fluid regions; fully parallelizable on GPU [S1].
*   **Limitations:** Merged particles may cause pressure artifacts; requires careful tuning of $\alpha$, $\delta$, and $\varepsilon_m$; complex to implement merging efficiently on GPU due to dynamic data structure updates [S1].

## Background
Adaptive Fluid Sampling was introduced in the context of GPU-based SPH simulation to address the limitations of uniform particle distributions [S1]. The method builds on earlier work by [APKG07] but modifies it to be GPU-friendly, avoiding expensive operations that do not map well to parallel architectures [S1]. It was developed to enable interactive simulation and rendering of fluids on the GPU [S1].

## Sources
[S1] Adaptive Sampling and Rendering of Fluids on the GPU, https://doi.org/10.2312/vg/vg-pbg08/137-146, fetched 2026-10-26
