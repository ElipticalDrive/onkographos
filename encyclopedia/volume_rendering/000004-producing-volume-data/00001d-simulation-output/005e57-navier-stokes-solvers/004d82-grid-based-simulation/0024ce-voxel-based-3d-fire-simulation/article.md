# Voxel-based 3D Fire Simulation
Also called: 3D Voxel Fire Simulation

## Overview
A simulation method that uses a 3D voxelized grid to hold attributes such as velocity, smoke density, temperature, and fuel level, solving the incompressible Navier-Stokes equations to model fire dynamics [S1, unofficial]. It differs from general fluid solvers by explicitly coupling temperature-driven buoyancy and vorticity confinement forces to generate the characteristic rising, curling behavior of fire and smoke [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Inputs:** 3D voxel grid (typically $128^3$), time step $dt$, physical constants ($P, m, g, R, T_0, \epsilon, \delta x$), and initial fields for velocity $\mathbf{u}$, pressure $p$, density $\rho$, temperature $T$, and fuel [S1, unofficial].
*   **Outputs:** Updated 3D textures for velocity, pressure, temperature, and density for the next frame [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D array of size $N \times N \times N$ (e.g., $128 \times 128 \times 128$) [S1, unofficial].
*   **Fields:** Each voxel stores scalar values for density, temperature, fuel, and pressure, and a vector value for velocity [S1, unofficial].
*   **GPU Kernels:** Organized into blocks of $16 \times 16 \times 16$ threads (512 threads per block) [S1, unofficial].

**Formulas:**
The simulation advances the velocity field $\mathbf{u}$ using the Navier-Stokes equation [S1, unofficial]:
$$ \frac{\partial \mathbf{u}}{\partial t} = -(\mathbf{u} \cdot \nabla) \mathbf{u} - \frac{1}{\rho} \nabla p + \mathbf{f} $$
Where:
*   $\mathbf{u}$ is velocity [S1, unofficial].
*   $\rho$ is the density of the molecule mass [S1, unofficial].
*   $p$ is pressure [S1, unofficial].
*   $\mathbf{f}$ is the external force field [S1, unofficial].

The external force $\mathbf{f}$ consists of buoyancy and vorticity forces [S1, unofficial]:
1.  **Buoyancy Force:**
    $$ \mathbf{f}_{buoyancy} = \frac{Pmg}{R} \left( \frac{1}{T_0} - \frac{1}{T} \right) \mathbf{z} $$
    Where $P$ is pressure, $m$ is molecular mass, $g$ is gravity, $R$ is the gas constant, $T_0$ is reference temperature, $T$ is current temperature, and $\mathbf{z}$ is the upward unit vector [S1, unofficial]. Higher temperatures result in larger upward velocity [S1, unofficial].

2.  **Vorticity Confinement Force:**
    $$ \mathbf{f}_{vc} = \epsilon (\Psi \times \omega) \delta x $$
    Where:
    *   $\omega$ is vorticity ($\nabla \times \mathbf{u}$) [S1, unofficial].
    *   $\eta = \nabla |\omega|$ is the gradient of the magnitude of vorticity [S1, unofficial].
    *   $\Psi = \frac{\eta}{|\eta|}$ is the normalized vector [S1, unofficial].
    *   $\epsilon$ is a scaling factor [S1, unofficial].
    *   $\delta x$ is the grid spacing [S1, unofficial].
    This force restores curling behavior lost due to discretization [S1, unofficial].

**Steps:**
1.  **Advection:** Compute the advection term $-(\mathbf{u} \cdot \nabla) \mathbf{u}$ based on interactions between neighboring voxels [S1, unofficial].
2.  **Divergence:** Compute the divergence of the velocity field to identify regions of compression/expansion [S1, unofficial].
3.  **Force Application:** Calculate buoyancy $\mathbf{f}_{buoyancy}$ based on temperature differences and vorticity confinement $\mathbf{f}_{vc}$ based on vorticity gradients [S1, unofficial].
4.  **Pressure Solve:** Solve for pressure $p$ to enforce incompressibility (implied by the pressure term in the Navier-Stokes equation) [S1, unofficial].
5.  **Update:** Propagate changes in temperature, pressure, and velocity. Update the values in each 3D texture [S1, unofficial].

**Pitfalls:**
*   **HLSL Global Variables:** In HLSL compute shaders, global variables cannot be assigned within the shader file using an assignment operator during declaration; this results in zero values without a syntax error. The variable must be manually assigned in the host driver script (e.g., C#) before each invocation of the compute kernels [S1, unofficial].
*   **Debugging:** Debugging propagation across timestamps is difficult due to the lack of print support in shaders. Cross-validation with Python scripts and debug shaders (filling 3D textures based on thresholds) are recommended [S1, unofficial].

## Subtopics

### Stam and Fiume Fire Animation
A variant that applies a progressive energy shooting method to the animation of fire and other gaseous phenomena [S2].

## Operating characteristics
*   **Performance:** Achieved real-time performance (60+ fps) on an NVIDIA RTX 2060 graphics card [S1, unofficial].
*   **Complexity:** The method operates on a $128^3$ voxel grid using GPU compute kernels with $16^3$ thread blocks [S1, unofficial].
*   **Strengths:** Realistic fire behavior through explicit buoyancy and vorticity forces; efficient real-time rendering on modern GPUs [S1, unofficial].
*   **Limitations:** Debugging is challenging due to shader constraints; requires careful handling of global variable initialization in HLSL [S1, unofficial].

## Background
The method is based on the Navier-Stokes equations for fluid dynamics [S1, unofficial]. It builds upon earlier work by Stam and Fiume, who applied a progressive energy shooting method to fire animation [S2]. The specific implementation described uses 3D textures to hold simulation attributes and renders the volume using a post-processing ray marching shader [S1, unofficial].

## Sources
[S1] Fire Simulation and Rendering - GitHub Pages, https://cs184-firesim.github.io/final-report/, fetched 2026-10-27 (unofficial)
[S2] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
