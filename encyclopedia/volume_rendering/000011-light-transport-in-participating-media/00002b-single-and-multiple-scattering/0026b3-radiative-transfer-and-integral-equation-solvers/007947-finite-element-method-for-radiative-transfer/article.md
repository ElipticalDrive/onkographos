# Finite Element Method for Radiative Transfer

Also called: FEM Solution

## Overview
The Finite Element Method (FEM) for radiative transfer solves the anisotropic radiative transfer equation by discretizing the domain into a mesh, providing fast, approximate solutions to multiple scattering in highly scattering media [S1]. Unlike Monte Carlo methods which trace individual photon paths, FEM computes a global solution to the diffusion approximation, making it suitable for scenes with complex geometry and heterogeneous materials where homogeneous assumptions fail [S1]. It is distinct from integral equation solvers by operating on the differential form of the transport equation within a spatial mesh rather than integrating over paths [G].

## How it works
The method solves the anisotropic diffusion approximation of the radiative transfer equation [S1]. It requires a spatial mesh and material parameters to construct a linear system representing light diffusion [G].

**Inputs and Outputs**
*   **Input:** A spatial mesh, material parameters (e.g., $a\rho = 5.2482/\text{cm}$ and $\alpha = 0.998$ in validation tests) [S1], and source boundary conditions (e.g., projected diffuse spots) [S1]. Collimated illumination and half-spaces cannot be represented directly and must be projected as diffuse spots [S1].
*   **Output:** A scalar field representing the diffusive radiance or energy density at mesh nodes [G].

**Data Structures**
*   **Mesh:** A collection of elements (e.g., tetrahedra) defined by vertices and connectivity [G].
*   **System Matrix:** A sparse matrix $A$ representing the discretized diffusion operator [G].
*   **Right-Hand Side Vector:** A vector $b$ representing source terms and boundary conditions [G].
*   **Solution Vector:** A vector $x$ containing the unknown radiance values at mesh nodes [G].

**Steps**
1.  **Mesh Generation:** Create a spatial mesh covering the participating medium [G]. For structured sources, modify the mesh refinement algorithm to increase resolution along edges in the projected source image [S1].
2.  **Discretization:** Discretize the anisotropic diffusion equation using finite element basis functions [G]. This results in a linear system $Ax = b$ [G]. The diffusion operator uses a diffusion matrix rather than a scalar constant to handle anisotropy [S1].
3.  **Boundary Conditions:** Apply boundary conditions [G]. Collimated illumination and half-spaces cannot be represented in the FEM system; sources are projected as diffuse spots on the boundary [S1].
4.  **System Solution:** Solve the sparse linear system $Ax = b$ for the unknown radiance values $x$ [G].
5.  **Post-processing:** Evaluate the radiance field at desired points or render the result [G].

**Formulas**
The anisotropic radiative transfer equation is approximated by diffusion [S1]. The exact discretized form is not provided in the sources [G]. The standard diffusion approximation takes the form $-\nabla \cdot (\mathbf{D} \nabla L) + \sigma_a L = S$, where $\mathbf{D}$ is the diffusion matrix, $L$ is radiance, $\sigma_a$ is the absorption coefficient, and $S$ is the source term [G].

**Parameters**
*   **Material Parameters:** In validation tests, a cube used $a\rho = 5.2482/\text{cm}$ and $\alpha = 0.998$ [S1].
*   **Anisotropy:** The degree of anisotropy affects how quickly the diffusion approximation becomes valid [S1].

**Edge Cases and Pitfalls**
*   **Near-Source Accuracy:** The FEM solution does not match Monte Carlo simulations in the immediate neighborhood of the source due to the large contribution of low-order scattering [S1].
*   **Source Representation:** Collimated illumination and half-spaces cannot be represented directly; they must be approximated by projected diffuse spots [S1].
*   **Validity:** The diffusion approximation applies only when radiance becomes uniform in direction, which happens only in high albedo media and far from the source [S1].

## Subtopics

### [Radiosity](24207-radiosity.md)
Radiosity is a finite-element method for global illumination that solves the rendering equation by dividing surfaces into patches and computing a consistent distribution of diffuse energy across the entire scene simultaneously. Unlike path tracing, which traces individual light paths, radiosity is view-independent and handles only diffuse interreflection (soft color bleeding of matte surfaces), making it particularly suitable for architectural visualization where camera movement is frequent.

### [Finite Element Method for Anisotropic Diffusion](24208-finite-element-method-for-anisotropic-diffusion.md)
A faster solution technique for the anisotropic diffusion equation using Finite Element Method (FEM), involving an Anisotropic Diffusive Source Boundary Condition (ADSBC), matrix solution, and a query function.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Does not require homogeneous material or particular geometry; can model a wide range of scenes including complex geometry [S1]. Fast for multiple scattering in highly scattering media [S1].
*   **Limitations:** Approximate solution; inaccurate near sources due to low-order scattering; diffusion approximation only valid in high albedo media far from sources [S1].
*   **When to use:** When fast, approximate multiple scattering solutions are needed in complex, heterogeneous, or anisotropic media, and near-source accuracy is not critical [S1].
*   **When not to use:** When high accuracy near light sources is required, or in media with low albedo where diffusion approximation is invalid [S1].

## Background
The method was introduced in the context of rendering materials with anisotropic properties, specifically micro-flake media [S1]. It builds on the theory of anisotropic diffusion and integrates it into physically based rendering systems [S1]. The approach allows for the modeling of complex geometry at any scale, from cloth to forests [S1].

## Sources
[S1] A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
