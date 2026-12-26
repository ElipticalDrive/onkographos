# Pre-computation
## Overview
Pre-computation calculates intermediate radiance variables and their derivatives, storing them as voxels to avoid redundant calculations during the ray marching phase of volume rendering [S1]. It solves the computational bottleneck of evaluating complex light transport integrals for participating media at every sample point by decoupling static medium properties from dynamic ray integration [S1].
## How it works
**Inputs:** Diffusion radiance fields $L_{0d}, \vec{L}_{1d}$ and their derivatives $\partial_\pi L_{0d}, \partial_\pi \vec{L}_{1d}$; source term $S$; extinction coefficient $\kappa$; absorption coefficient $\kappa_a$; total extinction coefficient $\kappa_t$ [S1].
**Outputs:** Radiance fields $L_{ri}, L_{0d}, \vec{L}_{1d}$ and their derivatives $\partial_\pi L_{ri}, \partial_\pi L_{0d}, \partial_\pi \vec{L}_{1d}$ stored as voxel grids [S1].

**Data Structures:**
The method operates on voxel grids where each voxel at position $v_{xu}$ stores scalar or vector fields [S1].
*   $L_{ri}(v_{xu}, \omega')$: Scalar radiance field.
*   $Q_{0ri}(v_{xu})$: Intermediate scalar variable.
*   $\vec{Q}_{1ri}(v_{xu})$: Intermediate vector variable.
*   $\kappa(v_{xu})$: Extinction coefficient.
*   $S(v_{xu})$: Source term.
*   Derivatives $\partial_\pi (\cdot)$ are stored in parallel fields with the same layout [S1].

**Steps:**
1.  Iterate over each voxel position $v_{xu}$ in the volume in parallel [S1].
2.  Compute $L_{ri}(v_{xu}, \omega')$ and its derivative $\partial_\pi L_{ri}(v_{xu}, \omega')$ using the solid angle integral approximation (Equations 31 and 41 in [S1]). This involves estimating the integral of solid angle over the unit sphere $S^2$ using the Monte Carlo Method [S1].
3.  Compute the intermediate variable $Q_{0ri}(v_{xu})$ and its derivative $\partial_\pi Q_{0ri}(v_{xu})$ using Equations 37 and 15 in [S1].
4.  Compute the intermediate vector variable $\vec{Q}_{1ri}(v_{xu})$ and its derivative $\partial_\pi \vec{Q}_{1ri}(v_{xu})$ using Equations 38 and 16 in [S1].
5.  Compute the extinction coefficient $\kappa(v_{xu})$ and its derivative $\partial_\pi \kappa(v_{xu})$ using Equations 35 and 12 in [S1].
6.  Compute the source term $S(v_{xu})$ and its derivative $\partial_\pi S(v_{xu})$ using Equations 36 and 14 in [S1].
7.  Call `DiffusionSolver` to compute the diffusion radiance $L_{0d}, \vec{L}_{1d}$ and their derivatives $\partial_\pi L_{0d}, \partial_\pi \vec{L}_{1d}$ using the pre-computed $S, \kappa, \kappa_a$ [S1]. The solver uses a Jacobi iterative method to solve the differential diffusion equation [S1].
8.  Return the computed fields $L_{ri}, L_{0d}, \vec{L}_{1d}$ and their derivatives [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def Precomputation(L0d, L1d, S, kappa, kappa_a, kappa_t):
    # Extract grid dimensions from input arrays
    Nx, Ny, Nz = L0d.shape
    # Initialize output fields
    Lri = [[[None] * Nz for _ in range(Ny)] for _ in range(Nx)]
    dLri = [[[None] * Nz for _ in range(Ny)] for _ in range(Nx)]
    Q0ri = [[[None] * Nz for _ in range(Ny)] for _ in range(Nx)]
    dQ0ri = [[[None] * Nz for _ in range(Ny)] for _ in range(Nx)]
    Q1ri = [[[None] * Nz for _ in range(Ny)] for _ in range(Nx)]
    dQ1ri = [[[None] * Nz for _ in range(Ny)] for _ in range(Nx)]
    dKappa = [[[None] * Nz for _ in range(Ny)] for _ in range(Nx)]
    dS = [[[None] * Nz for _ in range(Ny)] for _ in range(Nx)]

    # Iterate over each voxel position vxu in parallel
    for x in range(Nx):
        for y in range(Ny):
            for z in range(Nz):
                vxu = (x, y, z)
                # Step 2: Compute Lri and derivative via Monte Carlo solid angle integral
                # Corresponds to Equations 31 and 41 in [S1]
                Lri[vxu], dLri[vxu] = compute_radiance_integral(vxu)

                # Step 3: Compute intermediate scalar Q0ri and derivative
                # Corresponds to Equations 37 and 15 in [S1]
                Q0ri[vxu], dQ0ri[vxu] = compute_Q0(vxu)

                # Step 4: Compute intermediate vector Q1ri and derivative
                # Corresponds to Equations 38 and 16 in [S1]
                Q1ri[vxu], dQ1ri[vxu] = compute_Q1(vxu)

                # Step 5: Compute extinction coefficient and derivative
                # Corresponds to Equations 35 and 12 in [S1]
                kappa_val = kappa[vxu]
                dKappa[vxu] = compute_kappa_derivative(vxu)

                # Step 6: Compute source term and derivative
                # Corresponds to Equations 36 and 14 in [S1]
                S_val = S[vxu]
                dS[vxu] = compute_source_derivative(vxu)

    # Step 7: Solve diffusion equation using Jacobi iteration
    # Inputs: L0d, L1d, dL0d, dL1d, S, kappa, kappa_a
    # Outputs: Updated L0d, L1d, dL0d, dL1d
    L0d, L1d, dL0d, dL1d = DiffusionSolver(L0d, L1d, dL0d, dL1d, S, kappa, kappa_a)

    return Lri, dLri, L0d, L1d, dL0d, dL1d

def compute_radiance_integral(vxu):
    # Sources do not provide the explicit implementation for this step.
    pass

def compute_Q0(vxu):
    # Sources do not provide the explicit implementation for this step.
    pass

def compute_Q1(vxu):
    # Sources do not provide the explicit implementation for this step.
    pass

def compute_kappa_derivative(vxu):
    # Sources do not provide the explicit implementation for this step.
    pass

def compute_source_derivative(vxu):
    # Sources do not provide the explicit implementation for this step.
    pass

def DiffusionSolver(L0d, L1d, dL0d, dL1d, S, kappa, kappa_a):
    # Sources do not provide the explicit implementation for this step.
    pass
```
## Subtopics

### [Local Piecewise Integration for Light Propagation](2365-local-piecewise-integration-for-light-propagation.md)
Local Piecewise Integration is a real-time approximation method for light transport in participating media that computes high-resolution local shadows and global illumination interactively. It solves the computational bottleneck of volumetric illumination by approximating absorption integrals using discrete local segments and solving a grid-based convection-diffusion equation for light propagation. It is distinguished from full path-tracing methods by its reliance on iterative grid-based simulation rather than stochastic sampling, and from simple direct illumination by its inclusion of first-order inscattering approximations via a diffusion step.

### Split Sum Approximation
An approximation of the rendering equation that separates the BRDF integral and the lighting integral to enable fast pre-computation, though it lacks self-occlusion modeling [S2].
Formula:
$$ \mathcal{L}_o(\omega_o) \approx \int_{\text{hemis}} f_r(\omega_i, \omega_o) |\mathbf{n} \cdot \omega_i| \, d\omega_i \cdot \int_{\text{hemis}} L_{dir}(\omega_i) D |\mathbf{n} \cdot \omega_i| \, d\omega_i $$
Pitfall: Lack of self-occlusion modeling leads to suboptimal decomposition results, such as baking shadows into albedo [S2].

## Operating characteristics
**Time and Memory Complexity:** The pre-computation step requires iterating over all voxels in parallel, making it $O(N)$ with respect to the number of voxels $N$ [S1]. The `DiffusionSolver` uses a Jacobi iterative method, which typically converges in a number of iterations dependent on the grid size and diffusion properties, adding a multiplicative factor [S1]. Memory usage scales with the number of stored fields ($L_{ri}, L_{0d}, \vec{L}_{1d}$ and their derivatives) per voxel [S1].
**Measured Performance:** Not given in the sources.
**Scaling:** Scales linearly with voxel count for the pre-computation phase [S1].
**Strengths and Limitations:** Eliminates redundant calculations during ray marching by storing intermediate variables [S1]. However, it requires significant memory to store the derivative fields and relies on the accuracy of the diffusion approximation for inscattering [S1].
**When to use:** Use when rendering participating media with complex lighting where ray marching is too slow due to repeated integral evaluations [S1].
**When not:** Not given in the sources.
## Background
Origin: Introduced in "A Differential Diffusion Theory for Participating Media" [S1].
History and development: The method addresses challenges in rendering participating media by incorporating a pre-computation step to calculate radiance fields and their derivatives [S1].
Where it is used: Real-time volume rendering of participating media [S1].
## Sources
[S1] A Differential Diffusion Theory for Participating Media, https://doi.org/10.1111/cgf.14956, fetched 2026-10-30
[S2] GeoSplatting: Towards Geometry Guided Gaussian Splatting for Physically-Based Inverse Rendering, https://doi.org/10.1109/ICCV51701.2025.02692, fetched 2026-10-30
