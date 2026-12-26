# Diffusion Approximation

Also called: Diffusion Theory, P1 approximation, Radiative Diffusion Equation, Diffusion Approximation of RTE, Classical Diffusion Approximation, Diffusion equation for participating media, Diffusion Approximation for Multiple Scattering

## Overview
The Diffusion Approximation is a method for approximating multiple scattering in participating media by replacing the computationally expensive integral Radiative Transfer Equation (RTE) with a partial differential equation (PDE) for the radiant fluence [S1, S3, S4]. It assumes that in highly scattering (optically thick) media, the radiance distribution becomes nearly isotropic, allowing it to be expressed solely in terms of the zeroth and first angular moments of the radiation field: fluence and vector irradiance [S1, S4][S7, book][S8]. Unlike sibling methods such as the [P-N Method](1395-p-n-method-spherical-harmonics.md) which retains higher-order angular details, or the [Monte Carlo Method for Multiple Scattering](1940-monte-carlo-method-for-multiple-scattering.md) which simulates individual photon paths, the Diffusion Approximation solves a single scalar field equation, offering significant speedups for dense media at the cost of accuracy in low-extinction or vacuum regions [S1, S4].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Spatially varying extinction coefficient $\sigma_t(\mathbf{x})$, absorption coefficient $\sigma_a(\mathbf{x})$, scattering coefficient $\sigma_s(\mathbf{x})$ (where $\sigma_t = \sigma_a + \sigma_s$), mean cosine of scattering $g$ (for anisotropic media, though the classical form often assumes isotropic scattering $g=0$), self-emission field $j(\mathbf{x})$, and the source field from reduced incident light $q_{ri}(\mathbf{x})$ [S1].
*   **Outputs:** The medium fluence field $\phi(\mathbf{x})$ and the medium flux field $\mathbf{E}(\mathbf{x})$ [S1]. The medium radiance $L_m(\mathbf{x}, \boldsymbol{\omega})$ is reconstructed from these moments [S1, S8].

**Data Structures:**
*   **Grid/Volume:** The domain is discretized into a regular grid or voxel structure [G]. For each voxel $i$, store scalar $\phi_i$ and vector $\mathbf{E}_i$ (or derive $\mathbf{E}$ from $\phi$) [G].
*   **Coefficients:** Store $\sigma_a(\mathbf{x})$, $\sigma_t(\mathbf{x})$, and derived diffusion coefficient $D(\mathbf{x})$ per voxel [G].
*   **Linear System:** If solving via matrix methods (e.g., Stam's blob approach), construct a sparse matrix $A$ and vector $b$ representing the discretized diffusion equation [S2][S6, book].

**Formulas:**
1.  **Radiance Expansion:** The medium radiance is approximated by the first two angular moments [S1, S4, S8]:
    $$ L_m(\mathbf{x}, \boldsymbol{\omega}) \approx \frac{1}{4\pi} \phi(\mathbf{x}) + \frac{3}{4\pi} \boldsymbol{\omega} \cdot \mathbf{E}(\mathbf{x}) $$
    where $\phi(\mathbf{x}) = \int_{S^2} L_m(\mathbf{x}, \boldsymbol{\omega}) d\boldsymbol{\omega}$ is the fluence (scalar irradiance) and $\mathbf{E}(\mathbf{x}) = \int_{S^2} \boldsymbol{\omega} L_m(\mathbf{x}, \boldsymbol{\omega}) d\boldsymbol{\omega}$ is the vector irradiance (flux) [S1, S8].

2.  **Fick's First Law:** The flux is related to the gradient of the fluence [S1]:
    $$ \mathbf{E}(\mathbf{x}) = -D(\mathbf{x}) \nabla \phi(\mathbf{x}) $$
    where the diffusion coefficient is $D(\mathbf{x}) = \frac{1}{3\sigma_t(\mathbf{x})}$ [S1, S4, S8]. Note: Some sources define $D = \frac{1}{3(\sigma_a + \sigma_s(1-g))}$ for anisotropic media [S4].

3.  **Radiative Diffusion Equation (Fick's Second Law):** Substituting Fick's law into the energy conservation equation yields the governing PDE for fluence [S1]:
    $$ \nabla \cdot (D(\mathbf{x}) \nabla \phi(\mathbf{x})) = \sigma_a(\mathbf{x}) \phi(\mathbf{x}) - q_{ri}(\mathbf{x}) - j(\mathbf{x}) $$
    Here, $q_{ri}(\mathbf{x})$ is the source field from unscattered incident light, and $j(\mathbf{x})$ is the self-emission source [S1].

4.  **Source Term:** The total source term includes in-scattering from unscattered light and self-emission [S1]:
    $$ Q(\mathbf{x}) = q_{ri}(\mathbf{x}) + j(\mathbf{x}) $$
    (Note: In the isotropic RTE derivation, the in-scattering term $\sigma_s \int \frac{1}{4\pi} L d\boldsymbol{\omega}'$ contributes to the fluence equation, leading to the $\sigma_a \phi$ term on the RHS when rearranged) [S1, S8].

**Steps:**
1.  **Precompute Coefficients:** For each point/voxel $\mathbf{x}$, calculate $\sigma_t(\mathbf{x})$ and $D(\mathbf{x}) = [3\sigma_t(\mathbf{x})]^{-1}$ [S1].
2.  **Discretize the PDE:** Convert $\nabla \cdot (D \nabla \phi) = \sigma_a \phi - Q$ into a linear system $A\phi = b$ [G].
    *   Using finite differences on a grid: Approximate $\nabla \cdot (D \nabla \phi)$ using central differences [G]. For a 1D uniform grid with spacing $h$:
        $$ \frac{1}{h^2} [ D_{i+1/2}(\phi_{i+1} - \phi_i) - D_{i-1/2}(\phi_i - \phi_{i-1}) ] = \sigma_{a,i} \phi_i - Q_i $$
    *   Using Stam's Blob Method: Represent the medium as $v$ blobs [S2][S6, book]. Restrict source radiance to $J_m(\boldsymbol{\omega}) = J_0 + \mathbf{J}_1 \cdot \boldsymbol{\omega}$ [S2]. Set up a system of $v$ linear equations for coefficients $J_0$ and $\mathbf{J}_1$ per blob [S2][S6, book].
3.  **Solve the Linear System:**
    *   If the number of unknowns $v < 1000$, use direct LU decomposition [S2][S6, book].
    *   If $v$ is large, use an iterative relaxation scheme (e.g., Gauss-Seidel or Jacobi) [S2][S6, book]. Note that convergence is not guaranteed for relaxation schemes in all media configurations [S2][S6, book].
4.  **Reconstruct Radiance:** Once $\phi(\mathbf{x})$ is solved, compute $\mathbf{E}(\mathbf{x}) = -D(\mathbf{x}) \nabla \phi(\mathbf{x})$ [S1]. Finally, compute the approximate radiance for any direction $\boldsymbol{\omega}$ using the expansion formula [S1, S8].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def solve_diffusion_approximation(sigma_a, sigma_t, source_field, h=1.0):
    """
    Solves the classical diffusion approximation for a regular grid using Jacobi iteration.
    
    Args:
        sigma_a: 3D array of absorption coefficients.
        sigma_t: 3D array of extinction coefficients.
        source_field: 3D array of total source term Q(x) = q_ri + j.
        h: Grid spacing.
        
    Returns:
        phi: 3D array of fluence.
    """
    Nx, Ny, Nz = len(sigma_a), len(sigma_a[0]), len(sigma_a[0][0])
    
    # 1. Compute Diffusion Coefficient D(x) = 1 / (3 * sigma_t(x))
    # Guard against division by zero in vacuum regions
    D = [[[1.0 / (3.0 * max(sigma_t[x][y][z], 1e-6)) for z in range(Nz)] for y in range(Ny)] for x in range(Nx)]
    
    # 2. Initialize phi
    phi = [[[0.0 for z in range(Nz)] for y in range(Ny)] for x in range(Nx)]
    
    # 3. Solve using Jacobi iteration
    max_iter = 1000
    tol = 1e-6
    
    for iteration in range(max_iter):
        phi_new = [[[phi[x][y][z] for z in range(Nz)] for y in range(Ny)] for x in range(Nx)]
        for x in range(1, Nx-1):
            for y in range(1, Ny-1):
                for z in range(1, Nz-1):
                    # Calculate divergence term: div(D * grad(phi))
                    # Approximate D at interfaces using arithmetic mean
                    D_xp = (D[x+1][y][z] + D[x][y][z]) / 2.0
                    D_xm = (D[x-1][y][z] + D[x][y][z]) / 2.0
                    D_yp = (D[x][y+1][z] + D[x][y][z]) / 2.0
                    D_ym = (D[x][y-1][z] + D[x][y][z]) / 2.0
                    D_zp = (D[x][y][z+1] + D[x][y][z]) / 2.0
                    D_zm = (D[x][y][z-1] + D[x][y][z]) / 2.0
                    
                    laplacian_term = 0.0
                    # X neighbors
                    laplacian_term += D_xp * (phi_new[x+1][y][z] - phi_new[x][y][z]) - D_xm * (phi_new[x][y][z] - phi_new[x-1][y][z])
                    # Y neighbors
                    laplacian_term += D_yp * (phi_new[x][y+1][z] - phi_new[x][y][z]) - D_ym * (phi_new[x][y][z] - phi_new[x][y-1][z])
                    # Z neighbors
                    laplacian_term += D_zp * (phi_new[x][y][z+1] - phi_new[x][y][z]) - D_zm * (phi_new[x][y][z] - phi_new[x][y][z-1])
                    
                    laplacian_term /= (h * h)
                    
                    sa = sigma_a[x][y][z]
                    if sa > 1e-6:
                        phi_new[x][y][z] = (laplacian_term + source_field[x][y][z]) / sa
                    else:
                        # [G] In vacuum or zero-absorption regions, the equation is singular.
                        # Standard practice clamps sigma_t or uses flux-limited diffusion.
                        phi_new[x][y][z] = source_field[x][y][z]
                        
        # Check convergence
        diff = 0.0
        for x in range(Nx):
            for y in range(Ny):
                for z in range(Nz):
                    diff += (phi_new[x][y][z] - phi[x][y][z]) ** 2
        diff = diff ** 0.5
        phi = phi_new
        if diff < tol:
            break
            
    return phi

def compute_radiance(phi, sigma_t, x, y, z, direction, h=1.0):
    """
    Reconstructs radiance from fluence using the two-term angular expansion.
    """
    D_val = 1.0 / (3.0 * max(sigma_t[x][y][z], 1e-6))
    
    # Numerical gradient
    grad_x = (phi[x+1][y][z] - phi[x-1][y][z]) / (2.0 * h)
    grad_y = (phi[x][y+1][z] - phi[x][y-1][z]) / (2.0 * h)
    grad_z = (phi[x][y][z+1] - phi[x][y][z-1]) / (2.0 * h)
    
    E = [-D_val * grad_x, -D_val * grad_y, -D_val * grad_z]
    
    # Radiance L = 1/(4pi) * phi + 3/(4pi) * (omega . E)
    phi_val = phi[x][y][z]
    dot_product = direction[0]*E[0] + direction[1]*E[1] + direction[2]*E[2]
    L = (1.0 / (4.0 * 3.141592653589793)) * phi_val + (3.0 / (4.0 * 3.141592653589793)) * dot_product
    return L
```

**Parameters:**
*   **Boundary Conditions:** Dirichlet boundary conditions ($\phi = 0$) are commonly used for simplicity, though physically inaccurate at boundaries [S1].
*   **Isotropy:** The classical form assumes isotropic scattering ($g=0$). For anisotropic media, $\sigma_t$ is often replaced by $\sigma_t' = \sigma_a + \sigma_s(1-g)$ [S4].

**Edge Cases and Pitfalls:**
*   **Vacuum/Low Extinction:** The diffusion coefficient $D(\mathbf{x}) = [3\sigma_t(\mathbf{x})]^{-1}$ diverges as $\sigma_t \to 0$ [S1]. This violates the physical constraint $|\mathbf{E}| \leq \phi$ and breaks the approximation in transparent regions or vacuum [S1].
*   **Thin Features:** The approximation tends to overestimate absorption by thin features (e.g., edges of a nose or helmet) because it assumes a smooth, isotropic field [S4, S5].
*   **Directional Loss:** It loses directional information, making it unsuitable for anisotropic materials or media with few scattering events [S5].

## Subtopics

### [Flux-Limited Diffusion](3239-flux-limited-diffusion.md)
Modifies the classical diffusion coefficient to be fluence-dependent, enforcing $|\mathbf{E}| \leq \phi$ to handle heterogeneous media and vacuum regions where CDA fails.

### [Diffusion Approximation for Cloud Radiance](9971-diffusion-approximation-for-cloud-radiance.md)
Solves a linear system derived from the diffusion approximation specifically for the isotropic radiance component in dense clouds, using multigrid relaxation.

### [Monopole Diffusion Profile as Transmittance](14534-monopole-diffusion-profile-as-transmittance.md)
Interprets a classical monopole diffusion profile as a transmittance distribution for single-scattering simulations, allowing deeper light penetration per bounce.

## Operating characteristics
*   **Time Complexity:** Time complexity is dominated by solving the linear system, which scales with the number of grid cells or blobs [S2][S6, book]. For grid-based methods, solver choice dictates cost (e.g., $O(N)$ for multigrid, $O(N^{1.5})$ for conjugate gradient in 3D) [G]. For blob methods, the system size scales with the number of blobs $v$, solved via LU decomposition for $v < 1000$ or relaxation schemes [S2][S6, book]. The overall progressive refinement approach notes that shooting energy from surface patches can become expensive in complex scenes [S2][S6, book].
*   **Memory Complexity:** Memory complexity is proportional to the number of grid voxels or blobs [S2][S6, book]. The method uses far less memory and computation time than would be required by a grid method for equivalent resolution [S2][S6, book].
*   **Performance:** The method is vastly more efficient than path tracing for high-opacity, dense media [S1]. It is faster than precomputed table methods for dynamic scenes as it includes both double and multiple scattering in a single isotropic model without decoupling them [S4].
*   **Strengths:** Fast, handles multiple scattering efficiently in dense media, simple implementation [S1, S4].
*   **Limitations:** Fails in low-extinction regions, vacuum, and near boundaries. Loses directional detail [S1, S4, S5].
*   **When to Use:** Dense, highly scattering media (e.g., fog, milk, skin subsurface scattering) where angular distribution is nearly isotropic [S1, S4].
*   **When Not to Use:** Sparse media, vacuum regions, anisotropic materials, or when high-fidelity directional lighting is required [S1, S5].

## Background
The Diffusion Approximation originates from the observation that multiple scattering events smooth out angular dependencies in radiance [S3][S7, book]. It is formally known as a two-term angular expansion in radiative transfer theory [S8]. It was applied to computer graphics by Jensen et al. for subsurface scattering [S5] and by Stam for global illumination in participating media [S2][S6, book]. The method is used for rendering translucent materials and volumetric effects like clouds and fog [S1, S4].

## Sources
[S1] Flux-Limited Diffusion for Multiple Scattering in Participating Media, https://archive.org/details/arxiv-1403.8105, fetched 2026-10-26
[S2] A survey on participating media rendering techniques, https://doi.org/10.1007/s00371-005-0287-1, fetched 2026-10-26
[S3] A Differential Diffusion Theory for Participating Media, https://doi.org/10.1111/cgf.14956, fetched 2026-10-30
[S4] Precomputed Multiple Scattering for Rapid Light Simulation in Participating Media, https://doi.org/10.1109/TVCG.2018.2890466, fetched 2026-10-26
[S5] Double- and Multiple-scattering Effects in Translucent Materials, https://doi.org/10.1109/MCG.2013.19, fetched 2026-10-26
[S6] Global Illumination Techniques for the Simulation of Participating Media, https://inria.hal.science/inria-00510096v1, fetched 2026-10-26 (book)
[S7] Multiple scattering as a diffusion process, https://www.research.autodesk.com/app/uploads/2023/03/multiple-scattering-as-a.pdf_recqmPkBE5ypFr5Dw.pdf, fetched 2026-10-29 (book)
[S8] PDF A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
