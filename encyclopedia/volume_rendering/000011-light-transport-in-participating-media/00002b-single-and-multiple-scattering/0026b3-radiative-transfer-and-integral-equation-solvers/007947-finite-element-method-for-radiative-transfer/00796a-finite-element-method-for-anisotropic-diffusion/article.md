# Finite Element Method for Anisotropic Diffusion

Also called: FEM for Anisotropic Diffusion, FEM with Anisotropic Diffusive Source Boundary Condition

## Overview
This method solves the anisotropic diffusion equation to approximate multiple scattering in participating media using the Finite Element Method (FEM) [S1]. It distinguishes itself from isotropic FEM approaches by incorporating an Anisotropic Diffusive Source Boundary Condition (ADSBC) that accounts for external light sources and anisotropic scattering properties via a diffusion tensor [S1]. It builds on [Finite Element Method for Radiative Transfer](24182-finite-element-method-for-radiative-transfer.md) by refining the boundary handling and matrix assembly for anisotropic media [S1].

## How it works
**Inputs:**
*   Domain $\Omega$ with boundary $\partial\Omega$ [S1].
*   Absorption coefficient $\sigma_a(x)$, scattering coefficient $\sigma_s(x)$, and anisotropy factor $g(x)$ [S1].
*   Diffusion tensor $M(x)$ (derived from scattering properties) [S1].
*   External source radiance $L(x, -\omega)$ incident on the boundary [S1].
*   Finite element basis functions $\mathcal{B}(x) = \{\beta_0(x), \dots, \beta_{n-1}(x)\}$ where $n = |\mathcal{B}|$ [S1].
*   Fresnel transmittance $F_t(\omega)$ and diffuse reflectance $F_{dr}$ [S1].

**Outputs:**
*   Fluence solution vector $a$ (coefficients of $\phi$) [S1].
*   Outgoing surface radiance $L_q(x, \omega)$ via the query function [S1].

**Data Structures:**
*   **Matrices:** $R, S, T$ of size $n \times n$ [S1].
*   **Vectors:** $q, g$ of size $n$ [S1].
*   **Coefficient Vector:** $a$ of size $n$ [S1].

**Definitions:**
*   $F_{dt} := 1 - F_{dr}$ (overall Fresnel transmittance) [S1].
*   $A$: Anisotropy scaling factor defined in the parent article [S1].
*   $\Gamma_s(x)$: Reduced intensity source term representing external illumination [S1].
*   $\mathbb{H}$: Arbitrary space of test functions [S1].
*   $Q_0$: Isotropic interior source term [S1].

**Step 1: Compute Reduced Intensity Source $\Gamma_s(x)$**
For each boundary point $x$ and outward normal $n$, compute the external source contribution:
$$ \Gamma_s(x) = e^{-\frac{\sigma_a(x,n)}{\sigma_s(x,n)}} \int_{H^{2+}} F_t(\omega) L(x, -\omega) (n \cdot \omega) \, d\omega $$
where $H^{2+}$ is the hemisphere of incoming directions [S1].

**Step 2: Assemble System Matrices and Vectors**
Construct the linear system $Fa = r$ where $F = R + S + T$ and $r = q + g$. The entries are defined as follows [S1]:
1.  **Diffusion Matrix $R$:**
    $$ R_{ij} = \int_{\Omega} \nabla \beta_i \cdot (M^{-1} \nabla \beta_j) \, dx $$
2.  **Absorption Matrix $S$:**
    $$ S_{ij} = \frac{1}{4\pi} \int_{\Omega} \mu_0 [\sigma_a(\cdot)] \beta_i \beta_j \, dx $$
3.  **Boundary Matrix $T$:**
    $$ T_{ij} = \frac{1}{2A} \int_{\partial\Omega} \beta_i \beta_j \, ds $$
4.  **Source Vector $q$:**
    $$ q_i = \int_{\Omega} Q_0 \beta_i \, dx $$
5.  **Boundary Source Vector $g$:**
    $$ g_i = \frac{2}{A F_{dt}} \int_{\partial\Omega} \Gamma_s \beta_i \, ds $$

**Step 3: Solve Linear System**
Solve the linear system:
$$ (R + S + T) a = q + g $$
for the coefficient vector $a$. The fluence is reconstructed as $\phi(x) = \sum_{i=0}^{n-1} a_i \beta_i(x)$ [S1].

**Step 4: Query Radiance**
To compute outgoing radiance $L_q(x, \omega)$ at a boundary point $x$ in direction $\omega$ (outward):
$$ L_q(x, \omega) = \frac{F_t(\omega)}{4\pi} \left[ \left( 1 + \frac{1}{A} \right) \phi(x) - \frac{4}{F_{dt} A} \Gamma_s(x) \right] $$
This query function avoids explicit gradient computation by substituting the ADSBC relation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
PI = 3.141592653589793
MU_0 = 1.0  # Zeroth-order Legendre polynomial coefficient

def integrate_over_domain(domain, integrand):
    # Standard numerical quadrature over volume
    return sum(integrand(x) * dx for x in domain.sample_points())

def integrate_over_boundary(domain, integrand):
    # Standard numerical quadrature over surface
    return sum(integrand(x) * ds for x in domain.sample_boundary_points())

def integrate_over_hemisphere(n_hat, integrand):
    # Quadrature over incoming hemisphere H^{2+}
    return sum(integrand(omega) * domega for omega in hemisphere_sample(n_hat))

def get_normal(domain, x):
    return domain.get_normal(x)

def fem_anisotropic_diffusion(domain, basis_functions, sigma_a, sigma_s, M, L_external, Q0, F_dr, A):
    n = len(basis_functions)
    R = [[0.0] * n for _ in range(n)]
    S = [[0.0] * n for _ in range(n)]
    T = [[0.0] * n for _ in range(n)]
    q = [0.0] * n
    g = [0.0] * n
    F_dt = 1.0 - F_dr

    for i in range(n):
        for j in range(n):
            R[i][j] = integrate_over_domain(domain, lambda x: dot(grad(basis_functions[i], x), inverse(M(x)) * grad(basis_functions[j], x)))
            S[i][j] = (1.0 / (4.0 * PI)) * integrate_over_domain(domain, lambda x: MU_0 * sigma_a(x) * basis_functions[i](x) * basis_functions[j](x))
            T[i][j] = (1.0 / (2.0 * A)) * integrate_over_boundary(domain, lambda x: basis_functions[i](x) * basis_functions[j](x))
        q[i] = integrate_over_domain(domain, lambda x: Q0(x) * basis_functions[i](x))

    for i in range(n):
        def compute_gamma_s(x):
            n_hat = get_normal(domain, x)
            integral_val = integrate_over_hemisphere(n_hat, lambda omega: F_t(omega) * L_external(x, -omega) * dot(n_hat, omega))
            attenuation = exp(-sigma_a(x, n_hat) / sigma_s(x, n_hat))
            return attenuation * integral_val
        g[i] = (2.0 / (A * F_dt)) * integrate_over_boundary(domain, lambda x: compute_gamma_s(x) * basis_functions[i](x))

    F_matrix = [[R[i][j] + S[i][j] + T[i][j] for j in range(n)] for i in range(n)]
    r_vector = [q[i] + g[i] for i in range(n)]
    # Solve linear system (e.g., Conjugate Gradient) for coefficient vector a
    a = solve_linear_system(F_matrix, r_vector)
    return a

def query_radiance(a, basis_functions, x, omega, sigma_a, sigma_s, F_t, F_dt, A, L_external):
    phi_x = sum(a[i] * basis_functions[i](x) for i in range(len(a)))
    n_hat = get_normal(domain, x)
    integral_val = integrate_over_hemisphere(n_hat, lambda omega_in: F_t(omega_in) * L_external(x, -omega_in) * dot(n_hat, omega_in))
    attenuation = exp(-sigma_a(x, n_hat) / sigma_s(x, n_hat))
    Gamma_s_x = attenuation * integral_val
    term1 = (1.0 + 1.0 / A) * phi_x
    term2 = (4.0 / (F_dt * A)) * Gamma_s_x
    L_q = (F_t(omega) / (4.0 * PI)) * (term1 - term2)
    return L_q
```

## Subtopics

### [Blob Finite Element Method](24284-blob-finite-element-method.md)
The Blob Finite Element Method is a sparse finite element technique for solving the diffusion equation in participating media with non-constant density distributions. It represents the diffuse intensity field as a superposition of Gaussian blob basis functions, avoiding the high memory and computational costs associated with grid-based finite difference methods. It is distinguished from grid-based solvers by its use of collocation at blob centers and its natural satisfaction of zero-boundary conditions at density edges, making it suitable for interactive graphics where memory is constrained.

## Operating characteristics
*   **Complexity:** Assembly is $O(n^2)$ for dense matrices, but typically sparse. Solving the linear system dominates the computational cost [S1].
*   **Performance:** Provides a faster solution technique for the anisotropic diffusion equation compared to direct methods [S1].
*   **Strengths:** Handles anisotropic scattering explicitly via the diffusion tensor $M$ [S1].
*   **Limitations:** Approximate; accuracy degrades in low-scattering or highly absorbing regions [S1].

## Background
Originated in the context of radiative transfer for computer graphics, specifically extending the isotropic diffusion FEM approach by Arbree et al. [2009] to handle anisotropic scattering [S1]. The method was introduced in the SIGGRAPH 2010 paper "A Radiative Transfer Framework for Rendering Materials with Anisotropic Scattering" [S1].

## Sources
[S1] A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
