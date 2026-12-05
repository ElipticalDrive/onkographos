# Coordinate Transformation for Anisotropic Diffusion

Also called: Diagonalization of Diffusion Matrix, Skewed Coordinate System for Anisotropic Diffusion

## Overview
This method simplifies the anisotropic diffusion equation $\nabla \cdot (M^{-1} \nabla \phi(x))$ to the isotropic Laplacian $\nabla^2 \phi(\xi)$ by changing variables from $x$ to $\xi = Px$ [S1]. It provides an analytical pathway to solve anisotropic diffusion problems by mapping them to a transformed space where standard isotropic solutions apply, assuming a homogeneous medium with a constant diffusion matrix [S1].

## How it works
**Inputs:**
*   $M$: The $3 \times 3$ symmetric positive definite diffusion matrix [S1].
*   $\sigma_a$: The absorption coefficient [S1].
*   $\Phi$: The total source strength [S1].

**Outputs:**
*   Transformed coordinates $\xi$ [S1].
*   Transformed source term $Q_0(\xi)$ [S1].
*   The isotropic diffusion equation in $\xi$-space [S1].

**Data Structures:**
*   $M$: $3 \times 3$ matrix [S1].
*   $P$: $3 \times 3$ transformation matrix [S1].
*   $Q$: Orthogonal matrix of eigenvectors [S1].
*   $D$: Diagonal matrix of eigenvalues [S1].

**Steps:**

1.  **Eigendecomposition:** Compute the eigendecomposition of the diffusion matrix $M$:
    $$ M = Q D Q^T $$ [S1]

2.  **Construct Transformation Matrix:** Define the transformation matrix $P$ as:
    $$ P = Q D^{1/2} Q^T $$
    Here, $D^{1/2}$ is the diagonal matrix with entries $\sqrt{D_{ii}}$ [S1].

3.  **Define Coordinate Change:** Map original coordinates $x$ to transformed coordinates $\xi$:
    $$ \xi = P x $$
    This choice makes $B = PM^{-1}P^T$ the identity matrix, so the anisotropic Laplacian term $\nabla \cdot (M^{-1} \nabla \phi(x))$ becomes the isotropic Laplacian $\nabla^2 \phi(\xi)$ [S1].

4.  **Transform Source Term:** The 0th-order source term in the new coordinates is scaled by the determinant of $P$:
    $$ Q_0(\xi) = \Phi |\det P| \delta(\xi) $$
    where $\det P = \sqrt{\det M} > 0$ [S1].

5.  **Solve Isotropic Equation:** Solve the resulting isotropic diffusion equation in $\xi$-space:
    $$ \nabla^2 \phi(\xi) - \frac{1}{4\pi} \mu_0[\sigma_a] \phi(\xi) = -Q_0(\xi) $$ [S1]

**Parameters:**
*   $M$: Must be positive definite [S1].
*   $\mu_0[\sigma_a]$: Nonnegative constant [S1].

**Edge Cases and Pitfalls:**
*   **Inhomogeneity:** The method assumes $M$ is constant; if the flake distribution varies with position, the transformation does not fully diagonalize the operator due to additional derivative terms [S1].
*   **Singularity:** $M$ must be invertible (positive definite) [S1].

## Subtopics

### [Anisotropic Dipole BSSRDF](24193-anisotropic-dipole-bssrdf.md)
The Anisotropic Dipole BSSRDF extends the standard isotropic dipole model by applying this coordinate transformation to the anisotropic diffusion equation [24193-anisotropic-dipole-bssrdf.md]. It solves for a dipole source configuration in the transformed isotropic space and maps the result back [24193-anisotropic-dipole-bssrdf.md]. It is chosen when directional diffusion (e.g., in layered or fibrous materials) must be modeled efficiently using analytical solutions [24193-anisotropic-dipole-bssrdf.md].

### Anisotropic Robin Boundary Conditions
This variant adapts the boundary conditions for the transformed space [S1]. The condition specifies that the net inward flux $\Gamma^{\text{in}}(x)$ matches the fraction $F_{\text{dr}}$ of the outward flux $\Gamma^{\text{ref}}(x)$ reflected by interface effects [S1].
*   **Flux Definitions:**
    $$ \Gamma^{\text{in}}(x) = \int_{H^{2-}} L(x, \omega) |\omega \cdot n| \, d\omega $$
    $$ \Gamma^{\text{ref}}(x) = F_{\text{dr}} \int_{H^{2+}} L(x, \omega) |\omega \cdot n| \, d\omega $$
    where $H^{2-}$ is the inward hemisphere, $n$ points outwards, and $F_{\text{dr}}$ is the reflected fraction [S1].
*   **Derived Condition:** Substituting the two-term expansion of $L$ yields:
    $$ \frac{1}{4} \phi(x) - \frac{A}{2} n \cdot E(x) = 0 $$
    where $A = (1 + F_{\text{dr}}) / (1 - F_{\text{dr}})$ [S1].
*   **Reflected Fraction Approximation:** For mismatched boundaries, $F_{\text{dr}}$ is approximated using the relative refractive index $\eta$ (Egan and Hilgeman [1979]):
    $$ F_{\text{dr}} = -\frac{1.440}{\eta^2} + \frac{0.710}{\eta} + 0.668 + 0.0636\eta $$ [S1]
*   **Final Anisotropic Boundary Condition:** By solving for the energy density gradient $E(x)$ in the diffusion equation and substituting, the final condition in terms of diffusion variables is:
    $$ \frac{1}{4} \phi(x) + \frac{A}{2} n^T M^{-1} (\nabla \phi(x) - 3Q_1(x)) = 0 $$ [S1]

## Operating characteristics
*   **Complexity:** The transformation requires an eigendecomposition of a $3 \times 3$ matrix, which is $O(1)$ per material instance [G]. The subsequent solution relies on the complexity of the underlying isotropic solver [G].
*   **Strengths:** Reduces anisotropic problems to well-understood isotropic analytical solutions [S1]. Efficient for homogeneous media [S1].
*   **Limitations:** Only applicable when the diffusion matrix $M$ is constant (homogeneous medium) [S1].

## Background
The method originates from the application of the diffusion approximation to radiative transfer in participating media, specifically for materials with anisotropic scattering properties such as micro-flakes [S1]. It was formalized in the context of subsurface scattering rendering by Krivánek et al. [S1]. The technique leverages linear algebra properties of the diffusion tensor to decouple directional dependencies [S1].

## Sources
[S1] A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
