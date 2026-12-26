# Anisotropic Monopole Solution


## Overview
The Anisotropic Monopole Solution provides an analytical approximation for light transport in homogeneous participating media with anisotropic scattering properties [S1]. It solves the anisotropic diffusion equation for a point source by transforming the spatial coordinates to diagonalize the diffusion matrix, thereby reducing the problem to an isotropic diffusion equation in a skewed coordinate system [S1]. This method extends the isotropic monopole model to account for directional dependence in the medium's scattering behavior [S1].

## How it works
**Inputs:**
- Diffusion matrix $M \in \mathbb{R}^{3 \times 3}$, symmetric positive definite, representing the anisotropic diffusion properties of the medium [S1].
- Source power $\Phi$ [S1].
- Position vector $x \in \mathbb{R}^3$ [S1].

**Outputs:**
- Scalar field $\phi(\xi)$ representing the fluence distribution in the transformed coordinate system [S1].
- Transformed position $\xi = Px$ [S1].

**Data Structures:**
- Matrix $M$: $3 \times 3$ symmetric matrix [S1].
- Matrix $Q$: $3 \times 3$ orthogonal matrix of eigenvectors [S1].
- Matrix $D$: $3 \times 3$ diagonal matrix of eigenvalues [S1].
- Matrix $P$: $3 \times 3$ transformation matrix [S1].
- Vector $\xi$: $3 \times 1$ transformed coordinate vector [S1].

**Steps:**
1. **Define Point Source:** Model the light source as a point source at the origin radiating power $\Phi$ uniformly:
   $$Q(x) = \frac{\Phi}{4\pi} \delta(x)$$
   where $\delta(x)$ is the Dirac delta function [S1].
2. **Eigendecomposition of Diffusion Matrix:** Compute the eigendecomposition of the diffusion matrix $M$:
   $$M = Q D Q^T$$
   where $Q$ is the orthogonal matrix of eigenvectors and $D$ is the diagonal matrix of eigenvalues [S1].
3. **Compute Transformation Matrix:** Calculate the transformation matrix $P$ using the square root of the eigenvalues:
   $$P = Q D^{1/2} Q^T$$
   where $D^{1/2}$ is the diagonal matrix with entries $\sqrt{\lambda_i}$ [S1].
4. **Transform Coordinates:** For any point $x$, compute the transformed coordinates $\xi$:
   $$\xi = P x$$
   [S1].
5. **Solve Isotropic Diffusion Equation:** In the transformed space, the anisotropic diffusion equation reduces to the isotropic form:
   $$\nabla^2 \phi(\xi) = \frac{1}{4\pi} \phi(\xi) \mu_0 [\sigma_a(\cdot)] - Q_0(\xi)$$
   [S1]. The solution $\phi(\xi)$ is the standard isotropic monopole solution in $\xi$-space [G].
6. **Map Back to Original Space:** The final solution $\phi(x)$ is obtained by evaluating the isotropic solution at the transformed coordinates $\xi = Px$ [S1].

**Formulas:**
- Transformed Laplacian term:
  $$\nabla \cdot (M^{-1} \nabla \phi(x)) = \sum_{k,l=1}^3 b_{kl} \frac{\partial^2 \phi}{\partial \xi_k \partial \xi_l}$$
  where $b_{kl} = (P M^{-1} P^T)_{kl}$ [S1]. With $P = Q D^{1/2} Q^T$, $B$ becomes the identity matrix, simplifying the equation to $\nabla^2 \phi(\xi)$ [S1].
- Transformation Matrix:
  $$P = Q D^{1/2} Q^T$$
  [S1].

**Parameters:**
- $\Phi$: Total source power. Not given in the sources.
- $\mu_0$: Effective attenuation coefficient. Not given in the sources.
- $M$: Diffusion matrix. Diagonal elements represent diffusion along principal axes. Not given in the sources.

**Edge Cases and Pitfalls:**
- **Singularity at Origin:** The Dirac delta function implies infinite intensity at the source. In practice, a small cutoff distance or a Gaussian approximation is used to avoid numerical instability [G].
- **Non-Positive Definite M:** The diffusion matrix must be positive definite for the eigendecomposition to yield real, positive eigenvalues. If $M$ is not positive definite, the transformation is invalid [G].
- **Coordinate System Alignment:** The transformation assumes the medium is homogeneous. If the medium properties vary spatially, the linear transformation is only an approximation [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def anisotropic_monopole_solution(M, Phi, mu_0, x):
    # Step 1: Eigendecomposition M = Q D Q^T [G]
    eigenvalues, Q = eigendecompose_3x3(M)
    D = diag(eigenvalues)
    # Step 2: Compute P = Q D^{1/2} Q^T [S1]
    D_sqrt = diag([math.sqrt(l) for l in eigenvalues])
    P = mat_mul(mat_mul(Q, D_sqrt), transpose(Q))
    # Step 3: Transform coordinates xi = P x [S1]
    xi = mat_mul(P, x)
    # Step 4: Solve isotropic diffusion equation in xi-space [G]
    r = norm(xi)
    if r < 1e-10:
        return float('inf')
    # Isotropic monopole solution phi(xi) = (Phi / (4 * pi * r)) * exp(-mu_0 * r) [G]
    phi = (Phi / (4.0 * math.pi * r)) * math.exp(-mu_0 * r)
    return phi

def eigendecompose_3x3(M):
    # Standard 3x3 symmetric eigendecomposition [G]
    # Returns eigenvalues and orthogonal eigenvector matrix Q
    pass

def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

def transpose(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]

def diag(v):
    return [[v[i] if i == j else 0.0 for j in range(3)] for i in range(3)]

def norm(v):
    return math.sqrt(sum(x*x for x in v))
```

## Subtopics

### [Coordinate Transformation for Anisotropic Diffusion](24185-coordinate-transformation-for-anisotropic-diffusion.md)
Simplifies the anisotropic diffusion equation to the isotropic Laplacian by changing variables, assuming a homogeneous medium with a constant diffusion matrix.

## Operating characteristics
- **Time Complexity:** $O(1)$ per evaluation after precomputing the transformation matrix $P$ [G]. The eigendecomposition is $O(1)$ for a fixed $3 \times 3$ matrix [G].
- **Memory Complexity:** $O(1)$, storing only the matrices $M, Q, D, P$ and vectors $x, \xi$ [G].
- **Strengths:** Analytical solution, efficient evaluation, accounts for anisotropy [G].
- **Limitations:** Assumes homogeneous medium, point source approximation, singularity at origin [G].
- **When to Use:** Rendering anisotropic materials with homogeneous scattering properties [G].
- **When Not to Use:** Inhomogeneous media, complex source distributions, or when high accuracy near the source is required without regularization [G].

## Background
The Anisotropic Monopole Solution was introduced by Jensen et al. in their work on radiative transfer for anisotropic materials [S1]. It extends the isotropic monopole model to handle anisotropic scattering, providing a more accurate approximation for materials like anisotropic fabrics and biological tissues [S1]. The method relies on transforming the anisotropic diffusion equation into an isotropic one via a linear coordinate transformation, leveraging the eigendecomposition of the diffusion matrix [S1].

## Sources
[S1] A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
