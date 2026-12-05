# Anisotropic Monopole Solution


## Overview
The Anisotropic Monopole Solution provides an analytical solution to the anisotropic diffusion equation for a point source in an infinite homogeneous medium [S1]. It solves the problem by transforming spatial coordinates to a skewed system where the diffusion matrix becomes the identity matrix, thereby reducing the anisotropic problem to the known isotropic monopole solution [S1].

## How it works
**Inputs:**
- Diffusion matrix $M \in \mathbb{R}^{3 \times 3}$ [S1].
- Source power $\Phi$ [S1].
- Absorption coefficient $\sigma_a$ [S1].
- Position vector $x \in \mathbb{R}^3$ [S1].

**Outputs:**
- Scalar flux $\phi(x)$ at position $x$ [S1].

**Data Structures:**
- $M$: $3 \times 3$ diffusion matrix [S1].
- $Q$: $3 \times 3$ orthogonal matrix of eigenvectors [S1].
- $D$: $3 \times 3$ diagonal matrix of eigenvalues [S1].
- $P$: $3 \times 3$ transformation matrix [S1].
- $\xi$: Transformed coordinate vector [S1].

**Steps:**

1.  **Define the Point Source:**
    The source is defined at the origin radiating power $\Phi$ uniformly:
    $$Q(x) = \frac{\Phi}{4\pi} \delta(x)$$
    For the monopole case, the first-order source term $Q_1(x)$ is zero [S1].

2.  **Eigendecomposition of Diffusion Matrix:**
    Compute the eigendecomposition of the diffusion matrix $M$:
    $$M = Q D Q^T$$
    where $Q$ contains the eigenvectors and $D$ is a diagonal matrix containing the eigenvalues $\lambda_i$ [S1].

3.  **Compute Transformation Matrix $P$:**
    Calculate $P$ using the square root of the eigenvalues:
    $$P = Q D^{1/2} Q^T$$
    Here, $D^{1/2}$ is the diagonal matrix with entries $\sqrt{\lambda_i}$ [S1].

4.  **Transform Coordinates:**
    Map the physical position $x$ to the skewed coordinate system $\xi$:
    $$\xi = P x$$
    This linear transformation ensures that the higher-order derivative terms in the diffusion operator vanish [S1].

5.  **Verify Isotropic Reduction:**
    The matrix $B$ defined by $b_{kl} = (P M^{-1} P^T)_{kl}$ becomes the identity matrix [S1]. Consequently, the anisotropic diffusion operator reduces to the isotropic Laplacian:
    $$\nabla \cdot (M^{-1} \nabla \phi(x)) = \nabla^2 \phi(\xi)$$
    [S1]

6.  **Solve Isotropic Equation:**
    Substitute the transformed terms into the diffusion equation. The equation becomes:
    $$\nabla^2 \phi(\xi) = \frac{1}{4\pi} \phi(\xi) \mu_0 [\sigma_a(\cdot)] - Q_0(\xi)$$
    Solve this isotropic equation for $\phi(\xi)$ using the standard monopole solution for the transformed coordinates $\xi$ [S1].

7.  **Map Back to Physical Space:**
    The final flux $\phi(x)$ is obtained by evaluating the isotropic solution at $\xi = Px$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def anisotropic_monopole_solution(M, Phi, x):
    """
    Computes the coordinate transformation for the anisotropic monopole solution.
    
    Args:
        M: 3x3 diffusion matrix (symmetric positive definite).
        Phi: Total source power.
        x: 3D position vector where flux is evaluated.
        
    Returns:
        xi: Transformed coordinates where the diffusion operator is isotropic.
    """
    # Step 2: Eigendecomposition M = Q D Q^T
    eigenvalues, eigenvectors = np.linalg.eigh(M)
    Q = eigenvectors
    D_half_diag = np.diag(np.sqrt(eigenvalues))
    
    # Step 3: Compute transformation matrix P = Q D^(1/2) Q^T
    P = Q @ D_half_diag @ Q.T
    
    # Step 4: Transform coordinates xi = P x
    xi = P @ x
    
    # Step 5 & 6: The transformed equation is ∇²φ(ξ) = (1/4π) φ(ξ) μ₀[σₐ(·)] - Q₀(ξ) [S1].
    # The sources do not provide the closed-form isotropic solution for φ(ξ).
    # An implementer must substitute the standard isotropic monopole solution 
    # for the transformed coordinates ξ [G].
    
    # Step 7: Map back to physical space by evaluating the isotropic solution at ξ = Px.
    return xi
```

**Parameters:**
- $\Phi$: Source power [S1].
- $\sigma_a$: Absorption coefficient [S1].
- $M$: Diffusion matrix [S1].

**Edge Cases and Pitfalls:**
- **Homogeneity Requirement:** The method assumes the medium is homogeneous and $M$ is constant [S1]. If $M$ varies with position, the transformation $\xi(x)$ is no longer linear, and higher-order derivative terms do not vanish [S1].
- **Singularity:** The sources do not specify how to handle the singularity at $x=0$ or numerical precision limits near the source [S1].

## Subtopics

### [Coordinate Transformation for Anisotropic Diffusion](24185-coordinate-transformation-for-anisotropic-diffusion.md)
This method simplifies the anisotropic diffusion equation by transforming spatial coordinates to a skewed system where the diffusion matrix becomes the identity matrix, reducing the problem to the isotropic Laplacian. It sets itself apart from direct numerical solvers by providing an analytical pathway to leverage isotropic solutions (such as the monopole profile) for anisotropic media, provided the medium is homogeneous and the diffusion matrix is constant.

## Operating characteristics
Not given in the sources.

## Background
The method extends the BSSRDF dipole model proposed by Jensen et al. [2001] to anisotropic media by solving the anisotropic diffusion equation for a point source [S1].

## Sources
[S1] A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
