# Explicit Camera-Space Position Gradient for Gaussian Splatting

Also called: DeMapGS position gradient, camera-space gradient of energy E

## Overview
This method computes the explicit gradient of the Gaussian splatting energy $E$ with respect to the 3D camera-space position $\mathbf{p} = (X, Y, Z)^\top$ of a Gaussian center $\boldsymbol{\mu}$ [S1]. It solves the problem of backpropagating loss gradients through the differentiable rendering pipeline for 3D Gaussian Splatting, specifically addressing the degeneracy issues present in 2D Gaussian Splatting (2DGS) where gradients are confined to a fixed plane [S1]. Unlike standard 2DGS, this method proves that the gradient $\nabla_p E$ is not confined to any fixed plane, ensuring non-degenerate optimization for 3D scenes [S1]. It builds on [UV Position Adjoint Computation](23394-uv-position-adjoint-computation.md) by providing the closed-form analytical derivatives required to update the 3D position parameters directly [S1].

## How it works
### Inputs and Outputs
**Inputs:**
- $\boldsymbol{\mu} = (X, Y, Z)^\top$: The 3D camera-space position of the Gaussian center [S1].
- $\mathbf{x} = (x, y, z)^\top$: The 3D camera-space position of the query point [S1].
- $\Sigma \in \mathbb{R}^{3 \times 3}$: The 3D covariance matrix of the Gaussian, symmetric positive semi-definite. Elements are denoted $\sigma_{ij}$ [S1].
- $Z$: The camera-space depth coordinate of the Gaussian center [S1].

**Outputs:**
- $\nabla_p E = (\partial_X E, \partial_Y E, \partial_Z E)^\top$: The gradient of the energy $E$ with respect to the Gaussian center position [S1].

### Data Structures
- $\mathbf{r} \in \mathbb{R}^3$: Residual vector [S1].
- $M \in \mathbb{R}^{2 \times 3}$: Projection Jacobian factor matrix [S1].
- $G \in \mathbb{R}^{2 \times 2}$: Inverse projected covariance factor matrix [S1].
- $\mathbf{g} \in \mathbb{R}^2$: Intermediate gradient vector in UV-depth space [S1].
- $\mathbf{h} \in \mathbb{R}^3$: Intermediate vector involving covariance and Jacobian [S1].
- $c \in \mathbb{R}^2$: Auxiliary vector derived from covariance cross-terms [S1].
- $E \in \mathbb{R}$: Scalar energy value [S1].
- $h_3 \in \mathbb{R}$: Third component of $\mathbf{h}$, scaled by depth [S1].

### Numbered Steps

1.  **Compute Residual:**
    Calculate the residual vector between the Gaussian center and the query point:
    $$ \mathbf{r} = \boldsymbol{\mu} - \mathbf{x} $$
    Let $r_1 = X - x$ and $r_2 = Y - y$ [S1].

2.  **Compute Projection Factor $M(\boldsymbol{\mu})$:**
    Construct the $2 \times 3$ matrix $M$ using the normalized coordinates $u = X/Z$ and $v = Y/Z$:
    $$ M(\boldsymbol{\mu}) = \begin{bmatrix} 1 & 0 & -u \\ 0 & 1 & -v \end{bmatrix} $$
    [S1].

3.  **Compute Inverse Projected Covariance Factor $G(\boldsymbol{\mu})$:**
    Calculate the matrix product $M \Sigma M^\top$ and invert it:
    $$ G(\boldsymbol{\mu}) = (M(\boldsymbol{\mu}) \Sigma M(\boldsymbol{\mu})^\top)^{-1} $$
    Note: $G$ is a $2 \times 2$ symmetric positive definite matrix [S1].

4.  **Compute Vector $\mathbf{g}$:**
    Using the first two components of the residual $\mathbf{r}_{2D} = (r_1, r_2)^\top$:
    $$ \mathbf{g} = Z^2 G(\boldsymbol{\mu}) \mathbf{r}_{2D} $$
    Let $g_1, g_2$ be the components of $\mathbf{g}$ [S1].

5.  **Compute Energy $E$:**
    $$ E = \frac{Z^2}{2} \mathbf{r}_{2D}^\top G(\boldsymbol{\mu}) \mathbf{r}_{2D} $$
    [S1].

6.  **Compute Vector $c(\boldsymbol{\mu})$:**
    Extract the relevant elements from $\Sigma$:
    $$ c(\boldsymbol{\mu}) = \begin{bmatrix} \sigma_{31} - u \sigma_{33} \\ \sigma_{32} - v \sigma_{33} \end{bmatrix} $$
    [S1].

7.  **Compute Scalar $\eta$ and $h_3$:**
    $$ \eta = c(\boldsymbol{\mu})^\top G(\boldsymbol{\mu}) \mathbf{r}_{2D} $$
    [S1].
    $$ h_3 = Z \eta $$
    [S1].

8.  **Compute Camera-Space Gradients:**
    Using $u = X/Z$ and $v = Y/Z$:
    $$ \partial_X E = \frac{g_1}{Z} \left( 1 + \frac{h_3}{Z} \right) $$
    [S1].
    $$ \partial_Y E = \frac{g_2}{Z} \left( 1 + \frac{h_3}{Z} \right) $$
    [S1].
    $$ \partial_Z E = \frac{1}{Z} \left( 2E - (u g_1 + v g_2) \left( 1 + \frac{h_3}{Z} \right) \right) $$
    [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_camera_space_gradient(mu, x, Sigma, Z):
    """
    Computes the gradient of Gaussian energy E with respect to camera-space position mu.
    
    Args:
        mu: np.array, shape (3,), Gaussian center (X, Y, Z).
        x: np.array, shape (3,), Query point (x, y, z).
        Sigma: np.array, shape (3, 3), 3D covariance matrix.
        Z: float, Camera-space depth of the Gaussian center (mu[2]).
        
    Returns:
        grad_p: np.array, shape (3,), Gradient (dE/dX, dE/dY, dE/dZ).
    """
    # Step 1: Residual
    r = mu - x
    r_2d = r[:2]
    
    # Step 2: Projection Factor M
    u = mu[0] / Z
    v = mu[1] / Z
    M = np.array([
        [1.0, 0.0, -u],
        [0.0, 1.0, -v]
    ])
    
    # Step 3: Inverse Projected Covariance Factor G
    M_Sigma_Mt = M @ Sigma @ M.T
    G = np.linalg.inv(M_Sigma_Mt)
    
    # Step 4: Vector g (2D)
    g = (Z ** 2) * (G @ r_2d)
    g1, g2 = g[0], g[1]
    
    # Step 5: Energy E
    E = 0.5 * (Z ** 2) * (r_2d @ (G @ r_2d))
    
    # Step 6: Vector c
    sigma31 = Sigma[2, 0]
    sigma32 = Sigma[2, 1]
    sigma33 = Sigma[2, 2]
    c = np.array([
        sigma31 - u * sigma33,
        sigma32 - v * sigma33
    ])
    
    # Step 7: Scalar eta and h3
    eta = c @ (G @ r_2d)
    h3 = Z * eta
    
    # Step 8: Camera-Space Gradients
    factor = 1.0 + (h3 / Z)
    
    dE_dX = (g1 / Z) * factor
    dE_dY = (g2 / Z) * factor
    dE_dZ = (1.0 / Z) * (2.0 * E - (u * g1 + v * g2) * factor)
    
    grad_p = np.array([dE_dX, dE_dY, dE_dZ])
    return grad_p
```

### Parameters and Typical Values
Not given in the sources. [S1]

### Edge Cases and Pitfalls
- **2DGS Degeneracy:** In the specific case of 2D Gaussian Splatting where depth variance and cross-covariances are zero ($\Sigma_{13} = \Sigma_{23} = \Sigma_{33} = 0$), the vector $c(\boldsymbol{\mu})$ becomes $\mathbf{0}$, leading to $h_3 = 0$ [S1]. This causes the gradient $\nabla_p E$ to lie in a fixed plane orthogonal to $(x, y, 1)^\top$, making it effectively two-dimensional and degenerate for 3D optimization [S1].

### Subtopics
#### UV Position Adjoint Computation
Computes gradients in UV-depth space via reverse-mode differentiation through filter-weighted lookup, avoiding analytical filter gradients [S1]. It sets apart by operating in UV-depth coordinates rather than camera space [G]. Choose it when the rendering pipeline requires UV-space gradients before conversion [S1]. [Link](23394-uv-position-adjoint-computation.md)

#### 3D Gaussian Splatting
A differentiable rendering framework for explicit 3D Gaussian primitives [S1]. It sets apart by optimizing 3D positions, covariances, and opacities directly in camera space [G]. Choose it for full 3D scene reconstruction and optimization [S1]. [Link](12345-3d-gaussian-splatting.md)

## Operating characteristics
Not given in the sources. [S1]

## Background
This method originates from the DeMapGS paper, which introduces a differentiable rendering approach for simultaneous mesh deformation and surface attribute mapping using Gaussian Splatting [S1]. The explicit gradient computation was derived to ensure stable optimization of 3D Gaussian positions, addressing the degeneracy issues observed in earlier 2DGS formulations [S1]. The non-degeneracy proof is a key theoretical contribution, showing that the gradient does not lie in any fixed plane for general 3D covariances [S1].

## Sources
[S1] DeMapGS: Simultaneous Mesh Deformation and Surface Attribute Mapping via Gaussian Splatting, https://doi.org/10.1145/3757377.3763860, fetched 2026-10-30
