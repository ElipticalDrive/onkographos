# Anisotropic Dipole BSSRDF

Also called: Anisotropic Dipole, Anisotropic diffusion solution, Dipole model for anisotropic media

## Overview
The Anisotropic Dipole BSSRDF approximates subsurface scattering in participating media where light diffusion is directionally dependent [S1]. It extends the standard isotropic dipole model by applying a linear coordinate transformation to the anisotropic diffusion equation, solving for a dipole source configuration in the transformed isotropic space, and mapping the result back to the original space [S1]. Unlike the isotropic case, which assumes uniform diffusion, this method accounts for preferred diffusion directions while maintaining the computational efficiency of an analytical solution [S1]. It builds on [Coordinate Transformation for Anisotropic Diffusion](24185-coordinate-transformation-for-anisotropic-diffusion.md) [S1].

## How it works
The method computes the diffuse radiant exitance $dM_o(x)$ at a surface point $x$ resulting from a collimated beam of light incident at the same point [S1]. The core idea is to transform the anisotropic diffusion operator into the isotropic Laplacian, solve the standard dipole problem, and transform the distances and normalization factors back [S1].

### Inputs and Outputs
**Inputs:**
*   $x$: The observation point on the surface (3D vector) [S1].
*   $n$: The surface normal at $x$ (3D vector, unit length) [S1].
*   $M$: The $3 \times 3$ diffusion matrix describing the anisotropic medium properties [S1].
*   $\sigma_a$: The absorption coefficient (scalar) [S1].
*   $\sigma_s$: The scattering coefficient (scalar) [S1].
*   $\sigma_t$: The total coefficient, $\sigma_t = \sigma_a + \sigma_s$ (scalar) [S1].
*   $\mu_0$: The mean cosine of the phase function (scalar) [S1].
*   $\Phi$: The total power of the point source (scalar), appearing in the transformed source term $Q_0(\xi) = \Phi |\det P| \delta(\xi)$ [S1].
*   $A$: The extrapolation boundary constant, related to the refractive index mismatch (scalar) [S1].

**Outputs:**
*   $dM_o(x)$: The diffuse radiant exitance (scalar) [S1].

### Data Structures
*   **Diffusion Matrix $M$**: A symmetric positive-definite $3 \times 3$ matrix [S1].
*   **Transformation Matrix $P$**: A $3 \times 3$ matrix computed from $M$ [S1].
*   **Source Positions**: $x_r$ (real source) and $x_v$ (virtual source), both 3D vectors [S1].

### Parameters and Constants
*   $\beta$: The absorption-related decay constant, defined as $\beta = \sqrt{\frac{\mu_0 \sigma_a}{4\pi}}$ [S1].
*   $\bar{\alpha}(n)$: The albedo term, defined as $\bar{\alpha}(n) = \sigma_s / \sigma_t$, accounting for the first scattering event in the collimated beam approximation [S1].
*   $\det P$: The determinant of the transformation matrix $P$ [S1].

### Step-by-Step Method

1.  **Compute Transformation Matrix $P$**:
    Perform eigendecomposition on the diffusion matrix $M$:
    $$ M = Q D Q^T $$
    where $Q$ is the orthogonal matrix of eigenvectors and $D$ is the diagonal matrix of eigenvalues [S1].
    Compute $P$:
    $$ P = Q D^{1/2} Q^T $$
    This ensures that $P M^{-1} P^T = I$, transforming the anisotropic operator $\nabla \cdot (M^{-1} \nabla)$ into the isotropic Laplacian $\nabla^2$ [S1].

2.  **Determine Extrapolated Boundary Distance $d_p$**:
    Calculate the distance to the extrapolated boundary along the normal direction:
    $$ d_p = 2 A n^T M^{-1} n $$
    This defines the plane in the original space where the fluence is assumed to vanish [S1].

3.  **Compute Real Source Position $x_r$**:
    Position the real source one mean free path below the surface along the normal:
    $$ x_r = -\frac{1}{\sigma_t} n $$
    This matches the mean free path at normal incidence [S1].

4.  **Compute Virtual Source Position $x_v$**:
    The virtual source is the mirror image of the real source across the extrapolated boundary in the transformed space [S1]. In the original space, the mirroring direction is given by the vector $v = P^{-1}(p_1 \times p_2)$, where $p_1$ and $p_2$ are the first two columns of $P$ [S1].
    
    The position is calculated as:
    $$ x_v = x_r + 2 \left( \frac{1}{\sigma_t} + d_p \right) \frac{v}{n^T v} $$
    Here, the term $\frac{1}{\sigma_t} + d_p$ represents the distance from the real source to the extrapolated boundary in the transformed metric, scaled appropriately [S1].

5.  **Compute Transformed Distances**:
    Calculate the distances from the observation point $x$ to the sources in the transformed space:
    $$ d_r = \| P (x - x_r) \|_2 $$
    $$ d_v = \| P (x - x_v) \|_2 $$
    These distances replace the Euclidean distance used in the isotropic case [S1].

6.  **Compute Coefficients $C_1$ and $C_2$**:
    $$ C_1 = | n^T x_r | (\beta d_r + 1) $$
    $$ C_2 = | n^T x_v | (\beta d_v + 1) $$
    These coefficients arise from differentiating the fluence with respect to the normal direction and evaluating at the surface [S1].

7.  **Calculate Radiant Exitance $dM_o(x)$**:
    The final BSSRDF value is:
    $$ dM_o(x) = \Phi \frac{\bar{\alpha}(n) \det P}{4\pi} \left[ C_1 \frac{e^{-\beta d_r}}{d_r^3} + C_2 \frac{e^{-\beta d_v}}{d_v^3} \right] $$
    The factor $\det P$ appears in the normalization due to the change of variables in the source term $Q_0(\xi) = \Phi |\det P| \delta(\xi)$ [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def anisotropic_dipole_bssrdf(x, n, M, sigma_a, sigma_s, mu_0, Phi, A):
    """
    Computes the Anisotropic Dipole BSSRDF.
    
    Args:
        x: numpy array (3,), observation point on surface.
        n: numpy array (3,), surface normal (unit length).
        M: numpy array (3,3), diffusion matrix.
        sigma_a: float, absorption coefficient.
        sigma_s: float, scattering coefficient.
        mu_0: float, mean cosine of phase function.
        Phi: float, total power of the point source.
        A: float, extrapolation boundary constant.
        
    Returns:
        float, radiant exitance dM_o(x).
    """
    # 1. Compute Transformation Matrix P
    eigenvalues, eigenvectors = np.linalg.eigh(M)
    D_half = np.diag(np.sqrt(eigenvalues))
    Q = eigenvectors
    P = Q @ D_half @ Q.T
    
    # Precompute M_inv and det_P
    M_inv = np.linalg.inv(M)
    det_P = np.linalg.det(P)
    
    # 2. Compute beta
    beta = np.sqrt(mu_0 * sigma_a / (4.0 * np.pi))
    
    # 3. Compute sigma_t and albedo
    sigma_t = sigma_a + sigma_s
    alpha_bar = sigma_s / sigma_t
    
    # 4. Compute extrapolated boundary distance d_p
    d_p = 2.0 * A * (n @ M_inv @ n)
    
    # 5. Compute real source position x_r
    x_r = - (1.0 / sigma_t) * n
    
    # 6. Compute virtual source position x_v
    P_inv = np.linalg.inv(P)
    p1 = P[:, 0]
    p2 = P[:, 1]
    cross_prod = np.cross(p1, p2)
    v = P_inv @ cross_prod
    
    denom = n @ v
    
    # Avoid division by zero if v is parallel to n (degenerate case)
    if np.abs(denom) < 1e-10:
        x_v = x_r + 2 * (1.0 / sigma_t + d_p) * n
    else:
        x_v = x_r + 2.0 * (1.0 / sigma_t + d_p) * (v / denom)
        
    # 7. Compute transformed distances d_r and d_v
    d_r = np.linalg.norm(P @ (x - x_r))
    d_v = np.linalg.norm(P @ (x - x_v))
    
    # 8. Compute coefficients C1 and C2
    C1 = np.abs(n @ x_r) * (beta * d_r + 1.0)
    C2 = np.abs(n @ x_v) * (beta * d_v + 1.0)
    
    # 9. Compute Radiant Exitance
    term1 = C1 * np.exp(-beta * d_r) / (d_r**3)
    term2 = C2 * np.exp(-beta * d_v) / (d_v**3)
    
    norm_factor = Phi * alpha_bar * det_P / (4.0 * np.pi)
    
    dM_o = norm_factor * (term1 + term2)
    
    return dM_o
```

### Edge Cases and Pitfalls
*   **Artifacts from Coordinate Dropping**: The original implementation notes that a heuristic is often needed to map the 3D BSSRDF result to a 2D surface projection for rendering [S1]. Dropping one coordinate of the distance function $dM_o$ to keep implementation simple introduces artifacts on the sides of slabs [S1]. A smoother heuristic is recommended to remove these [S1].
*   **Maximum Value Location**: The anisotropic BSSRDF may not achieve its maximum value at the point of incidence if the diffusion axis is tilted relative to the surface plane [S1]. This reflects a disagreement between embedded point source and collimated beam solutions [S1]. If this behavior is undesirable, the dipole solution can be re-centered to remove the inconsistency [S1].
*   **Far-Field Accuracy**: The dipole solution is accurate only in the far field [S1]. It does not model low-order scattering effects where concentrated beam sources propagate perpendicularly to the main diffusion direction [S1].
*   **Isotropic Typos**: In the isotropic limit, the original Jensen et al. [2001] equation (4) contains typos [S1]. The correct radiant exitance formula requires differentiating the fluence with respect to the normal direction and evaluating at $x_3=0$ [S1]. The derived formula above corrects for this [S1].

## Operating characteristics
*   **Time Complexity**: The method involves a fixed number of $3 \times 3$ matrix operations (eigendecomposition, matrix multiplication, inversion) [S1]. The eigendecomposition of $M$ can be precomputed for a homogeneous medium [S1]. Per-point evaluation is $O(1)$ with a small constant factor [S1].
*   **Memory Complexity**: $O(1)$ additional memory per point, plus storage for the precomputed matrices $P$ and $M^{-1}$ [S1].
*   **Strengths**:
    *   Fast analytical evaluation compared to numerical methods [S1].
    *   Captures anisotropic diffusion effects (directional spreading) that isotropic models miss [S1].
    *   Maintains connection to the underlying radiative transfer equation via the diffusion matrix [S1].
*   **Limitations**:
    *   Inaccurate in the near field (close to the source) [S1].
    *   Does not model perpendicular scattering lobes caused by concentrated beams [S1].
    *   Requires the medium to be homogeneous for the simple transformation to hold [S1].
    *   Artifacts may appear if the 3D-to-2D projection heuristic is naive (dropping coordinates) [S1].
*   **When to Use**: Suitable for real-time or interactive rendering of anisotropic subsurface scattering where high-frequency near-field accuracy is not critical, and performance is a concern [S1]. Ideal for materials like marble, skin with layered structures, or fabrics where diffusion is directional [S1].
*   **When Not to Use**: When near-field accuracy is required, or when the medium is highly heterogeneous [S1].

## Background
The Anisotropic Dipole BSSRDF was introduced by Krivánek et al. in 2010 as an extension of the isotropic dipole BSSRDF by Jensen et al. [2001] [S1]. The isotropic dipole model, based on Farrell et al. [1992], approximates subsurface scattering by placing a real and a virtual light source in a half-space [S1]. Krivánek et al. [2010] generalized this to anisotropic media by utilizing the coordinate transformation technique described in [Coordinate Transformation for Anisotropic Diffusion](24185-coordinate-transformation-for-anisotropic-diffusion.md) [S1]. This allows the anisotropic diffusion equation $\nabla \cdot (M^{-1} \nabla \phi) = \dots$ to be mapped to the isotropic Laplacian $\nabla^2 \phi(\xi) = \dots$ via $\xi = Px$ [S1]. The method was validated against Finite Element Method solutions and Monte Carlo simulations, confirming its accuracy in the far field while noting discrepancies in near-field low-order scattering [S1].

## Sources
[S1] A radiative transfer framework for rendering materials with anisotropic ..., https://www.cs.cornell.edu/~kb/publications/SIG10AnisoTR.pdf, fetched 2026-10-29
