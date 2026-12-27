# Gaussian Lifting and Hologram Transform

Also called: Lifting 2D covariance to 3D, Ray space to hologram space transform

## Overview
This method reconstructs a valid 3D Gaussian representation from its 2D projected image-space approximation to enable Computer-Generated Holography (CGH) [S1]. While [2D Gaussian Splatting Projection](20513-2d-gaussian-splatting-projection.md) computes the 2D mean and covariance for efficient rasterization, it discards depth information required for wave optics simulation [S1]. This method "lifts" the 2D covariance back into 3D ray space and transforms it into the hologram coordinate system defined by the spatial light modulator (SLM) geometry [S1].

## How it works
**Inputs:**
- World-space Gaussian mean $\bar{w}$ and covariance $\Sigma_w$ [S1].
- World-to-view transformation matrix $W$ [S1].
- Jacobian of the projective transform $J$ [S1].
- Hologram-to-ray transformation matrix $T_{r \rightarrow h}$ [S1].

**Outputs:**
- Hologram-space mean $\boldsymbol{\mu}$ [S1].
- Hologram-space covariance $\Sigma$ [S1].

**Data Structures:**
- Matrices and vectors are real-valued [G].

**Steps:**

1.  **Compute Ray Space Mean:**
    Transform the world-space mean $\bar{w}$ to ray space coordinates $\mathbf{x}_r$ using the projective mapping $\mathbf{m}$ and view matrix $W$ [S1]:
    $$ \mathbf{x}_r = \mathbf{m}(W\mathbf{x}_w) \quad (\text{Eq. S11}) $$
    Specifically, the augmented 2D center $\bar{r}$ is redefined with the depth value of the Gaussian in view space [S1]:
    $$ \bar{r} = \frac{\mathbf{m}(W\bar{w})}{(W\bar{w})^2} \quad (\text{Eq. S6}) $$

2.  **Lift 2D Covariance to 3D Ray Space:**
    a. Perform Eigenvalue decomposition on the projected 2D covariance matrix $JW\Sigma_w W^\top J^\top$ to obtain 2D rotation $R'_r \in \mathbb{R}^{2\times2}$ and scales $S'_r \in \mathbb{R}^{2\times2}$ [S1]:
    $$ JW\Sigma_w W^\top J^\top = R'_r S''_r R'_r^\top \quad (\text{Eq. S7}) $$
    *(Note: The source uses $S''_r$ in Eq. S7 and $S'_r$ in Eq. S9; both refer to the diagonal scale matrix derived from the eigenvalues.)* [S1].

    b. Augment the 2D rotation matrix $R'_r$ with zero rotation around the x and y axes and set the z-scale to zero to form $R_r$ [S1]:
    $$ R_r = \begin{bmatrix} R'_r & 0 \\ 0 & 1 \end{bmatrix} \quad (\text{Eq. S8}) $$

    c. Define the scaled matrix $S_r$ by augmenting $S'_r$ with a zero row for the z-dimension [S1]:
    $$ S_r = \begin{bmatrix} S'_r \\ 0 \end{bmatrix} \quad (\text{Eq. S9}) $$

    d. Acquire the lifted 3D covariance $\Sigma_r \in \mathbb{R}^{3\times3}$ [S1]:
    $$ \Sigma_r = R_r S_r S_r^\top R_r^\top \quad (\text{Eq. S10}) $$

3.  **Transform to Hologram Space:**
    Apply the 3D affine transformation matrix $T_{r \rightarrow h}$ to map ray space coordinates to hologram space [S1]. The origin of the hologram coordinate system is at the center of the SLM, with the SLM positioned at the $z=0$ plane [S1].

    a. Transform the covariance [S1]:
    $$ \Sigma = T_{r \rightarrow h} \Sigma_r T_{r \rightarrow h}^T \quad (\text{Eq. S12}) $$

    b. Transform the mean [S1]:
    $$ \boldsymbol{\mu} = T_{r \rightarrow h} \boldsymbol{\mu}_r \quad (\text{Eq. S13}) $$

4.  **Unified Transformation:**
    The final covariance $\Sigma$ and mean $\boldsymbol{\mu}$ can be derived directly from world space parameters by combining all transformations [S1]:
    $$ \Sigma = (T_{r \rightarrow h} J W R_w S_w) S_w^T R_w^T W^T J^T T_{r \rightarrow h}^T = TT^T = RSS^T R^T \quad (\text{Eqs. S14-S16}) $$
    $$ \boldsymbol{\mu} = T_{r \rightarrow h} \mathbf{m}(W \boldsymbol{\mu}_w) \quad (\text{Eq. S17}) $$
    Where $R$ and $S$ are the final rotation and scaling matrices defining $\Sigma$ [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def gaussian_lifting_and_hologram_transform(
    mu_w: np.ndarray,      # World space mean, shape (3,)
    Sigma_w: np.ndarray,   # World space covariance, shape (3, 3)
    W: np.ndarray,         # World-to-view matrix, shape (4, 4)
    J: np.ndarray,         # Jacobian of projective transform, shape (2, 3)
    T_r_to_h: np.ndarray,  # Ray-to-hologram transform, shape (3, 3) or (4, 4)
    view_depth: float      # Depth of the Gaussian in view space
) -> tuple:
    """
    Lifts 2D projected Gaussian to 3D hologram space.
    
    Args:
        mu_w: World space mean vector.
        Sigma_w: World space covariance matrix.
        W: World-to-view transformation matrix.
        J: Jacobian of the projective transform.
        T_r_to_h: Transformation matrix from ray space to hologram space.
        view_depth: Depth value of the Gaussian in view space.
        
    Returns:
        mu_h: Hologram space mean.
        Sigma_h: Hologram space covariance.
    """
    
    # Step 1: Compute Ray Space Mean
    # Transform world mean to view space and apply projective mapping m
    mu_w_hom = np.append(mu_w, 1.0)
    mu_view_hom = W @ mu_w_hom
    # m extracts 2D coordinates and normalizes by depth (Eq. S6/S11)
    mu_view_2d = mu_view_hom[:2] / mu_view_hom[3]
    # Augment with view-space depth to form 3D ray-space mean
    mu_r = np.array([mu_view_2d[0], mu_view_2d[1], view_depth])
    
    # Step 2: Lift 2D Covariance to 3D Ray Space
    # Project 3D covariance to 2D: Sigma_2d = J * Sigma_w * J^T
    Sigma_2d = J @ Sigma_w @ J.T
    
    # Eigenvalue decomposition to get 2D rotation and scales (Eq. S7)
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma_2d)
    # S'_r is the diagonal matrix of scales (sqrt of eigenvalues)
    S_prime_r = np.diag(np.sqrt(eigenvalues))
    # R'_r is the 2D rotation matrix (columns are eigenvectors)
    R_prime_r = eigenvectors
    
    # Augment R'_r to 3x3 with zero rotation around x/y and identity for z (Eq. S8)
    R_r = np.eye(3)
    R_r[:2, :2] = R_prime_r
    
    # Augment S'_r to 3x2 with a zero row for the z-dimension (Eq. S9)
    S_r = np.vstack([S_prime_r, np.zeros((1, 2))])
    
    # Compute lifted 3D covariance (Eq. S10)
    Sigma_r = R_r @ (S_r @ S_r.T) @ R_r.T
    
    # Step 3: Transform to Hologram Space
    # Apply affine transformation T_r_to_h (Eq. S12/S13)
    if T_r_to_h.shape[0] == 4:
        mu_r_hom = np.append(mu_r, 1.0)
        mu_h_hom = T_r_to_h @ mu_r_hom
        mu_h = mu_h_hom[:3] / mu_h_hom[3]
    else:
        mu_h = T_r_to_h @ mu_r
        
    Sigma_h = T_r_to_h @ Sigma_r @ T_r_to_h.T
    
    return mu_h, Sigma_h
```

**Parameters:**
- **SLM Position:** The origin of the hologram coordinate system is at the center of the SLM, with the SLM positioned at the $z=0$ plane [S1].
- **$T_{r \rightarrow h}$:** Determined by the optical parameters of the holographic display, such as the focal length of the eyepiece, which remaps $z$-values from ray space to the desired depth range [S1].

**Edge Cases and Pitfalls:**
- The lifting process requires the depth value of the Gaussian in view space to augment the 2D center [S1].

## Operating characteristics
- Time complexity is dominated by matrix multiplications and eigenvalue decomposition of a $2 \times 2$ matrix, which is constant time $O(1)$ per Gaussian [G].
- Memory complexity is $O(1)$ per Gaussian for storing the transformed mean and covariance [G].
- The method enables the use of 2D Gaussian Splatting for holographic display by providing the necessary 3D depth and covariance information for CGH [S1].
- The lifting assumes the 2D projection contains sufficient information to reconstruct the 3D orientation and scale [S1].

## Background
This method originates from "Gaussian Wave Splatting for Computer-Generated Holography" [S1]. It addresses the gap between raster-based 2D Gaussian Splatting and wave-based holographic rendering by providing a geometric pipeline to convert optimized 2D Gaussians into a format suitable for hologram generation [S1].

## Sources
[S1] Gaussian Wave Splatting for Computer-Generated Holography, https://doi.org/10.1145/3731163, fetched 2026-11-03
