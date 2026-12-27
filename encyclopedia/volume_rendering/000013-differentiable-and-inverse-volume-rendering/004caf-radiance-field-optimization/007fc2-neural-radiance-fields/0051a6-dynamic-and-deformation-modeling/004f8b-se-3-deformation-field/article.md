# SE(3) Deformation Field

Also called: 6-DOF SE(3) field, Rigid transformation field, Screw axis deformation

## Overview
The SE(3) Deformation Field models dynamic scene motion as a rigid body transformation (rotation and translation) applied to a canonical volume, replacing per-point translation fields with a single screw axis parameterization [S1, S2]. This approach simplifies optimization by requiring only one rotation parameter across space to encode global rotation, rather than distinct translation magnitudes for each point [S1]. It is used in NeRF-based dynamic reconstruction and 3D Gaussian Splatting to model rigid rotational motion [S1, S2].

## How it works
The method warps a query point $\mathbf{x}$ at time $t$ to a canonical coordinate $\mathbf{x}_0$ using a rigid transformation derived from a screw axis [S1].

**Inputs:**
- Spatial coordinates $\mathbf{x} \in \mathbb{R}^3$ and time $t \in \mathbb{R}$ (or discrete frame index) [G].
- A neural network (MLP) $\mathcal{M}$ that predicts deformation parameters [S1].

**Outputs:**
- Canonical coordinate $\mathbf{x}_0 \in \mathbb{R}^3$ [G].
- Homogeneous transformation matrix $\mathbf{T} \in \mathbb{R}^{4 \times 4}$ [S1].

**Data Structures:**
- **Screw Axis Parameters** $\mathbf{S} \in \mathbb{R}^6$: A vector containing the rotation axis $\mathbf{r} \in \mathbb{R}^3$ and a direction vector $\mathbf{v} \in \mathbb{R}^3$ [S1]. Note: $\mathbf{r}$ is not necessarily normalized; its magnitude encodes the rotation angle [S1].
- **Skew-Symmetric Matrix** $[\mathbf{r}]_\times \in \mathbb{R}^{3 \times 3}$: Defined as:
  $$
  [\mathbf{r}]_\times = \begin{pmatrix} 0 & -r_z & r_y \\ r_z & 0 & -r_x \\ -r_y & r_x & 0 \end{pmatrix}
  $$
  where $[\mathbf{a}]_\times \mathbf{b} = \mathbf{a} \times \mathbf{b}$ [S1].

**Steps:**
1. **Predict Parameters:** Pass $\mathbf{x}$ and $t$ through the MLP to obtain $\mathbf{S} = (\mathbf{r}, \mathbf{v}) \in \mathbb{R}^6$ [S1].
2. **Compute Rotation Angle:** Calculate $\theta = \|\mathbf{r}\|$ [S1].
3. **Construct Skew Matrix:** Compute $[\mathbf{r}]_\times$ from $\mathbf{r}$ [S1].
4. **Compute Rotation Matrix:** Use Rodrigues' formula to obtain $\mathbf{R} \in \mathbb{R}^{3 \times 3}$:
   $$
   \mathbf{R} = \mathbf{I} + \frac{\sin \theta}{\theta} [\mathbf{r}]_\times + \frac{1 - \cos \theta}{\theta^2} [\mathbf{r}]_\times^2
   $$
   where $\mathbf{I}$ is the $3 \times 3$ identity matrix [S1].
5. **Compute Translation Component:** Calculate the translation vector $\mathbf{p}$ using $\mathbf{v}$ and $\mathbf{r}$:
   $$
   \mathbf{p} = \mathbf{G}\mathbf{v}
   $$
   where $\mathbf{G} \in \mathbb{R}^{3 \times 3}$ is:
   $$
   \mathbf{G} = \mathbf{I} + \frac{1 - \cos \theta}{\theta^2} [\mathbf{r}]_\times + \frac{\theta - \sin \theta}{\theta^3} [\mathbf{r}]_\times^2
   $$
   [S1].
6. **Form Homogeneous Transform:** Construct the $4 \times 4$ matrix $\mathbf{T} = e^{\hat{\mathbf{S}}}$:
   $$
   \mathbf{T} = \begin{pmatrix} \mathbf{R} & \mathbf{p} \\ \mathbf{0}^T & 1 \end{pmatrix}
   $$
   [S1].
7. **Apply Deformation:** Transform the point $\mathbf{x}$ (treated as a homogeneous vector $[\mathbf{x}, 1]^T$) to get $\mathbf{x}_0$:
   $$
   \mathbf{x}_0 = \mathbf{T} \begin{pmatrix} \mathbf{x} \\ 1 \end{pmatrix} = \mathbf{R}\mathbf{x} + \mathbf{p}
   $$
   [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def skew_symmetric(v):
    """Constructs the skew-symmetric matrix [v]_x."""
    return np.array([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0]
    ])

def se3_deformation(x, t):
    """
    Computes the canonical coordinate x0 for a point x at time t.
    
    Args:
        x: numpy array, shape (3,), spatial coordinates.
        t: float or int, time coordinate.
        
    Returns:
        x0: numpy array, shape (3,), canonical coordinates.
    """
    # Predict screw axis parameters S = (r, v) using an MLP [S1]
    S = mlp_predict(x, t)  # Placeholder for neural network output
    r = S[:3]
    v = S[3:]
    
    # Compute rotation angle theta
    theta = np.linalg.norm(r)
    
    # Handle degenerate case where theta is near zero
    if theta < 1e-8:
        # Identity rotation, zero translation contribution from rotation
        R = np.eye(3)
        p = v  # G becomes identity when theta -> 0
        return R @ x + p

    # Construct skew-symmetric matrix [r]_x
    r_skew = skew_symmetric(r)
    
    # Compute Rotation Matrix R using Rodrigues' formula
    # R = I + (sin(theta)/theta) * [r]_x + ((1 - cos(theta))/theta^2) * [r]_x^2
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    
    term1 = (sin_theta / theta) * r_skew
    term2 = ((1 - cos_theta) / (theta**2)) * (r_skew @ r_skew)
    
    R = np.eye(3) + term1 + term2
    
    # Compute Translation p = Gv
    # G = I + ((1 - cos(theta))/theta^2) * [r]_x + ((theta - sin(theta))/theta^3) * [r]_x^2
    term3 = ((1 - cos_theta) / (theta**2)) * r_skew
    term4 = ((theta - sin_theta) / (theta**3)) * (r_skew @ r_skew)
    
    G = np.eye(3) + term3 + term4
    p = G @ v
    
    # Apply transformation
    x0 = R @ x + p
    
    return x0
```

**Parameters:**
- **Elastic Regularization Weight ($\lambda$):** A value of $\lambda = 0.01$ is recommended for dynamic scenes to improve performance, while $\lambda = 0.001$ is used for quasi-static scenes [S1].
- **Coarse-to-Fine Optimization:** Implemented by windowing the frequency bands of positional encoding [S1].

**Edge Cases and Pitfalls:**
- **Gauge Ambiguity:** The method may suffer from slight misalignments due to gauge ambiguity, affecting PSNR metrics, though LPIPS remains robust [S1].
- **Topological Changes:** The method fails in the presence of topological changes (e.g., objects merging or splitting), as it assumes rigid deformation [S1].
- **Zero Rotation:** When $\theta \approx 0$, division by $\theta$ in Rodrigues' formula and $\mathbf{G}$ causes numerical instability. A guard clause returning identity rotation and direct translation $\mathbf{p}=\mathbf{v}$ is required [G].

## Operating characteristics
- **Time Complexity:** The SE(3) field increases training time by approximately 50% compared to direct addition methods due to the computational overhead of matrix operations and the MLP prediction [S2].
- **Memory Complexity:** Not given in the sources.
- **Rendering Performance:** Decreases rendering FPS by about 20% due to the additional computation required for the rigid transformation [S2].
- **Strengths:** Simplifies optimization for rotational motion by using a single rotation parameter across space, avoiding the need for per-point translation magnitude adjustments [S1].
- **Limitations:** Offers only minor improvements on synthetic datasets like D-NeRF and can diminish quality on complex real-world datasets like NeRF-DS [S2]. Fails with topological changes [S1].
- **When to use:** When the scene exhibits significant rigid rotational motion and optimization stability is a concern [G].
- **When not to use:** For complex real-world scenes with non-rigid deformations or topological changes, or when computational efficiency is critical [S1, S2].

## Background
The SE(3) deformation field was introduced in the context of deformable neural radiance fields, specifically drawing inspiration from Nerfies [S2]. It was proposed to address the limitations of per-point translation fields, which require distinct parameters for each point to encode rotation, by using a screw axis representation that shares a single rotation parameter across space [S1]. The method has been applied to 3D Gaussian Splatting for dynamic scene reconstruction [S2].

## Sources
[S1] Nerfies: Deformable Neural Radiance Fields, https://doi.org/10.1109/iccv48922.2021.00581, fetched 2026-10-26
[S2] Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction, https://doi.org/10.1109/cvpr52733.2024.01922, fetched 2026-10-26
