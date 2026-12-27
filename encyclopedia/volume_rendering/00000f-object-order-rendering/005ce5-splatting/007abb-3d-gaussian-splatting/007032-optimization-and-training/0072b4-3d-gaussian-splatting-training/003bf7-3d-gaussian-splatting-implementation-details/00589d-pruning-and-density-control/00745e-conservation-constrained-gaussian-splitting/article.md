# Conservation-Constrained Gaussian Splitting

Also called: Closed-form Gaussian Splitting, Gaussian Splitting via Integral Tensor Equations

## Overview
Conservation-Constrained Gaussian Splitting is a method for splitting an inhomogeneous 3D Gaussian into two new Gaussians using a 3D plane while maintaining 3D visual consistency [S1, unofficial]. It solves the problem of artifacts (blurring, needle-like bulges) and unstable loss decline associated with direct copy-based splitting strategies in 3D Gaussian Splatting [S1, unofficial]. Unlike siblings that may rely on heuristic or iterative adjustments, this method provides a closed-form solution derived from Integral Tensor Equations (ITEs) to ensure the zero-, first-, and second-order moments are conserved [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Original Gaussian $G_0$ defined by opacity $\alpha_0 \in [0, 1]$, mean position $\boldsymbol{\mu}_0 \in \mathbb{R}^3$, covariance matrix $\boldsymbol{\Sigma}_0 \in \mathbb{R}^{3 \times 3}$, scale $\mathbf{s}_0 \in \mathbb{R}^3$, and rotation quaternion $\mathbf{q}_0 \in \mathbb{R}^4$; Splitting plane $P(\mathbf{n}, d)$ defined by unit normal $\mathbf{n} \in \mathbb{R}^3$ and distance $d \in \mathbb{R}$ [S1, unofficial].
*   **Output:** Two new Gaussians $G_l = (\alpha_l, \boldsymbol{\mu}_l, \boldsymbol{\Sigma}_l)$ and $G_r = (\alpha_r, \boldsymbol{\mu}_r, \boldsymbol{\Sigma}_r)$ [S1, unofficial].

**Data Structures:**
The method operates on the standard 3DGS primitive representation. $\boldsymbol{\Sigma}_0$ is derived from scale $\mathbf{s}_0$ and rotation $\mathbf{q}_0$ as $\boldsymbol{\Sigma}_0 = \mathbf{R} \mathbf{S} \mathbf{S}^T \mathbf{R}^T$, where $\mathbf{R}$ is the rotation matrix from $\mathbf{q}_0$ and $\mathbf{S}$ is the diagonal scale matrix from $\mathbf{s}_0$ [G].

**Parameters:**
*   $\eta$: Threshold for splitting validity, $\eta = 3 \times \max((\mathbf{R} \cdot \mathbf{n}) \odot \text{Tri}(\mathbf{S}))$ [S1, unofficial].
*   $\epsilon$: Floating-point offset, $\epsilon = 10^{-20}$ [S1, unofficial].

**Steps:**

1.  **Define Half-Spaces:**
    Define the directed distance function $\hat{P}(\mathbf{n}, d)(\mathbf{x}) = \mathbf{n} \cdot \mathbf{x} + d$ [S1, unofficial]. Partition space into left half-space $\mathbb{V}_l = \{ \mathbf{x} | \hat{P}(\mathbf{n}, d)(\mathbf{x}) < 0 \}$ and right half-space $\mathbb{V}_r = \{ \mathbf{x} | \hat{P}(\mathbf{n}, d)(\mathbf{x}) \ge 0 \}$ [S1, unofficial].

2.  **Calculate Intermediate Variables:**
    Compute the projected covariance vector $\mathbf{L}_0$, the projected standard deviation $\tau$, and the signed distance of the mean from the plane $d_0$ [S1, unofficial]:
    $$ \mathbf{L}_0 = \boldsymbol{\Sigma}_0 \mathbf{n} $$
    $$ \tau = \sqrt{\mathbf{n}^T \boldsymbol{\Sigma}_0 \mathbf{n}} $$
    $$ d_0 = \hat{P}(\mathbf{n}, d)(\boldsymbol{\mu}_0) = \mathbf{n} \cdot \boldsymbol{\mu}_0 + d $$

3.  **Check Splitting Validity:**
    If $|d_0| \ge \eta$, the plane is too far from the Gaussian [S1, unofficial]. Leave the original Gaussian unchanged and return [S1, unofficial].

4.  **Calculate Spatial Weights and Amplitude:**
    Compute $C_l, C_r$ (spatial weights) and $D$ (update amplitude) using the error function $\text{erf}$ and exponential function, adding offset $\epsilon$ to prevent division by zero [S1, unofficial]:
    $$ C_l = \frac{1}{2} \left( 1 - \text{erf}\left(\frac{d_0}{\sqrt{2}\tau}\right) + \epsilon \right) $$
    $$ C_r = \frac{1}{2} \left( 1 + \text{erf}\left(\frac{d_0}{\sqrt{2}\tau}\right) + \epsilon \right) $$
    $$ D = \frac{1}{\sqrt{2\pi}} \left( \exp\left(-\frac{d_0^2}{2\tau^2}\right) + \epsilon \right) $$

5.  **Compute New Opacities:**
    $$ \alpha_l = \alpha_0 C_l $$
    $$ \alpha_r = \alpha_0 C_r $$

6.  **Compute New Means:**
    $$ \boldsymbol{\mu}_l = \boldsymbol{\mu}_0 - \frac{\mathbf{L}_0 D}{\tau C_l} $$
    $$ \boldsymbol{\mu}_r = \boldsymbol{\mu}_0 + \frac{\mathbf{L}_0 D}{\tau C_r} $$

7.  **Compute New Covariances:**
    $$ \boldsymbol{\Sigma}_l = \boldsymbol{\Sigma}_0 + \frac{\mathbf{L}_0 \mathbf{L}_0^T}{\tau^2} \left( \frac{d_0 D}{\tau C_l} - \frac{D^2}{C_l^2} \right) $$
    $$ \boldsymbol{\Sigma}_r = \boldsymbol{\Sigma}_0 - \frac{\mathbf{L}_0 \mathbf{L}_0^T}{\tau^2} \left( \frac{d_0 D}{\tau C_r} + \frac{D^2}{C_r^2} \right) $$

8.  **Ensure Positive Definiteness:**
    Due to floating-point precision, $\boldsymbol{\Sigma}_l$ or $\boldsymbol{\Sigma}_r$ may deviate from being positive definite [S1, unofficial]. Perform eigenvalue decomposition $\boldsymbol{\Sigma} = \mathbf{V} \boldsymbol{\Lambda} \mathbf{V}^T$ [S1, unofficial]. Remove any deviation of negative definite orientation from the eigenvalue matrix $\boldsymbol{\Lambda}$ before reconstructing $\boldsymbol{\Sigma}$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from scipy.special import erf

def conservation_constrained_splitting(gaussian, plane_normal, plane_dist):
    """
    Splits a 3D Gaussian into two using a plane while conserving moments.
    
    Args:
        gaussian: dict with keys 'alpha', 'mu' (3,), 'cov' (3x3), 'scale' (3,), 'quat' (4,)
        plane_normal: unit vector (3,)
        plane_dist: float, distance from origin
        
    Returns:
        list of two dicts with keys 'alpha', 'mu', 'cov', or original if not split
    """
    alpha_0 = gaussian['alpha']
    mu_0 = gaussian['mu']
    Sigma_0 = gaussian['cov']
    scale = gaussian['scale']
    quat = gaussian['quat']

    # 1. Calculate intermediate variables
    L_0 = Sigma_0 @ plane_normal
    tau_sq = plane_normal @ Sigma_0 @ plane_normal
    tau = np.sqrt(tau_sq)
    d_0 = np.dot(plane_normal, mu_0) + plane_dist

    # 2. Check validity threshold
    R = quat_to_rot_matrix(quat)
    eta = 3.0 * np.max((R @ plane_normal) * scale)

    if abs(d_0) >= eta:
        return [gaussian]

    # 3. Calculate weights and amplitude with epsilon offset
    epsilon = 1e-20
    if tau < epsilon:
        tau = epsilon

    arg = d_0 / (np.sqrt(2) * tau)
    C_l = 0.5 * (1.0 - erf(arg) + epsilon)
    C_r = 0.5 * (1.0 + erf(arg) + epsilon)
    D = (1.0 / np.sqrt(2 * np.pi)) * (np.exp(-(d_0**2) / (2 * tau**2)) + epsilon)

    # 4. Compute new opacities
    alpha_l = alpha_0 * C_l
    alpha_r = alpha_0 * C_r

    # 5. Compute new means
    mu_l = mu_0 - (L_0 * D) / (tau * C_l)
    mu_r = mu_0 + (L_0 * D) / (tau * C_r)

    # 6. Compute new covariances
    L_L_T = np.outer(L_0, L_0)
    factor_base = L_L_T / (tau**2)

    update_l = (d_0 * D) / (tau * C_l) - (D**2) / (C_l**2)
    Sigma_l = Sigma_0 + factor_base * update_l

    update_r = (d_0 * D) / (tau * C_r) + (D**2) / (C_r**2)
    Sigma_r = Sigma_0 - factor_base * update_r

    # 7. Ensure positive definiteness
    Sigma_l = ensure_positive_definite(Sigma_l)
    Sigma_r = ensure_positive_definite(Sigma_r)

    return [
        {'alpha': alpha_l, 'mu': mu_l, 'cov': Sigma_l},
        {'alpha': alpha_r, 'mu': mu_r, 'cov': Sigma_r}
    ]

def ensure_positive_definite(Sigma):
    """Clamps negative eigenvalues to remove negative definite orientation [G]."""
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma)
    eigenvalues = np.maximum(eigenvalues, 1e-6)
    return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

def quat_to_rot_matrix(q):
    """Converts a quaternion to a 3x3 rotation matrix [G]."""
    x, y, z, w = q
    return np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x**2 + z**2), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x**2 + y**2)]
    ])
```

**Edge Cases and Pitfalls:**
*   **Plane Distance:** If the splitting plane is too far from the Gaussian center ($|d_0| \ge \eta$), the split produces one near-identical Gaussian and one nearly invisible one [S1, unofficial]. The method leaves the original Gaussian unchanged in this case [S1, unofficial].
*   **Floating Point Accuracy:** Denominators $C_l, C_r, \tau$ can be very small [S1, unofficial]. An offset $\epsilon = 10^{-20}$ is added to $C_l, C_r$, and $D$ calculations to prevent numerical instability [S1, unofficial].
*   **Positive Definiteness:** Floating-point errors may cause resulting covariance matrices to lose positive definiteness [S1, unofficial]. The method removes any deviation of negative definite orientation from the eigenvalue matrix before reconstruction [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Minimizes intersection and maximizes similarity to the original distribution, ensuring visual consistency and stable loss decline during training [S1, unofficial]. Avoids needle-like artifacts [S1, unofficial].
*   **Limitations:** Computationally more expensive than heuristic splitting [S1, unofficial]. Requires careful handling of floating-point precision [S1, unofficial].
*   **When to use:** When training 3D Gaussian Splatting models and densification is required, specifically to avoid the instability of direct copy-based splitting [S1, unofficial].

## Background
Conservation-Constrained Gaussian Splitting was introduced in "A New Split Algorithm for 3D Gaussian Splatting" [S1, unofficial]. It addresses the limitations of the original 3D Gaussian Splatting densification strategy, which used direct copying and led to unstable loss and artifacts [S1, unofficial]. The method is based on the principle of conserving the zero-, first-, and second-order moments of the Gaussian distribution across the splitting plane [S1, unofficial].

## Sources
[S1] A New Split Algorithm for 3D Gaussian Splatting, https://arxiv.org/abs/2403.09143v1, fetched 2026-10-26 (unofficial)
