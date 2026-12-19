# 3D Gaussian Splitting via Moment Conservation

Also called: new split algorithm for 3D Gaussian splatting

## Overview
This method decomposes a single $d$-dimensional Gaussian primitive into two $d$-dimensional Gaussians to resolve scale and structural inhomogeneities in 3D Gaussian Splatting (3DGS) models [S1, unofficial]. Unlike the original 3DGS approach which duplicates Gaussians with naive scaling and random translation, this method uses a closed-form solution based on moment conservation to ensure the resulting models are more uniform and surface-bounded [S1, unofficial]. It addresses the problems of blurred boundaries caused by scale inhomogeneity and needle-like artifacts caused by structural inhomogeneity [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input:** A single 3D Gaussian primitive $G$ defined by position $\mu$, opacity $\alpha$, covariance $\Sigma$, and spherical harmonic coefficients $\mathbf{c}$ [S1, unofficial].
*   **Output:** Two new 3D Gaussian primitives $G_1$ and $G_2$ with parameters $(\mu_1, \alpha_1, \Sigma_1)$ and $(\mu_2, \alpha_2, \Sigma_2)$ [S1, unofficial].

**Data Structures**
The Gaussian is represented using the standard 3DGS parameters:
*   Position $\mu \in \mathbb{R}^3$ [S1, unofficial].
*   Opacity $\alpha \in [0, 1]$ (excluding the PDF normalization coefficient) [S1, unofficial].
*   Covariance $\Sigma \in \mathbb{R}^{3 \times 3}$, decomposed into rotation $R$ (stored as quaternion $q$) and scale $S$ (diagonal matrix) [S1, unofficial].
*   Color coefficients $\mathbf{c}$ (Spherical Harmonics) [S1, unofficial].

**Mathematical Foundation**
The opacity at a point $\mathbf{x}$ for Gaussian $k$ is defined as [S1, unofficial]:
$$ \alpha(\mathbf{x}) = \alpha_k \text{pdf}_k(\mathbf{x}) $$
where $\text{pdf}_k$ is the probability density function:
$$ \text{pdf}_k(\mathbf{x}) = \frac{1}{(2\pi)^{3/2}|\Sigma_k|} \exp\left(-\frac{1}{2}(\mathbf{x} - \mu_k)^T \Sigma_k^{-1} (\mathbf{x} - \mu_k)\right) $$
The covariance matrix $\Sigma$ is decomposed via eigenvalue decomposition as [S1, unofficial]:
$$ \Sigma = R\Lambda R^T $$
where $\Lambda$ is a diagonal matrix of principal component squared scales, and columns of $R$ are mutually perpendicular unit vectors representing principal component directions [S1, unofficial]. $R$ is stored as a normalized quaternion $q$ [S1, unofficial].

**Conservation Constraints**
The splitting problem is modeled via a set of integral tensor equations derived from conserving the zero-, first-, and second-moments of the original Gaussian [S1, unofficial]:
1.  **Zero-moment conservation:** The sum of the opacities of the two resulting Gaussians must equal the opacity of the original Gaussian:
    $$ \alpha_1 + \alpha_2 = \alpha $$
2.  **First-moment conservation:** The weighted sum of the positions must equal the original position:
    $$ \alpha_1 \mu_1 + \alpha_2 \mu_2 = \alpha \mu $$
3.  **Second-moment conservation:** The weighted sum of the second moments (covariance plus outer product of means) must equal the second moment of the original Gaussian:
    $$ \alpha_1 (\Sigma_1 + \mu_1 \mu_1^T) + \alpha_2 (\Sigma_2 + \mu_2 \mu_2^T) = \alpha (\Sigma + \mu \mu^T) $$

**Algorithm Steps**
1.  Compute the eigenvalue decomposition of the input covariance $\Sigma = R\Lambda R^T$ to obtain principal directions and squared scales [S1, unofficial].
2.  Determine the split axis based on the principal directions to address scale or structural inhomogeneity [S1, unofficial].
3.  Solve the conservation equations for $\alpha_1, \alpha_2, \mu_1, \mu_2, \Sigma_1, \Sigma_2$ using the provided closed-form solution [S1, unofficial]. The exact algebraic derivation is not detailed in the provided source text [S1, unofficial].
4.  Reconstruct the rotation and scale parameters for the two new Gaussians from their resulting covariances [S1, unofficial].
5.  Normalize the resulting quaternions to ensure valid unit quaternions [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np
from dataclasses import dataclass

@dataclass
class Gaussian:
    mu: np.ndarray  # (3,)
    alpha: float
    q: np.ndarray   # (4,) quaternion
    s: np.ndarray   # (3,) scales
    c: np.ndarray   # SH coefficients

def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a unit quaternion to a 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ])

def split_gaussian_via_moments(g: Gaussian) -> tuple:
    # 1. Decompose covariance to find principal directions
    R = quaternion_to_rotation_matrix(g.q)
    Lambda = np.diag(g.s ** 2)
    Sigma = R @ Lambda @ R.T

    eigenvalues, eigenvectors = np.linalg.eigh(Sigma)

    # 2. Determine split axis (e.g., largest scale for scale inhomogeneity)
    largest_eig_idx = np.argmax(eigenvalues)
    split_axis = eigenvectors[:, largest_eig_idx]

    # 3. Solve conservation equations for new parameters
    # The source states a concise closed-form solution exists but does not provide the algebra [S1, unofficial].
    # [G] Implement the closed-form solver here to compute alpha1, alpha2, mu1, mu2, Sigma1, Sigma2.
    # Equations to satisfy:
    # alpha1 + alpha2 = g.alpha
    # alpha1*mu1 + alpha2*mu2 = g.alpha*g.mu
    # alpha1*(Sigma1 + mu1*mu1^T) + alpha2*(Sigma2 + mu2*mu2^T) = g.alpha*(Sigma + g.mu*g.mu^T)
    alpha1, alpha2, mu1, mu2, Sigma1, Sigma2 = 0.0, 0.0, np.zeros(3), np.zeros(3), np.zeros((3,3)), np.zeros((3,3))

    # 4. Reconstruct rotation and scale for new Gaussians
    def decompose_covariance(Sigma_mat):
        eig_vals, eig_vecs = np.linalg.eigh(Sigma_mat)
        scales = np.sqrt(np.maximum(eig_vals, 1e-8))
        R_mat = eig_vecs
        w = np.sqrt(1 + R_mat[0,0] + R_mat[1,1] + R_mat[2,2]) / 2
        x = (R_mat[2,1] - R_mat[1,2]) / (4 * w)
        y = (R_mat[0,2] - R_mat[2,0]) / (4 * w)
        z = (R_mat[1,0] - R_mat[0,1]) / (4 * w)
        return np.array([w, x, y, z]), scales

    q1, s1 = decompose_covariance(Sigma1)
    q2, s2 = decompose_covariance(Sigma2)

    # 5. Normalize quaternions
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    g1 = Gaussian(mu=mu1, alpha=alpha1, q=q1, s=s1, c=g.c)
    g2 = Gaussian(mu=mu2, alpha=alpha2, q=q2, s=s2, c=g.c)
    return g1, g2
```

**Parameters**
*   Opacity $\alpha$: Represents the part of the opacity except for the Gaussian distribution normalization coefficient [S1, unofficial].
*   Rotation $R$: Stored as a quaternion $q$, which must be normalized to obtain a valid unit quaternion [S1, unofficial].

**Edge Cases and Pitfalls**
*   **Scale Inhomogeneity:** If not resolved, some Gaussians have much greater values in every principal component of covariance than others, causing huge bulges during editing and huge voids during point cloud extraction [S1, unofficial].
*   **Structural Inhomogeneity:** If not resolved, some Gaussians have much greater values in some principal components than others, causing needle-like objects near the surface [S1, unofficial].
*   **Quaternion Normalization:** The quaternion $q$ must be normalized to ensure a valid rotation matrix [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** The algorithm has a concise and efficient closed-form solution, making it readily applicable to any 3D Gaussian model without further training [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Produces more uniform and surface-bounded 3D Gaussian splatting models, suitable for explicit editing, point cloud extraction, and physical simulation [S1, unofficial]. It eliminates the need for further training after splitting [S1, unofficial].
*   **Limitations:** The exact closed-form solution details are not provided in the source, which may hinder implementation without additional derivation or reference to the full paper [S1, unofficial].
*   **When to use:** When the 3DGS model exhibits scale or structural inhomogeneity, leading to blurred boundaries or needle-like artifacts, and when explicit editing or point cloud extraction is required [S1, unofficial].
*   **When not to use:** When the model is already uniform and surface-bounded, or when further training is acceptable to refine the model [S1, unofficial].

## Background
*   **Origin:** Proposed by Qiyuan Feng, Gengchen Cao, Haoxiang Chen, Tai-Jiang Mu from Tsinghua University, and Ralph R. Martin from Cardiff University [S1, unofficial].
*   **Paper:** "A New Split Algorithm for 3D Gaussian Splatting" [S1, unofficial].
*   **History:** The method addresses limitations in the original 3D Gaussian Splatting method, which uses naive scaling and random translation for densification, leading to non-uniform models [S1, unofficial].
*   **Applications:** Gaussian-based explicit editing, physical simulation, 3D geometry generation, and point cloud extraction [S1, unofficial].

## Sources
[S1] A New Split Algorithm for 3D Gaussian Splatting, https://arxiv.org/abs/2403.09143v1, fetched 2026-10-26 (unofficial)
