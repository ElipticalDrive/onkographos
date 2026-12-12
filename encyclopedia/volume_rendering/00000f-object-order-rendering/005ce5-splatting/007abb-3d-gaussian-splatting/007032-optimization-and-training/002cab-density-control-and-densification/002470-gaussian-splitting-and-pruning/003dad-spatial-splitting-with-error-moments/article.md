# Spatial Splitting with Error Moments

Also called: Spatial Splitting

## Overview
Spatial Splitting with Error Moments is a deterministic densification technique for 3D Gaussian Splatting that replaces high-error parent Gaussians with two child Gaussians to reduce geometric distortion and accelerate optimization [S1]. Unlike sibling methods such as [Long-Axis Split](23996-long-axis-split.md) which aligns the split plane with the Gaussian's principal axis, this method orients the splitting plane based on the error covariance and first moment, preventing Gaussians from becoming too small too quickly [S1].

## How it works
**Inputs and Outputs:** The method takes a set of 3D Gaussians $\mathcal{G}$, where each Gaussian $g$ is defined by position $\mathbf{x}$, covariance $\mathbf{\Sigma}$, opacity $\alpha$, and color $\mathbf{c}$ [G]. For each Gaussian, the accumulated error statistics are required: the error covariance matrix $\mathbf{S}_g^c$ and the first moment vector $\mathbf{r}_g$ [S1]. A scalar threshold $\tau_{space}$ determines when a Gaussian requires densification [S1]. The output is the updated set of Gaussians $\mathcal{G}'$, where selected parent Gaussians are replaced by two child Gaussians [S1].

**Data Structures:** The error covariance matrix $\mathbf{S}_g^c$ is a $3 \times 3$ symmetric positive definite matrix representing the spatial distribution of reconstruction error for Gaussian $g$ [S1]. The first moment vector $\mathbf{r}_g$ is a 3D vector representing the mean direction or bias of the error for Gaussian $g$ [S1].

**Steps:**
1. **Selection:** Iterate through all Gaussians $g \in \mathcal{G}$ [S1]. If the error metric derived from $\mathbf{S}_g^c$ exceeds $\tau_{space}$, mark $g$ for splitting [S1].
2. **Plane Normal Calculation:** For each marked Gaussian $g$, compute the normal $\mathbf{n}$ of the splitting plane using the inverse of the error covariance matrix and the first moment vector: $\mathbf{n} = \frac{(\mathbf{S}_g^c)^{-1} \mathbf{r}_g}{\left\| (\mathbf{S}_g^c)^{-1} \mathbf{r}_g \right\|}$ [S1].
3. **Child Placement:** Place a splitting plane passing through the center of the parent Gaussian $g$, oriented with normal $\mathbf{n}$ [S1].
4. **Child Generation:** Generate two child Gaussians on either side of the plane [S1]. The method relies on the algorithm from [FCC* 24] to place Gaussians on either side of the plane such that the difference with the original Gaussian is minimal [S1].
5. **Replacement:** Remove the parent Gaussian $g$ from $\mathcal{G}$ and insert the two new child Gaussians [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def spatial_split_with_error_moments(gaussians, tau_space):
    """
    Splits Gaussians with error above tau_space using error moments for plane orientation.
    """
    new_gaussians = []
    for g in gaussians:
        # Compute error metric from S_g^c (e.g., trace or Frobenius norm) [G]
        error_magnitude = np.linalg.norm(g.error_cov)
        if error_magnitude > tau_space:
            # Compute splitting plane normal: n = (S_g^c)^-1 r_g / ||(S_g^c)^-1 r_g||
            S_inv = np.linalg.inv(g.error_cov)
            numerator = S_inv @ g.first_moment
            norm = np.linalg.norm(numerator)
            if norm < 1e-8:
                # Fallback to standard long-axis split if moment is zero/near-zero [G]
                normal = g.covariance / np.linalg.norm(g.covariance)
            else:
                normal = numerator / norm
            # Place children using FCC* 24 algorithm [S1]
            # Note: The exact mathematical derivation for child positions and scales
            # is not provided in the source text [S1].
            child1, child2 = split_gaussian_fcc(g, g.position, normal)
            new_gaussians.append(child1)
            new_gaussians.append(child2)
        else:
            new_gaussians.append(g)
    return new_gaussians

def split_gaussian_fcc(parent, plane_point, plane_normal):
    """
    Places two Gaussians on either side of the plane such that the difference
    with the original Gaussian is minimal [S1].
    The exact optimization is not given in the sources [S1].
    """
    # Deterministic fallback placement along the normal [G]
    offset = plane_normal * 0.1
    child1 = copy_gaussian(parent)
    child1.position = parent.position + offset
    child2 = copy_gaussian(parent)
    child2.position = parent.position - offset
    return child1, child2

def copy_gaussian(g):
    """Returns a shallow copy of the Gaussian object."""
    return type(g)(g.position.copy(), g.covariance.copy(), g.opacity, g.color,
                   g.error_cov.copy(), g.first_moment.copy())
```

**Parameters:** $\tau_{space}$ is the threshold for error magnitude. Typical values are not given in the sources [S1].

**Edge Cases and Pitfalls:** If $\mathbf{r}_g$ is zero or near-zero, the normal calculation becomes unstable, requiring a fallback strategy [G]. If $\mathbf{S}_g^c$ is singular, inversion is not possible, requiring regularization [G]. The inversion of $\mathbf{S}_g^c$ can be numerically sensitive if the error covariance is ill-conditioned [G].

## Subtopics

### [Long-Axis Split](23996-long-axis-split.md)
Long-Axis Split (LAS) is a deterministic densification technique for 3D Gaussian Splatting that replaces a large parent Gaussian with two smaller child Gaussians to reduce geometric distortion and accelerate optimization. Unlike the probabilistic sampling used in standard 3DGS splitting, LAS fixes child positions symmetrically along the parent's longest axis and analytically derives child scales to minimize the geometric difference between the pre-split and post-split states. It is chosen when geometric alignment with the Gaussian's principal direction is preferred over error-driven orientation.

## Operating characteristics
Time and memory complexity are not given in the sources [S1]. Strengths include avoiding Gaussians becoming too small too quickly by using error moments to determine plane orientation, which is more robust than using the Gaussian's longest axis [S1]. Limitations include the requirement to maintain and update error statistics ($\mathbf{S}_g^c$ and $\mathbf{r}_g$) for each Gaussian [S1]. It is used when geometric distortion is a concern and the error distribution is anisotropic, making the longest axis a poor choice for splitting [S1]. It is not used when computational resources are limited and maintaining error statistics is prohibitive [G].

## Background
Spatial Splitting with Error Moments was introduced in the paper "Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion" [S1]. It builds on the splitting algorithm proposed by [FCC* 24] and improves upon previous methods like [FCC* 24] and [DDL* 25b] by using error moments to orient the splitting plane [S1].

## Sources
[S1] Adaptive Spatio‐Temporal 3D Gaussian Splatting for Scenes with Oscillatory Motion, https://doi.org/10.1111/cgf.70410, fetched 2026-10-26
