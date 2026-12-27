# Hexagonal Multisampling Pattern Derivation

Also called: Conical frustum multisampling, Cylindrical multisampling pattern

## Overview
This method constructs a multisampling pattern for a conical frustum by first generating a zero-mean, identity-covariance pattern for a cylinder and then warping it to match the frustum's analytical mean and covariance [S1]. It ensures uniform distribution along the ray and in angles around the ray while minimizing the number of samples for efficiency [S1].

## How it works
**Inputs:**
- $n$: Number of samples (fixed to 6) [S1].
- $\mathbf{c}$: Center of the conical frustum (mean position) [S1].
- $\mathbf{\Sigma}$: Covariance matrix of the conical frustum [S1].

**Outputs:**
- $\mathbf{x}_j \in \mathbb{R}^3$: The $j$-th sample position in world space, for $j = 0, \dots, n-1$ [S1].

**Data Structures:**
- `theta_1`: Array of 6 angles $[0, 2\pi/3, 4\pi/3, \pi, 5\pi/3, \pi/3]$ [S1].
- `cyl_samples`: Array of 6 vectors $\mathbf{y}_j \in \mathbb{R}^3$ representing the canonical cylinder pattern [S1].

**Steps:**

1.  **Construct Canonical Cylinder Pattern:**
    Generate $n=6$ points $\mathbf{y}_j$ in a local coordinate system where the cylinder axis aligns with the z-axis [S1]. The coordinates are defined as:
    $$
    \mathbf{y}_j = \begin{bmatrix} \cos (\theta_j)/\sqrt {3} \\ \sin (\theta_j)/\sqrt {3} \\ \frac {j - (n-1)/2}{\sqrt {n(n^2-1)/12}} \end{bmatrix}
    $$
    where $\theta_j$ are taken from `theta_1` [S1]. This pattern has a mean of $\mathbf{0}$ and a covariance of $I_3$ (identity matrix) [S1].

2.  **Compute Warping Parameters:**
    Determine the affine transformation required to map the canonical cylinder to the target conical frustum [S1]. The target frustum has mean $\mathbf{c}$ and covariance $\mathbf{\Sigma}$ [S1]. The canonical cylinder has mean $\mathbf{0}$ and covariance $I_3$ [S1].

3.  **Warp Samples:**
    Transform each canonical sample $\mathbf{y}_j$ to the world space sample $\mathbf{x}_j$ [S1]. The transformation shifts and scales the coordinates such that they match the means and covariances derived in mip-NeRF [S1]. Specifically, an affine transform $\mathbf{x}_j = \mathbf{c} + \mathbf{T} \mathbf{y}_j$ is applied, where $\mathbf{T}$ is computed via Cholesky decomposition of $\mathbf{\Sigma}$ [G].

4.  **Return Samples:**
    Return the set $\{\mathbf{x}_0, \dots, \mathbf{x}_{n-1}\}$ [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def hexagonal_multisampling_pattern(n=6):
    """
    Generates the canonical hexagonal multisampling pattern for a cylinder.
    Returns the n sample coordinates in local cylinder space.
    """
    # Angles from theta_1
    theta_1 = np.array([0, 2*np.pi/3, 4*np.pi/3, np.pi, 5*np.pi/3, np.pi/3])
    
    samples = []
    for j in range(n):
        # x component
        x = np.cos(theta_1[j]) / np.sqrt(3)
        # y component
        y = np.sin(theta_1[j]) / np.sqrt(3)
        # z component (along the cylinder axis)
        z = (j - (n - 1) / 2) / np.sqrt(n * (n**2 - 1) / 12)
        samples.append([x, y, z])
        
    return np.array(samples)

def warp_to_conical_frustum(cyl_samples, mean, cov):
    """
    Warps canonical cylinder samples to match a conical frustum defined by mean and covariance.
    
    Args:
        cyl_samples: (n, 3) array of canonical cylinder samples.
        mean: (3,) array, center of the frustum.
        cov: (3, 3) array, covariance matrix of the frustum.
        
    Returns:
        (n, 3) array of warped samples in world space.
    """
    # Compute affine transform T such that T @ T.T = cov
    # Using Cholesky decomposition [G]
    T = np.linalg.cholesky(cov)
    
    # Transform samples: x = mean + T @ y
    warped_samples = (cyl_samples @ T.T) + mean
    
    return warped_samples
```

**Parameters:**
- $n=6$: The number of samples. This is the smallest number that allows for a zero-mean, identity-covariance pattern with the specified angular distribution [S1].

**Edge Cases and Pitfalls:**
- No samples are placed exactly along the ray; they are distributed at a distance proportional to the cone radius [S1].
- The full covariance matrices of the samples and the frustum are not necessarily identical, but variance along the ray and total variance perpendicular to the ray are equal [S1]. The mismatch goes to zero as $t \gg \dot{r}$ [S1].
- The pattern relies on specific angular choices ($\theta_1$ or $\theta_2$) to maintain the zero-mean and identity-covariance property for $n=6$ [S1]. Using other angles or $n$ values will break these properties [S1].

## Operating characteristics
- **Time Complexity:** Constant per ray due to fixed $n=6$ [G].
- **Memory Complexity:** Constant per ray to store the samples [G].
- **Strengths:** Efficient (only 6 samples), matches analytical moments of the conical frustum, ensures uniform angular and axial distribution [S1].
- **Limitations:** Does not place samples on the ray axis, which may be suboptimal for some scenes [S1]. The covariance mismatch, though small, exists [S1].

## Background
The method was introduced in the context of Mip-NeRF to improve the accuracy of volume rendering by better approximating the integral over a conical frustum [S1]. The specific hexagonal pattern was derived to satisfy the criteria of uniform distribution and moment matching with the smallest number of points [S1].

## Sources
[S1] Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields, https://doi.org/10.1109/iccv51070.2023.01804, fetched 2026-10-26
