# 3D Gaussian Primitive Definition

Also called: 3D Gaussian Primitive, 3D Gaussian Splatting (3DGS) Primitive Definition, 3D Gaussian splat, Gaussian3D

## Overview
A 3D Gaussian primitive is defined by a mean position $\mu$, a quaternion $q$ for orientation, a scale vector $s$, an opacity scalar $\alpha$, and a color value $c$ [S1, unofficial]. It builds on [3D Gaussian Data Layout](2242-3d-gaussian-data-layout.md) for memory organization [G].

## How it works
**Data Structures:**
The primitive is stored as a `Gaussian3D` object with the following fields [S1, unofficial]:
- `mean`: `np.ndarray` of shape `(3,)`, representing the world-space center $\mu \in \mathbb{R}^3$ [S1, unofficial].
- `quaternion`: `np.ndarray` of shape `(4,)`, representing the orientation as a unit quaternion $q = [w, x, y, z]$ [S1, unofficial].
- `scale`: `np.ndarray` of shape `(3,)`, representing per-axis scales $s = [s_x, s_y, s_z]$ where $s_i > 0$ [S1, unofficial].
- `opacity`: `float`, representing the scalar opacity $\alpha \in (0, 1)$, default $0.8$ [S1, unofficial].
- `color`: `np.ndarray` of shape `(3,)`, representing the RGB color $c \in [0, 1]^3$, default $[0.5, 0.5, 0.5]$ [S1, unofficial]. For degree-0 spherical harmonics, this is a constant color value [S1, unofficial].

**Covariance Computation:**
The spatial extent is defined by the 3D covariance matrix $\Sigma$, computed from the rotation matrix $R$ (derived from $q$) and the scale matrix $S$ [S1, unofficial]:
$$ \Sigma = R S S^T R^T $$
where $S = \text{diag}(s)$ [S1, unofficial].

The rotation matrix $R$ from a unit quaternion $q = [w, x, y, z]$ is [S1, unofficial]:
$$ R = \begin{bmatrix} 1 - 2(y^2 + z^2) & 2(xy - wz) & 2(xz + wy) \\ 2(xy + wz) & 1 - 2(x^2 + z^2) & 2(yz - wx) \\ 2(xz - wy) & 2(yz + wx) & 1 - 2(x^2 + y^2) \end{bmatrix} $$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class Gaussian3D:
    def __init__(self, mean: np.ndarray, quaternion: np.ndarray, 
                 scale: np.ndarray, opacity: float, color: np.ndarray):
        """
        Initialize a 3D Gaussian primitive.
        
        Args:
            mean: World-space center, shape (3,).
            quaternion: Unit quaternion [w, x, y, z], shape (4,).
            scale: Per-axis scale, shape (3,), must be positive.
            opacity: Scalar opacity alpha in (0, 1).
            color: RGB color, shape (3,), values in [0, 1].
        """
        self.mean = mean
        self.quaternion = quaternion
        self.scale = scale
        self.opacity = opacity
        self.color = color

    def get_covariance(self) -> np.ndarray:
        """
        Compute the 3D covariance matrix Sigma = R S S^T R^T.
        
        Returns:
            3x3 covariance matrix.
        """
        w, x, y, z = self.quaternion
        # Construct rotation matrix R from quaternion
        R = np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]
        ])
        
        # Construct scale matrix S
        S = np.diag(self.scale)
        
        # Compute Sigma
        Sigma = R @ S @ S.T @ R.T
        return Sigma

# Example instantiation
def create_gaussian(mean: np.ndarray, quaternion: np.ndarray, 
                    scale: np.ndarray, opacity: float, color: np.ndarray) -> Gaussian3D:
    """
    Create a Gaussian3D instance.
    
    Args:
        mean: Position vector.
        quaternion: Orientation quaternion.
        scale: Scale vector.
        opacity: Opacity scalar.
        color: Color vector.
        
    Returns:
        Gaussian3D instance.
    """
    return Gaussian3D(
        mean=mean,
        quaternion=quaternion,
        scale=scale,
        opacity=opacity,
        color=color
    )
```

**Parameters and Defaults:**
- `opacity`: Default $0.8$, range $(0, 1)$ [S1, unofficial].
- `color`: Default $[0.5, 0.5, 0.5]$, range $[0, 1]$ [S1, unofficial].
- `scale`: Must be positive [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Quaternion Normalization:** The quaternion must be a unit quaternion for the rotation matrix formula to be valid [G]. Ensure $w^2 + x^2 + y^2 + z^2 = 1$ before computing $R$ [G].
- **Scale Positivity:** Scales must be strictly positive to avoid degenerate covariance matrices [G]. Clamp negative scale values to a small positive epsilon (e.g., $10^{-6}$) [G].
- **Precision:** The covariance matrix is symmetric [G]. Use symmetric matrix multiplication or enforce symmetry after computation to avoid numerical drift [G].

## Operating characteristics

## Background
This definition is based on the implementation details from the SOC-shiv repository [S1, unofficial].

## Sources
[S1] CC-Shivansh-Gupta/SOC-shiv, https://github.com/CC-Shivansh-Gupta/SOC-shiv, fetched 2026-11-05 (unofficial)
