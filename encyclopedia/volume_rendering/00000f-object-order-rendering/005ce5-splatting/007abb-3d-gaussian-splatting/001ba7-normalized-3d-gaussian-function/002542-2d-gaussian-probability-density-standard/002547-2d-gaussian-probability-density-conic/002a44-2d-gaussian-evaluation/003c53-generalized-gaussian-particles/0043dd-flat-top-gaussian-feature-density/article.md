# Flat-top Gaussian Feature Density

Also called: Flat-top Gaussian, Generalized Gaussian with high degree, Super-gaussian feature density

## Overview
Flat-top Gaussian Feature Density provides a differentiable approximation of feature density for adaptive grid-based scene representations, replacing non-differentiable box functions with a smooth kernel [S1]. It sets itself apart from standard Gaussian approximations by using a high-degree exponent parameter $p$ to create a box-like density profile, which better matches the discrete nature of feature grids while maintaining gradient flow for training [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A set of $M$ grid cells (particles), each defined by a transformation matrix $G_i$ and a flat-top strength parameter $p$ [S1].
*   **Output:** The scalar feature density $\rho(x)$ at an arbitrary 3D coordinate $x$ [S1].

**Data Structures**
*   **Grid Cell $i$:** Contains a $3 \times 3$ transformation matrix $G_{i,0:3,0:3}$ representing the local coordinate transformation (scale, rotation, shear) [S1].
*   **Parameter $p$:** A scalar float controlling the flatness of the Gaussian [S1].

**Formulas**
The method uses a class of Gaussian functions called flat-top Gaussians (or super-Gaussians) as a differentiable approximation for feature density [S1]:
$$g(x, p) = A \exp \left( - \left( \frac{(x - \mu)^{2p}}{2\sigma^2} \right) \right)$$
where:
*   $A$: Normalizing coefficient.
*   $x$: Location.
*   $\mu$: Center of the distribution.
*   $\sigma$: Standard deviation.
*   $p$: Strength of the flat-top.

The total feature density $\rho(x)$ at a point $x$ is the sum of contributions from all $M$ grid cells [S1]:
$$\rho(x) = \sum_{i=0}^{M-1} \left( \det(G_{i,0:3,0:3}) \cdot \exp \left( - \left( \sum_{d=0}^2 (G_i(x)_d)^{2p} \right) \right) \right)$$
where $G_i(x)_d$ is the transformed coordinate for axis $d \in \{0, 1, 2\}$ (x, y, z) [S1]. In this transformed local space, the center is 0 and the standard deviation is 1, so $\mu$ and $\sigma$ are omitted [S1].

**Parameters**
*   **$p$ (Flat-top strength):** Experimentally set to $p = 10$ [S1]. This value is strong enough to approximate the box shape of the feature grid but avoids exploding gradients on the ramps leading to and from the flat-top [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_flat_top_feature_density(x, grid_cells, p=10.0):
    """
    Computes the feature density at point x using flat-top Gaussians.
    
    Args:
        x: 3D vector (x, y, z) coordinate.
        grid_cells: List of grid cell objects. Each object has:
            - transform_matrix: 3x3 matrix G_i.
            - det_G: Precomputed determinant of G_i.
        p: Flat-top strength parameter.
        
    Returns:
        float: Total feature density rho(x).
    """
    total_density = 0.0
    
    for cell in grid_cells:
        # Transform point x into the local coordinate space of the cell
        # G_i(x)_d corresponds to the d-th component of the transformed vector
        local_coords = [0.0, 0.0, 0.0]
        m = cell.transform_matrix
        local_coords[0] = m[0][0]*x[0] + m[0][1]*x[1] + m[0][2]*x[2]
        local_coords[1] = m[1][0]*x[0] + m[1][1]*x[1] + m[1][2]*x[2]
        local_coords[2] = m[2][0]*x[0] + m[2][1]*x[1] + m[2][2]*x[2]
        
        # Calculate the sum of powers for the 3 dimensions
        sum_powers = 0.0
        for d in range(3):
            sum_powers += local_coords[d] ** (2 * p)
            
        # Calculate the exponential term and add to total
        density_contribution = cell.det_G * math.exp(-sum_powers)
        total_density += density_contribution
        
    return total_density
```

**Edge Cases and Pitfalls**
*   **Gradient Stability:** The parameter $p$ must be chosen carefully; $p=10$ is used because it matches the box shape without causing exploding gradients on the ramps to and from the flat-top [S1].
*   **Differentiability:** Standard box functions are non-differentiable at boundaries, whereas the flat-top Gaussian ensures differentiability everywhere, which is critical for learning transformation matrices [S1].
*   **Coordinate System:** The formula assumes the transformed coordinates are centered at 0 with unit standard deviation, which omits $\mu$ and $\sigma$ terms [S1].

## Subtopics

### [Target Feature Density Calculation](11134-target-feature-density-calculation.md)
Defines a dynamic target distribution $\rho^*(x)$ to steer the current feature density $\rho(x)$ during training. It differs from static initialization methods by using logarithmic scaling based on relative error, which allocates grid density efficiently by prioritizing regions with high reconstruction error. Choose it when adaptive grid placement based on training error is required.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Differentiable everywhere, allowing gradient-based optimization of grid transformations and scales [S1]. The box-like shape ($p=10$) closely approximates the discrete feature grid structure [S1].
*   **Limitations:** Requires careful tuning of $p$ to balance approximation quality and gradient stability [S1].
*   **When to use:** When training adaptive grid-based scene representations where differentiable density estimation is required to update grid parameters based on reconstruction error [S1].
*   **When not to use:** Not given in the sources.

## Background
The method originates from the work on Adaptively Placed Multi-Grid Scene Representation Networks for Large-Scale Data Visualization [S1]. It was developed to enable learning of transformation matrices in adaptive grids, as without this differentiable approximation, the grid's scales and translations cannot update based on the error of points outside their local domain [S1]. The flat-top Gaussian (or super-Gaussian) is a known class of functions characterized by a flat peak and steep sides, controlled by the exponent $p$ [S1].

## Sources
[S1] Adaptively Placed Multi-Grid Scene Representation Networks for Large-Scale Data Visualization, https://doi.org/10.1109/tvcg.2023.3327194, fetched 2026-10-26
