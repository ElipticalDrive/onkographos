# Anisotropic SPH Kernel

Also called: Anisotropic SPH

## Overview
Anisotropic SPH is a particle-based volume rendering technique that reconstructs fluid surfaces by weighting particle contributions using an ellipsoidal support domain defined by an anisotropy matrix [S1]. It differs from its parent, Isotropic SPH, by replacing the spherical support radius with a directional matrix, allowing the kernel footprint to align with fluid surface geometry and thereby reducing artifacts on free surfaces [S1].

## How it works
**Inputs and Outputs**
*   **Inputs:** Particle positions $\mathbf{x}_i, \mathbf{x}_j$, anisotropy matrices $\mathbf{H}_i, \mathbf{H}_j$, relative position vector $\mathbf{x}_{ij} = \mathbf{x}_i - \mathbf{x}_j$ [S1].
*   **Output:** Symmetric kernel value $\hat{W}(\|\mathbf{H} \cdot \mathbf{x}_{ij}\|)$ [S1].

**Data Structures**
The anisotropy matrix $\mathbf{H}$ is a $3 \times 3$ symmetric matrix [G]. In the isotropic limit, $\mathbf{H} = \frac{1}{h}\mathbf{I}$, where $h$ is the isotropic support radius [S1].

**Formulas and Parameters**
The rendering kernel function is the simplified cubic spline:
$$ \hat{W}(q) = (1 - q^2)^3_+ $$
where $q = \|\mathbf{H} \cdot \mathbf{x}_{ij}\|$ and $[\cdot]_+ = \max(\cdot, 0)$ [S1].

The normalization constant is $C_3 = \frac{64}{64\pi}$ as stated in the source [S1]. The general formulation includes a normalization factor $C_d$ (where $d$ is dimension) and the determinant $|\mathbf{H}|$ [S1]. To ensure symmetry for particles with different anisotropies, the kernel uses the average of the left and right anisotropy matrices [S1]:
$$ \hat{W}(\|\mathbf{H} \cdot \mathbf{x}_{ij}\|) = \frac{1}{2} \left( \hat{W}(\|\mathbf{H}_i \cdot \mathbf{x}_{ij}\|) + \hat{W}(\|\mathbf{H}_j \cdot \mathbf{x}_{ij}\|) \right) $$

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def anisotropic_sph_kernel(xi, xj, Hi, Hj):
    """
    Calculate symmetric anisotropic SPH kernel value.
    
    Args:
        xi: Position vector of particle i (3,)
        xj: Position vector of particle j (3,)
        Hi: 3x3 anisotropy matrix for particle i
        Hj: 3x3 anisotropy matrix for particle j
        
    Returns:
        float: Kernel value
    """
    xij = xi - xj
    
    # Calculate weighted distance for left particle
    q_i = norm(matrix_vector_multiply(Hi, xij))
    
    # Calculate weighted distance for right particle
    q_j = norm(matrix_vector_multiply(Hj, xij))
    
    # Apply rendering kernel function (1 - q^2)^3_+
    w_i = max(1.0 - q_i**2, 0.0)**3
    w_j = max(1.0 - q_j**2, 0.0)**3
    
    # Symmetric average
    return 0.5 * (w_i + w_j)

def matrix_vector_multiply(M, v):
    """Standard matrix-vector multiplication."""
    return [
        M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2],
        M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2],
        M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2]
    ]

def norm(v):
    """Euclidean norm."""
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5
```

**Edge Cases**
*   **Boundary:** If $q \ge 1$, the kernel value is 0 [S1].
*   **Degenerate Matrix:** If $\mathbf{H}$ is singular (determinant 0), the support domain is ill-defined and the normalization factor $1/|\mathbf{H}|$ becomes undefined [S1].

## Subtopics

### [Isotropic SPH](21846-isotropic-sph.md)
Isotropic SPH is a particle-based volume rendering method that reconstructs values at arbitrary locations in a flow field by weighting particle contributions based on distance using a spherically symmetric smoothing kernel. It differs from its sibling, Anisotropic SPH, by using an isotropic support radius $h$ that defines a spherical support domain rather than an ellipsoidal one. Choose this variant when fluid surfaces are not the primary focus or when computational simplicity is prioritized over surface fidelity.

## Operating characteristics
*   **Complexity:** Neighbor search complexity matches isotropic SPH, but queries require ellipsoidal checks or non-cubic bounding cells, increasing overhead [S1].
*   **Strengths:** Better representation of fluid surfaces by adapting the kernel shape to local geometry [S1].
*   **Limitations:** Requires storing and computing anisotropy matrices for each particle, and neighborhood queries are more complex than simple radius checks [S1].
*   **Usage:** Specifically recommended for fluid surface rendering, while isotropic formulations are sufficient for the underlying simulation [S1].

## Background
The anisotropic SPH formulation was introduced by [OVSM98] to handle fluid surfaces [S1]. The symmetric formulation using the average of left and right matrices is attributed to [HK89] [S1]. The rendering kernel $(1-q^2)^3_+$ is cited from [YT13] [S1].

## Sources
[S1] Multi‐Level Memory Structures for Simulating and Rendering Smoothed Particle Hydrodynamics, https://doi.org/10.1111/cgf.14090, fetched 2026-10-28
