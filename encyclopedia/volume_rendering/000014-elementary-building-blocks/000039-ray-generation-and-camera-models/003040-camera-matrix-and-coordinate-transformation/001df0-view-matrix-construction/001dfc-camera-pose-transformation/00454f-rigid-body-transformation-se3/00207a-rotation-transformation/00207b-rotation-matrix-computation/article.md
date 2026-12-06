# Rotation Matrix Computation
Also called: Rodrigues' Rotation Formula
## Overview
Computes a $3 \times 3$ rotation matrix from a rotation axis and angle [S1, unofficial]. It provides a direct algebraic mapping from axis-angle parameters to matrix form [S1, unofficial]. Unlike [Rotation Alignment Matrix](2699-rotation-alignment-matrix.md), which derives rotation from two vectors, this method requires an explicit axis-angle pair [S1, unofficial].
## How it works
**Inputs:**
- Axis vector $\mathbf{n} = [n_x, n_y, n_z]^T$ [S1, unofficial].
- Rotation angle $\theta$ [S1, unofficial].

**Outputs:**
- Rotation matrix $R \in \mathbb{R}^{3 \times 3}$ [S1, unofficial].

**Data Structures:**
- $R$: A $3 \times 3$ matrix with elements $R_{ij}$ for $i,j \in \{0, 1, 2\}$ [S1, unofficial].

**Steps:**
1. Compute $c = \cos(\theta)$ and $s = \sin(\theta)$ [S1, unofficial].
2. Compute the outer product term $n_i n_j (1 - c)$ for each element [S1, unofficial].
3. Compute the skew-symmetric cross-product term using the Levi-Civita symbol $\epsilon_{ijk}$: $\epsilon_{ijk} n_k s$ [S1, unofficial].
4. Compute the identity term $\delta_{ij} c$ [S1, unofficial].
5. Sum the terms to get $R_{ij}$ [S1, unofficial].

**Formula:**
$$R_{ij} = n_i n_j (1 - c) + \epsilon_{ijk} n_k s + \delta_{ij} c$$
where:
- $c = \cos(\theta)$
- $s = \sin(\theta)$
- $n$ is the axis vector
- $\epsilon_{ijk}$ is the Levi-Civita symbol ($1$ if $(i,j,k)$ is an even permutation of $(0,1,2)$, $-1$ if odd, $0$ otherwise)
- $\delta_{ij}$ is the Kronecker delta ($1$ if $i=j$, $0$ otherwise) [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def rotation_matrix_computation(axis, angle):
    # Normalize axis [G]
    norm = math.sqrt(axis[0]**2 + axis[1]**2 + axis[2]**2)
    if norm == 0:
        raise ValueError("Axis vector cannot be zero")
    nx, ny, nz = axis[0]/norm, axis[1]/norm, axis[2]/norm
    
    c = math.cos(angle)
    s = math.sin(angle)
    one_minus_c = 1.0 - c
    
    # R_00: i=0, j=0 -> n0^2(1-c) + 0 + c
    r00 = nx*nx*one_minus_c + c
    # R_01: i=0, j=1 -> n0*n1(1-c) + eps_012*n2*s + 0 -> n_x*n_y(1-c) + n_z*s
    r01 = nx*ny*one_minus_c + nz*s
    # R_02: i=0, j=2 -> n0*n2(1-c) + eps_021*n1*s + 0 -> n_x*n_z(1-c) - n_y*s
    r02 = nx*nz*one_minus_c - ny*s
    # R_10: i=1, j=0 -> n1*n0(1-c) + eps_102*n2*s + 0 -> n_y*n_x(1-c) - n_z*s
    r10 = ny*nx*one_minus_c - nz*s
    # R_11: i=1, j=1 -> n1^2(1-c) + 0 + c
    r11 = ny*ny*one_minus_c + c
    # R_12: i=1, j=2 -> n1*n2(1-c) + eps_120*n0*s + 0 -> n_y*n_z(1-c) + n_x*s
    r12 = ny*nz*one_minus_c + nx*s
    # R_20: i=2, j=0 -> n2*n0(1-c) + eps_201*n1*s + 0 -> n_z*n_x(1-c) + n_y*s
    r20 = nz*nx*one_minus_c + ny*s
    # R_21: i=2, j=1 -> n2*n1(1-c) + eps_210*n0*s + 0 -> n_z*n_y(1-c) - n_x*s
    r21 = nz*ny*one_minus_c - nx*s
    # R_22: i=2, j=2 -> n2^2(1-c) + 0 + c
    r22 = nz*nz*one_minus_c + c
    
    return [[r00, r01, r02],
            [r10, r11, r12],
            [r20, r21, r22]]
```

**Edge Cases:**
- Zero axis vector: Raises error or returns identity [G].
- Angle $\theta = 0$: Returns identity matrix [G].
- Precision: For very small angles, $\sin(\theta) \approx \theta$ and $\cos(\theta) \approx 1 - \theta^2/2$ may improve stability [G].
## Subtopics

### [Rotation Alignment Matrix](2699-rotation-alignment-matrix.md)
Computes a $3 \times 3$ rotation matrix $R$ that rotates a source direction $v_1$ to align with a target direction $v_2$ such that $R v_1 = v_2$. It solves the singularity in standard Rodrigues' rotation formula when $v_1 = v_2$ by providing a closed-form expression that remains differentiable in the limit. Unlike [Rotation Matrix Computation](2280-rotation-matrix-computation.md), which requires an explicit axis-angle pair, this method derives the rotation directly from two vectors and avoids normalization of the rotation axis.

### [Combined Rotation Matrix](11630-combined-rotation-matrix.md)
Computes a $3 \times 3$ rotation matrix by composing individual rotations around the X, Y, and Z axes in Z-Y-X order.

## Operating characteristics
Not given in the sources.
## Background
Not given in the sources.
## Sources
[S1] skmhrk1209/Torch-Sphere-Tracer, https://github.com/skmhrk1209/Torch-Sphere-Tracer, fetched 2026-10-26 (unofficial)
