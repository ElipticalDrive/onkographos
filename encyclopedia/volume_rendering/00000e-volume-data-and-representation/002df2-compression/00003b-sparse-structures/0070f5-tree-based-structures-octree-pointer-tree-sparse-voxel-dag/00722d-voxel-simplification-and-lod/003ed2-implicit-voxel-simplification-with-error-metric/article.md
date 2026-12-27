# Implicit Voxel Simplification with Error Metric

Also called: Novel error metric simplification, Zero-level set preservation simplification

## Overview
This method simplifies implicit volumetric representations by coarsening a voxel grid hierarchy to minimize the geometric error of the zero-level set surface [S1, unofficial]. It defines a continuous error metric based on the integral of the squared difference between interpolated fine and coarse functions, rather than discrete point-wise or bounding-box errors [S1, unofficial].

## How it works
**Inputs:** A fine-grid signed distance field $F_0$ defined on voxel vertices $V_0$ [S1, unofficial].
**Outputs:** A coarsened signed distance field $F_1$ on grid $V_1$ such that $V_0 \subset V_1$ and every coarse voxel contains exactly 8 fine voxels [S1, unofficial].

**Data Structures:**
*   **Voxel Vertices:** Indexed using Morton codes (z-order curve). Corner 0 is the minimum coordinate; indices increase along ascending x, y, z axes [S1, unofficial].
*   **Integral Matrix ($M$):** An $8 \times 8$ symmetric matrix precomputed for a unit cube, representing $\int_V B^T B dV$ [S1, unofficial].
*   **Prolongation Operator ($P$):** Maps coarse vertex values to fine vertex values. For a single coarse voxel, $P$ expands the 1 coarse value to the 8 corresponding fine corners [S1, unofficial].

**Precomputed Constants:**
The matrix $M$ contains the following values (symmetric):
$$
M = \begin{pmatrix}
\frac{1}{27} & \frac{1}{54} & \frac{1}{54} & \frac{1}{108} & \frac{1}{54} & \frac{1}{108} & \frac{1}{108} & \frac{1}{216} \\
\frac{1}{54} & \frac{1}{27} & \frac{1}{108} & \frac{1}{54} & \frac{1}{108} & \frac{1}{54} & \frac{1}{216} & \frac{1}{108} \\
\frac{1}{54} & \frac{1}{108} & \frac{1}{27} & \frac{1}{54} & \frac{1}{108} & \frac{1}{216} & \frac{1}{54} & \frac{1}{108} \\
\frac{1}{108} & \frac{1}{54} & \frac{1}{54} & \frac{1}{27} & \frac{1}{54} & \frac{1}{108} & \frac{1}{108} & \frac{1}{216} \\
\frac{1}{54} & \frac{1}{108} & \frac{1}{108} & \frac{1}{54} & \frac{1}{27} & \frac{1}{54} & \frac{1}{108} & \frac{1}{216} \\
\frac{1}{108} & \frac{1}{54} & \frac{1}{216} & \frac{1}{108} & \frac{1}{54} & \frac{1}{27} & \frac{1}{54} & \frac{1}{108} \\
\frac{1}{108} & \frac{1}{216} & \frac{1}{54} & \frac{1}{108} & \frac{1}{108} & \frac{1}{54} & \frac{1}{27} & \frac{1}{108} \\
\frac{1}{216} & \frac{1}{108} & \frac{1}{108} & \frac{1}{216} & \frac{1}{216} & \frac{1}{108} & \frac{1}{108} & \frac{1}{108}
\end{pmatrix}
$$

**Algorithm Steps:**
1.  Identify surface voxels by detecting sign changes in the stored distance field, assuming the surface is the zero level set $\phi(x)=0$ [S1, unofficial].
2.  Define barycentric weights $B(p)$ as a combination of first-order Bernstein polynomials for continuous interpolation [S1, unofficial].
3.  Formulate the residual energy $E = \sum_X E_X = (P F_1 - F_0)^T M (P F_1 - F_0)$ [S1, unofficial].
4.  Compute the gradient $\nabla_{F_1} E = 2P^T M P F_1 - 2P^T M F_0$ and set it to zero [S1, unofficial].
5.  Solve the resulting least-squares system $P^T M P F_1 = P^T M F_0$ for the coarse function $F_1$ [S1, unofficial].
6.  Coarsen voxels where the function is smooth enough according to the computed error metric [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_integral_matrix():
    # Returns the 8x8 symmetric matrix M for a unit cube
    return [
        [1/27, 1/54, 1/54, 1/108, 1/54, 1/108, 1/108, 1/216],
        [1/54, 1/27, 1/108, 1/54, 1/108, 1/54, 1/216, 1/108],
        [1/54, 1/108, 1/27, 1/54, 1/108, 1/216, 1/54, 1/108],
        [1/108, 1/54, 1/54, 1/27, 1/54, 1/108, 1/108, 1/216],
        [1/54, 1/108, 1/108, 1/54, 1/27, 1/54, 1/108, 1/216],
        [1/108, 1/54, 1/216, 1/108, 1/54, 1/27, 1/54, 1/108],
        [1/108, 1/216, 1/54, 1/108, 1/108, 1/54, 1/27, 1/108],
        [1/216, 1/108, 1/108, 1/216, 1/216, 1/108, 1/108, 1/108]
    ]

def mat_vec_mul(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]

def solve_1x1_system(a, b):
    return b / a

def simplify_voxels(fine_values_per_voxel, coarse_to_fine_map):
    M = compute_integral_matrix()
    coarse_values = {}
    for coarse_idx, fine_indices in coarse_to_fine_map.items():
        fine_vals = [fine_values_per_voxel[i] for i in fine_indices]
        # P_local is an 8x1 column vector of ones
        P_local = [[1.0] for _ in range(8)]
        # Compute A = P^T * M * P (1x1 matrix)
        MP = mat_vec_mul(M, [1.0] * 8)
        A = sum(P_local[i][0] * MP[i] for i in range(8))
        # Compute b = P^T * M * F0 (scalar)
        MF0 = mat_vec_mul(M, fine_vals)
        b = sum(P_local[i][0] * MF0[i] for i in range(8))
        coarse_values[coarse_idx] = solve_1x1_system(A, b)
    return coarse_values
```

**Edge Cases and Pitfalls:**
*   **Single Mesh Assumption:** The method assumes the octree contains only a single continuous mesh [S1, unofficial].
*   **Boundary Conditions:** Voxels at the domain boundary require explicit handling for the prolongation operator [G].
*   **Precision:** The integral matrix contains small fractions (e.g., $1/216$); floating-point precision may accumulate in large scenes [G].

## Subtopics

### [Implicit Skeletal Simplification](24249-implicit-skeletal-simplification.md)
Implicit Skeletal Simplification is a multiresolution modeling technique that generates a hierarchy of Level of Detail (LOD) representations for implicit volumetric objects by iteratively removing primitives from a geometric skeleton. Unlike methods that generate separate databases for each LOD, this approach stores all levels in a single unified structure, allowing on-demand reconstruction of any simplification degree. It distinguishes itself from sibling methods like [Implicit Voxel Simplification with Error Metric](9838-implicit-voxel-simplification-with-error-metric.md) by operating directly on the topological skeleton of the shape descriptor rather than coarsening voxel function values, thereby preserving the initial topology and holes of the model.

## Operating characteristics
Time and memory complexity are not given in the sources [S1, unofficial]. The method provides a balance between voxel count and surface approximation error [S1, unofficial]. Strengths include a mathematically rigorous error metric and sparse storage [S1, unofficial]. Limitations include the single continuous mesh assumption and the requirement to solve linear systems [S1, unofficial].

## Background
The method originates from a thesis on level-of-detail independent voxel-based surface approximation [S1, unofficial]. It addresses the memory requirements of voxel-based rendering by introducing a simplification algorithm that operates on voxels and approximates the surface implicitly [S1, unofficial].

## Sources
[S1] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
