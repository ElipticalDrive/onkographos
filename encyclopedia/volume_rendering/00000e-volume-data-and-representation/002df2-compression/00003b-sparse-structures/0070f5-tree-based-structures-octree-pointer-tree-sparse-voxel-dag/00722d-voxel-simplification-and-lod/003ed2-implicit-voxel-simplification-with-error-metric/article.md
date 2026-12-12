# Implicit Voxel Simplification with Error Metric

Also called: Novel error metric simplification, Zero-level set preservation simplification

## Overview
This method simplifies implicit voxel representations by coarsening a grid hierarchy where the surface is defined as the zero level set of a signed distance function [S1, unofficial]. It minimizes the integral squared error between the fine-grid function and the prolongation of the coarse-grid function to balance voxel count and surface approximation error [S1, unofficial]. Unlike sibling methods that generate separate databases or operate on topological skeletons, this approach builds a hierarchy of function values by coarsening voxels where the function is smooth enough according to a novel error metric derived from barycentric interpolation weights [S1, unofficial][24249-implicit-skeletal-simplification.md].

## How it works
**Inputs and Outputs**
*   **Input:** A fine-grid function $F_0$ defined on voxel vertices $V_0$, representing a signed distance field. The data structure is sparse, storing only voxels containing surface data (identified by sign changes in the distance field) [S1, unofficial].
*   **Output:** A coarse-grid function $F_1$ defined on vertices $V_1$ (where $V_0 \subset V_1$) that minimizes the residual energy [S1, unofficial].

**Data Structures**
*   **Voxel Indexing:** Corners are indexed similar to a z-order curve [S1, unofficial]. Corner 0 is the minimum of the grid; indices increase along ascending axes $x, y, z$ [S1, unofficial]. Indices are stored as Morton codes [S1, unofficial].
*   **Integral Matrix ($M$):** An $8 \times 8$ symmetric matrix precomputed for a unit cube, representing $\int_V B^T B dV$ [S1, unofficial]. Entries include $\frac{1}{27}, \frac{1}{54}, \frac{1}{108}, \frac{1}{216}$ [S1, unofficial].

**Steps**
1.  **Define Interpolation:** For a point $p$ within a voxel, define barycentric weights $B(p)$ using first-order Bernstein polynomials:
    $$B(p) = \sum_{z=0}^1 \sum_{y=0}^1 \sum_{x=0}^1 b_{x,1}(p_x)b_{y,1}(p_y)b_{z,1}(p_z)$$
    where $b_{x,1}$ are Bernstein basis polynomials of degree 1 [S1, unofficial].
2.  **Define Error Metric:** The error $E_X$ for a single voxel $X$ between functions $f$ and $g$ (with vertex vectors $F$ and $G$) is:
    $$E_X(f, g) = (F - G)^T M (F - G)$$
    where $M = \int_V B^T B dV$ [S1, unofficial].
3.  **Formulate Global Energy:** The total residual energy $E$ is the sum of voxel errors [S1, unofficial]. Using the prolongation operator $P$ (mapping $V_1 \to V_0$), the energy comparing coarse $F_1$ to fine $F_0$ is:
    $$E = (P F_1 - F_0)^T M (P F_1 - F_0)$$
    [S1, unofficial].
4.  **Expand Energy:** Expand the quadratic form:
    $$E = (P F_1)^T M (P F_1) - 2 (P F_1)^T M F_0 + F_0^T M F_0$$
    [S1, unofficial].
5.  **Compute Gradient:** Calculate the gradient with respect to $F_1$:
    $$\nabla_{F_1} E = 2 P^T M P F_1 - 2 P^T M F_0$$
    [S1, unofficial].
6.  **Solve for Coarse Function:** Set the gradient to zero to find the minimum, resulting in the normal equation (a least squares problem):
    $$P^T M P F_1 = P^T M F_0$$
    Solve for $F_1$ [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def solve_coarse_grid(F0, P, M):
    """
    Solves for the coarse function F1 given fine function F0,
    prolongation matrix P, and precomputed integral matrix M.
    
    Args:
        F0: Vector of fine-grid vertex values.
        P: Prolongation matrix mapping coarse vertices to fine vertices.
        M: 8x8 integral matrix for a single voxel (or block-diagonal for multiple voxels).
        
    Returns:
        F1: Vector of coarse-grid vertex values.
    """
    # Compute the right-hand side: P^T * M * F0
    rhs = P.T @ (M @ F0)
    
    # Compute the left-hand side matrix: P^T * M * P
    lhs_matrix = P.T @ (M @ P)
    
    # Solve the linear system: (P^T M P) F1 = P^T M F0
    # Solve Ax=b using standard numerical linear algebra (e.g., LU decomposition or conjugate gradient) [G]
    F1 = np.linalg.solve(lhs_matrix, rhs)
    
    return F1
```

**Parameters and Edge Cases**
*   **Assumptions:** The octree contains only a single continuous mesh. Voxels are stored only if they contain surface data (sign changes in the distance field) [S1, unofficial].
*   **Matrix Values:** The precomputed matrix $M$ entries include $\frac{1}{27}, \frac{1}{54}, \frac{1}{108}, \frac{1}{216}$ [S1, unofficial].
*   **Precision:** The method relies on the consistency of $P$ and $C$ ($C(P) = \text{Identity}$) [S1, unofficial].

## Subtopics

### [Implicit Skeletal Simplification](24249-implicit-skeletal-simplification.md)
A multiresolution technique that generates LODs by removing primitives from a geometric skeleton. It preserves topology and holes by operating on the shape descriptor's skeleton rather than coarsening voxel function values [24249-implicit-skeletal-simplification.md].

## Operating characteristics
*   **Complexity:** Not given in the sources.
*   **Performance:** Not given in the sources.
*   **Strengths:** Provides a balance between voxel count and surface approximation error by minimizing a specific integral error metric [S1, unofficial].
*   **Limitations:** Assumes a single continuous mesh and sparse storage based on sign changes [S1, unofficial].

## Background
The method was introduced in a thesis focusing on adapting Level-of-Detail structures to correlate with surface approximation in voxel-based rendering [S1, unofficial]. It addresses the memory constraints of voxel-based rendering by introducing a simplification algorithm that operates on voxels and approximates the surface implicitly [S1, unofficial].

## Sources
[S1] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
