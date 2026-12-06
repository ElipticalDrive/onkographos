# Dual Vertex Positioning via Least Squares

Also called: Least Squares Dual Vertex, Least-squares vertex placement, Quadratic Error Function (QEF) for Dual Contouring

## Overview
Dual Vertex Positioning via Least Squares computes the optimal position $\hat{x}$ for a dual vertex within a grid cell by minimizing the sum of squared distances from the vertex to the intersection planes defined by surface intersection points and their normals [S1][S2, S3, S4, unofficial]. It solves the problem of placing a single vertex that best represents the surface geometry defined by multiple Hermite data points (point-normal pairs) [S4, unofficial]. Unlike simple averaging, which fails to place internal vertices correctly, this method minimizes a Quadratic Error Function (QEF) to find the point that is "least wrong" relative to all constraints [S2, S4, unofficial]. It builds on [Mass Point Centering for Dual Contouring](3939-mass-point-centering-for-dual-contouring.md) to improve numerical stability by centering the solution around the centroid of sample points.

## How it works
**Inputs:**
- A set of $m$ Hermite data points $\{(p_i, n_i)\}_{i=1}^m$, where $p_i \in \mathbb{R}^3$ is an intersection point on the cell boundary and $n_i \in \mathbb{R}^3$ is the surface normal at that point.
- The cell center of mass (mean of intersection points) $p$ [S3, unofficial].

**Outputs:**
- The dual vertex position $\hat{x} \in \mathbb{R}^3$.

**Data Structures:**
The method typically stores the expanded QEF form to optimize memory. Instead of storing the full constraint matrix $A$ ($m \times 3$) and vector $b$ ($m \times 1$), it stores only the symmetric $3 \times 3$ matrix $A^T A$, the column vector $A^T b$ (length 3), and the scalar $b^T b$. This requires exactly 10 floats [S1][S2, S4, unofficial].

**Steps:**

1.  **Construct the QEF:**
    The error function is defined as the sum of squared distances from a candidate point $x$ to the planes defined by $(p_i, n_i)$:
    $$ E[x] = \sum_{i=1}^m (n_i \cdot (x - p_i))^2 $$
    This expands to the quadratic form:
    $$ E[x] = (Ax - b)^T (Ax - b) = x^T A^T A x - 2x^T A^T b + b^T b $$
    where $A$ is an $m \times 3$ matrix with rows $n_i$, and $b$ is an $m \times 1$ vector with entries $b_i = n_i \cdot p_i$ [S1][S2, S3, S4, unofficial].

2.  **Center the Data (Optional but Recommended):**
    To improve numerical stability and ensure the solution closest to the mean is chosen when multiple solutions exist, shift the intersection points so that the mean point $p$ becomes the origin [S2, S3, unofficial].
    - Compute $p = \frac{1}{m} \sum_{i=1}^m p_i$.
    - Define shifted points $p'_i = p_i - p$.
    - Construct $A$ using normals $n_i$.
    - Construct $b$ using $b_i = n_i \cdot p'_i$ [S2, S3, unofficial].

3.  **Compute Normal Equations:**
    Calculate the symmetric $3 \times 3$ matrix $M = A^T A$, the vector $v = A^T b$, and the scalar $s = b^T b$ [S1][S2, S4, unofficial].
    - $M_{jk} = \sum_{i=1}^m n_{i,j} n_{i,k}$
    - $v_j = \sum_{i=1}^m n_{i,j} (n_i \cdot p'_i)$
    - $s = \sum_{i=1}^m (n_i \cdot p'_i)^2$

4.  **Solve for the Minimizer:**
    Solve the linear system $M \hat{x}' = v$ for $\hat{x}'$ [S1][S2, S4, unofficial].
    - If $M$ is non-singular, use Cholesky decomposition or direct inversion.
    - If $M$ is near-singular (e.g., due to coplanar normals or noisy data), compute the Moore-Penrose pseudo-inverse $(A^T A)^+$ using Singular Value Decomposition (SVD) [S1][S3, unofficial].
      - Compute SVD: $\hat{A} = U \Sigma V^T$ (where $\hat{A}$ is derived from $A$ or $A^T A$ depending on implementation detail; typically SVD is applied to $A$ or the system is solved via pseudo-inverse of $A^T A$) [S1].
      - Compute pseudo-inverse: $\hat{A}^+ = V \Sigma^+ U^T$, where $\Sigma^+$ contains reciprocals of non-zero singular values [S1].
      - Calculate $c = (A^T A)^+ (A^T b - A^T A p)$ [S3, unofficial].
      - Set $\hat{x}' = c$ (if using the centering formula from [S3, unofficial]) or simply $\hat{x}' = M^{-1} v$ [S2, S4, unofficial].

5.  **Restore Position:**
    If centering was applied in Step 2, add the mean point back:
    $$ \hat{x} = \hat{x}' + p $$
    [S2, S3, unofficial].

6.  **Boundary Check:**
    If the computed $\hat{x}$ falls outside the spatial bounds of the cell, use the center of mass $p$ directly as the dual vertex position [S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def solve_dual_vertex_qef(intersection_points, normals):
    """
    Computes the dual vertex position by minimizing the Quadratic Error Function.
    
    Args:
        intersection_points: List of m points (p_i) in R^3.
        normals: List of m normals (n_i) in R^3.
        
    Returns:
        x_hat: The optimal vertex position in R^3.
    """
    if not intersection_points:
        return np.array([0.0, 0.0, 0.0])

    # Convert to numpy arrays
    P = np.array(intersection_points)  # Shape (m, 3)
    N = np.array(normals)              # Shape (m, 3)

    # Step 2: Center the data
    p_mean = np.mean(P, axis=0)        # Center of mass p
    P_shifted = P - p_mean             # Shifted points p'_i

    # Step 3: Construct A and b
    # A is m x 3 matrix with rows n_i
    A = N
    # b is m x 1 vector with entries n_i . p'_i
    b = np.sum(N * P_shifted, axis=1)  # Dot product for each row

    # Compute Normal Equations components: A^T A, A^T b, b^T b
    ATA = A.T @ A                      # 3x3 symmetric matrix
    ATb = A.T @ b                      # 3-vector
    bTb = np.dot(b, b)                 # Scalar

    # Step 4: Solve ATA * x' = ATb
    # Use pseudo-inverse to handle near-singular matrices (coplanar normals)
    try:
        # Direct solve if well-conditioned
        x_prime = np.linalg.solve(ATA, ATb)
    except np.linalg.LinAlgError:
        # Fallback to pseudo-inverse via SVD for numerical stability
        ATA_pinv = np.linalg.pinv(ATA)
        x_prime = ATA_pinv @ ATb

    # Step 5: Restore position
    x_hat = x_prime + p_mean

    # Step 6: Boundary Check (Placeholder: specific cell bounds not provided in sources)
    # If x_hat is outside the cell bounds, return p_mean
    # if not is_inside_cell(x_hat, cell_bounds):
    #     return p_mean

    return x_hat
```

**Parameters:**
- $A$: Matrix where each row $i$ is the normal vector $n_i$ [S2, S4, unofficial].
- $b$: Vector where each entry $i$ is $n_i \cdot p_i$ [S2, S4, unofficial].
- Storage: 10 floats for the expanded QEF form ($A^T A$, $A^T b$, $b^T b$) [S2, S4, unofficial].

**Edge Cases and Pitfalls:**
- **Numerical Instability:** In floating-point arithmetic, if intersection points and normals are sampled from a flat area, $b^T b$ can be large (e.g., $10^6$ for a $256^3$ grid), leading to significant error in $E[x]$ evaluation (error $\approx 1$) due to limited precision [S4, unofficial]. Using double precision reduces this error to $10^{-6}$ but doubles memory usage [S4, unofficial].
- **Singular Matrices:** When normals are noisy and coplanar, $A^T A$ becomes approximately singular. Direct minimization may place the vertex far outside the outlining cube. SVD with truncation of trivial singular values handles this [S1].
- **Out-of-Bounds Vertices:** The minimization result $x$ may fall outside the cell. The fallback is to use the center of mass $p$ [S3, unofficial].
- **Gram-Schmidt:** Using Gram-Schmidt to locate the optimal point can result in vertices lying outside the voxel [S2, unofficial].

## Subtopics

### [Dual Vertex Localization via Mass Point Centering](6561-dual-vertex-localization-via-mass-point-centering.md)
Computes vertex position using barycentres of volumetric intersection rather than QEF minimization. Chosen for noisy surface data to ensure the vertex remains within the volumetric boundary.

## Operating characteristics
- **Time Complexity:** Solving the $3 \times 3$ linear system is $O(1)$ per cell. SVD computation is also constant time for fixed small dimensions but has a higher constant factor than direct inversion.
- **Memory Complexity:** $O(1)$ per cell if storing the expanded QEF (10 floats) [S1][S2, S4, unofficial]. Storing full $A$ and $b$ requires $O(m)$ space.
- **Performance:** The method is efficient for space-bound applications compared to double-precision storage [S4, unofficial].
- **Strengths:** Produces watertight, two-manifold meshes; accurate vertex computation; handles Hermite data effectively [S1][S4, unofficial].
- **Limitations:** Numerical instability on flat surfaces with single-precision floats; complexity in implementation compared to simple averaging; SVD is required for robustness against coplanar normals [S1][S2, S4, unofficial].

## Background
The method originates from the Dual Contouring algorithm introduced by Tao Ju et al. [S4, S2, unofficial]. It addresses the limitations of Marching Cubes by allowing internal vertices and preserving sharp features. The QEF minimization approach was formalized in "Dual Contouring" (Ju et al., 2002) [S4, S2, unofficial]. Subsequent work has explored variations such as using SVD for robustness [S1] and mass point centering for stability [S3, S2, unofficial]. It is widely used in isosurface extraction from volumetric data, particularly in medical imaging and scientific visualization where manifold meshes are required [S1].

## Sources
[S1] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S2] Dual Contouring and Quadratic Error Function, https://stackoverflow.com/questions/16734792/dual-contouring-and-quadratic-error-function, fetched 2026-10-27 (unofficial)
[S3] EXTRAÇÃO DE ISOSUPERFÍCIES DE DOMOS DE SAL EM VOLUMES BINÁRIOS MASSIVOS, https://doi.org/10.17771/pucrio.acad.51290, fetched 2026-10-26 (unofficial)
[S4] Dual Contouring, https://web.archive.org/web/20060906091758id_/http://www.cs.wustl.edu/%7Etaoju/research/dualContour.pdf, fetched 2026-10-29 (unofficial)
