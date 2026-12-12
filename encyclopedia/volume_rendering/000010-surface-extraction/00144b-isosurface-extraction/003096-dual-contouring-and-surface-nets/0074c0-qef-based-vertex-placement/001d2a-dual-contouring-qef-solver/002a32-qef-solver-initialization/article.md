# QEF Solver Initialization

Also called: QefSolver.solve

## Overview
QEF Solver Initialization prepares the Quadratic Error Function (QEF) system for numerical solution by computing the centroid (mass point) and assembling the symmetric matrix $A^T A$ and vector $A^T b$ [S1, unofficial]. It serves as the bridge between raw plane constraint accumulation and the linear algebra solver [S1, unofficial]. Unlike [Brute-Force QEF Solver](4403-brute-force-qef-solver.md) which may handle assembly differently, or [QEF Numerical Solvers](5027-qef-numerical-solvers.md) which focus on extracting $x$, this step constructs the specific linear system $(A^T A)x = A^T b$ [S1, unofficial].

## How it works
**Inputs:** A collection of plane constraints, where each constraint consists of a point $p_i = (x_i, y_i, z_i)$ and a normalized normal vector $n_i = (n_{ix}, n_{iy}, n_{iz})$ [S1, unofficial].
**Outputs:** The mass point (centroid), the symmetric $3 \times 3$ matrix $A^T A$, and the vector $A^T b$ [S1, unofficial].

**Data Structures:**
The implementation uses a `QefData` structure to accumulate values, containing:
- `ata_00`, `ata_01`, `ata_02`, `ata_11`, `ata_12`, `ata_22`: Accumulators for the upper triangle of the symmetric matrix $A^T A$ [S1, unofficial].
- `atb_x`, `atb_y`, `atb_z`: Accumulators for the vector $A^T b$ [S1, unofficial].
- `massPoint_x`, `massPoint_y`, `massPoint_z`: Accumulators for the sum of points [S1, unofficial].
- `numPoints`: Integer count of constraints [S1, unofficial].
- `btb`: Scalar accumulator for error calculation (not part of the linear system solution but used for residual evaluation) [S1, unofficial].

**Steps:**
1. **Validation:** If `numPoints` is 0, throw an `ArgumentException` [S1, unofficial].
2. **Centroid Computation:** Compute the mass point (centroid) by dividing the sum of points by the number of points:
   $$ \text{massPoint} = \frac{1}{\text{numPoints}} \sum_{i=1}^{\text{numPoints}} p_i $$
   [S1, unofficial].
3. **System Assembly:** The matrix $A^T A$ and vector $A^T b$ are assembled incrementally as constraints are added via the `add` method, or finalized via `setAta()` and `setAtb()` [S1, unofficial]. The accumulation for a single constraint $(p, n)$ is:
   $$ A^T A \leftarrow A^T A + n n^T $$
   $$ A^T b \leftarrow A^T b + (n \cdot p) n $$
   Specifically, the components are updated as [S1, unofficial]:
   $$ \text{ata}_{00} += n_x^2, \quad \text{ata}_{01} += n_x n_y, \quad \text{ata}_{02} += n_x n_z $$
   $$ \text{ata}_{11} += n_y^2, \quad \text{ata}_{12} += n_y n_z, \quad \text{ata}_{22} += n_z^2 $$
   $$ \text{atb}_x += (n \cdot p) n_x, \quad \text{atb}_y += (n \cdot p) n_y, \quad \text{atb}_z += (n \cdot p) n_z $$
   [S1, unofficial].
4. **Initial Residual:** Compute the initial residual vector for error estimation:
   $$ \text{tmpv} = (A^T A) \cdot \text{massPoint} $$
   [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def initialize_qef_solver(constraints):
    """
    constraints: list of tuples (p, n) where p is Vector3 and n is normalized Vector3
    """
    if len(constraints) == 0:
        raise ArgumentException("No constraints provided")
    
    # Initialize accumulators
    ata = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    atb = [0.0, 0.0, 0.0]
    mass_point_sum = [0.0, 0.0, 0.0]
    num_points = len(constraints)
    
    for p, n in constraints:
        # Ensure n is normalized
        n = normalize(n)
        
        # Accumulate A^T A = sum(n * n^T)
        ata[0][0] += n[0] * n[0]
        ata[0][1] += n[0] * n[1]
        ata[0][2] += n[0] * n[2]
        ata[1][1] += n[1] * n[1]
        ata[1][2] += n[1] * n[2]
        ata[2][2] += n[2] * n[2]
        
        # Accumulate A^T b = sum((n . p) * n)
        dot = n[0]*p[0] + n[1]*p[1] + n[2]*p[2]
        atb[0] += dot * n[0]
        atb[1] += dot * n[1]
        atb[2] += dot * n[2]
        
        # Accumulate mass point sum
        mass_point_sum[0] += p[0]
        mass_point_sum[1] += p[1]
        mass_point_sum[2] += p[2]
        
    # Compute centroid
    mass_point = [mass_point_sum[0] / num_points, 
                  mass_point_sum[1] / num_points, 
                  mass_point_sum[2] / num_points]
                  
    # Compute initial residual for error check
    # tmpv = (A^T A) * mass_point
    tmpv = [0.0, 0.0, 0.0]
    for i in range(3):
        for j in range(3):
            tmpv[i] += ata[i][j] * mass_point[j]
            
    return mass_point, ata, atb, tmpv
```

**Parameters:**
- `svd_tol`: Tolerance for SVD decomposition. Not given in the sources.
- `svd_sweeps`: Number of Givens rotation sweeps. Not given in the sources.
- `pinv_tol`: Tolerance for pseudo-inverse fallback. Not given in the sources.

**Edge Cases:**
- If `numPoints` is 0, the method throws an exception [S1, unofficial].
- Normal vectors must be normalized before accumulation to ensure correct weighting [S1, unofficial].

## Subtopics

### [QEF Numerical Solvers](5027-qef-numerical-solvers.md)
A suite of linear algebra routines for solving the QEF system and evaluating residual error. Choose this when you need to extract the vertex position $x$ from the initialized system.

## Operating characteristics
- **Time Complexity:** Linear in the number of constraints for assembly $O(N)$, where $N$ is the number of plane constraints [S1, unofficial].
- **Memory Complexity:** Constant space for the $3 \times 3$ matrix and $3 \times 1$ vector, regardless of $N$ [S1, unofficial].
- **Strengths:** Efficient incremental assembly; separates data accumulation from numerical solution [S1, unofficial].
- **Limitations:** Requires normalized normals for correctness [S1, unofficial].

## Background
Originated in the implementation of Dual Contouring for surface extraction [S1, unofficial]. The method is part of the `QefSolver` class in the DualContouringCSharp repository [S1, unofficial].

## Sources
[S1] tuckbone/DualContouringCSharp, https://github.com/tuckbone/DualContouringCSharp, fetched 2026-10-26 (unofficial)
