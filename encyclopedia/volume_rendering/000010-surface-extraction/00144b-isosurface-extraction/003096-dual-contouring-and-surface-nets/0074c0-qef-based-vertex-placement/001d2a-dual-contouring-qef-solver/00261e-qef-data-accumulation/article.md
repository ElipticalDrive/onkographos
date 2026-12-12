# QEF Data Accumulation

Also called: QEF Accumulation, QEF Accumulator, QEF Data Structure, QefData, QefData struct, QefSolver.add

## Overview
QEF Data Accumulation is a data structure and incremental algorithm for aggregating the components of a Quadratic Error Function (QEF) from multiple plane constraints without storing individual points and normals [S2, unofficial]. It solves the problem of efficiently combining hermite data (point-normal pairs) from isosurface intersections into a compact least-squares representation suitable for vertex placement in [Dual Contouring](1424-dual-contouring-qef-solver.md) [S3, unofficial]. It sets itself apart from storing raw constraints by reducing $N$ plane equations to a fixed set of 10 floating-point values and 1 integer, enabling constant-time merging of QEFs from different spatial regions or refinement levels [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A plane constraint defined by an intersection point $p = (p_x, p_y, p_z)$ and a surface normal $n = (n_x, n_y, n_z)$ [S1, unofficial][S2, unofficial].
*   **Output:** An updated QEF accumulator state representing the aggregated least-squares system [S1, unofficial][S2, unofficial].

**Data Structures:**
The accumulator, typically named `QefData`, stores the coefficients of the expanded QEF error function $E[x] = x^T (A^T A) x - 2x^T (A^T b) + b^T b$ [S3, unofficial]. The layout consists of 14 fields [S1, unofficial][S2, unofficial]:
1.  `ata_00`, `ata_01`, `ata_02`, `ata_11`, `ata_12`, `ata_22` (6 `float`): The upper triangular elements of the symmetric $3 \times 3$ matrix $A^T A$ [S1, unofficial][S2, unofficial].
2.  `atb_x`, `atb_y`, `atb_z` (3 `float`): The elements of the $3 \times 1$ vector $A^T b$ [S1, unofficial][S2, unofficial].
3.  `btb` (1 `float`): The scalar $b^T b$ [S1, unofficial][S2, unofficial].
4.  `massPoint_x`, `massPoint_y`, `massPoint_z` (3 `float`): The accumulated sum of the intersection points $\sum p_i$ [S2, unofficial].
5.  `numPoints` (1 `int`): The count of constraints added [S1, unofficial][S2, unofficial].

**Numbered Steps:**
1.  **Initialization:** Set all fields to zero. `numPoints` is 0 [S2, unofficial].
2.  **Add Constraint:** To add a new plane constraint $(p, n)$:
    a.  **Normalize Normal:** Compute $n_{norm} = \frac{n}{\|n\|}$ and extract components $n_x, n_y, n_z$ [S2, unofficial].
    b.  **Compute Dot Product:** Calculate $d = n_x p_x + n_y p_y + n_z p_z$ [S1, unofficial][S2, unofficial].
    c.  **Update $A^T A$:** Accumulate the outer product of the normal into the symmetric matrix:
        *   `ata_00` += $n_x^2$
        *   `ata_01` += $n_x n_y$
        *   `ata_02` += $n_x n_z$
        *   `ata_11` += $n_y^2$
        *   `ata_12` += $n_y n_z$
        *   `ata_22` += $n_z^2$ [S1, unofficial][S2, unofficial].
    d.  **Update $A^T b$:** Accumulate the scaled normal:
        *   `atb_x` += $d \cdot n_x$
        *   `atb_y` += $d \cdot n_y$
        *   `atb_z` += $d \cdot n_z$ [S1, unofficial][S2, unofficial].
    e.  **Update $b^T b$:** Accumulate the squared offset:
        *   `btb` += $d^2$ [S1, unofficial][S2, unofficial].
    f.  **Update Mass Point:** Accumulate the point position:
        *   `massPoint_x` += $p_x$
        *   `massPoint_y` += $p_y$
        *   `massPoint_z` += $p_z$ [S2, unofficial].
    g.  **Increment Count:** `numPoints` += 1 [S2, unofficial].
    h.  **Mark Invalid:** Set `hasSolution = false` to indicate the solver needs re-running [S2, unofficial].
3.  **Merge Accumulators:** To combine two accumulators `lhs` and `rhs`, add corresponding fields element-wise:
    *   `lhs.ata_ij` += `rhs.ata_ij` for all $i,j \in \{0,1,2\}$ where $i \le j$ [S1, unofficial][S2, unofficial][S3, unofficial].
    *   `lhs.atb_k` += `rhs.atb_k` for all $k \in \{x,y,z\}$ [S1, unofficial][S2, unofficial][S3, unofficial].
    *   `lhs.btb` += `rhs.btb` [S1, unofficial][S2, unofficial][S3, unofficial].
    *   `lhs.massPoint_k` += `rhs.massPoint_k` for all $k \in \{x,y,z\}$ [S1, unofficial][S2, unofficial][S3, unofficial].
    *   `lhs.numPoints` += `rhs.numPoints` [S1, unofficial][S2, unofficial][S3, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class QefData:
    # Fields
    ata_00: float
    ata_01: float
    ata_02: float
    ata_11: float
    ata_12: float
    ata_22: float
    atb_x: float
    atb_y: float
    atb_z: float
    btb: float
    massPoint_x: float
    massPoint_y: float
    massPoint_z: float
    numPoints: int

    def __init__(self):
        self.clear()

    def clear(self):
        self.ata_00 = 0.0
        self.ata_01 = 0.0
        self.ata_02 = 0.0
        self.ata_11 = 0.0
        self.ata_12 = 0.0
        self.ata_22 = 0.0
        self.atb_x = 0.0
        self.atb_y = 0.0
        self.atb_z = 0.0
        self.btb = 0.0
        self.massPoint_x = 0.0
        self.massPoint_y = 0.0
        self.massPoint_z = 0.0
        self.numPoints = 0

    def add_constraint(self, px: float, py: float, pz: float, nx: float, ny: float, nz: float):
        """
        Adds a plane constraint defined by point (px, py, pz) and normal (nx, ny, nz).
        """
        # 1. Normalize normal
        length_sq = nx*nx + ny*ny + nz*nz
        if length_sq == 0:
            return # Guard against zero normal [G]
        
        inv_len = 1.0 / (length_sq ** 0.5)
        nx_n = nx * inv_len
        ny_n = ny * inv_len
        nz_n = nz * inv_len
        
        # 2. Compute dot product d = n . p
        dot = nx_n * px + ny_n * py + nz_n * pz
        
        # 3. Update A^T A (upper triangle)
        self.ata_00 += nx_n * nx_n
        self.ata_01 += nx_n * ny_n
        self.ata_02 += nx_n * nz_n
        self.ata_11 += ny_n * ny_n
        self.ata_12 += ny_n * nz_n
        self.ata_22 += nz_n * nz_n
        
        # 4. Update A^T b
        self.atb_x += dot * nx_n
        self.atb_y += dot * ny_n
        self.atb_z += dot * nz_n
        
        # 5. Update b^T b
        self.btb += dot * dot
        
        # 6. Update Mass Point
        self.massPoint_x += px
        self.massPoint_y += py
        self.massPoint_z += pz
        
        # 7. Increment count
        self.numPoints += 1

    def merge(self, rhs: 'QefData'):
        """
        Merges another QefData accumulator into this one.
        """
        self.ata_00 += rhs.ata_00
        self.ata_01 += rhs.ata_01
        self.ata_02 += rhs.ata_02
        self.ata_11 += rhs.ata_11
        self.ata_12 += rhs.ata_12
        self.ata_22 += rhs.ata_22
        self.atb_x += rhs.atb_x
        self.atb_y += rhs.atb_y
        self.atb_z += rhs.atb_z
        self.btb += rhs.btb
        self.massPoint_x += rhs.massPoint_x
        self.massPoint_y += rhs.massPoint_y
        self.massPoint_z += rhs.massPoint_z
        self.numPoints += rhs.numPoints
```

**Parameters:**
*   **Precision:** Single precision (`float`) is standard in implementations [S1, unofficial][S2, unofficial].
*   **Typical Values:** Not given in the sources. [G]

**Edge Cases and Pitfalls:**
*   **Zero Normal:** If the input normal has zero length, normalization fails. A guard is required [G].
*   **Numerical Instability:** The representation $A^T A$ squares the condition number of the original matrix $A$, leading to poor accuracy when evaluating $E[x]$ [S3, unofficial].
*   **Degenerate Input:** If `numPoints` is 0, the QEF is undefined. [G]

## Subtopics

### QEF Normal Equation Representation
This is the standard mathematical formulation used by QEF Data Accumulation.
*   **What it is:** Storing the 10 coefficients of the expanded error function directly.
*   **What sets it apart:** It allows $O(1)$ merging of QEFs by simple addition of coefficients, unlike storing raw points/normals which requires $O(N)$ merging.
*   **When to choose it:** When efficient aggregation of constraints from multiple sources (e.g., different octree nodes or refinement levels) is required.
*   **Link:** QEF Normal Equation Representation
*   **Pitfall:** This representation is numerically unstable because forming $A^T A$ squares the condition number.

## Operating characteristics
*   **Time Complexity:** Adding a constraint is $O(1)$ (constant time, involving a fixed number of multiplications and additions) [S3, unofficial]. Merging two accumulators is $O(1)$ [S3, unofficial].
*   **Memory Complexity:** $O(1)$. The structure always uses 14 fields (13 floats, 1 int), regardless of the number of constraints accumulated [S1, unofficial][S2, unofficial][S3, unofficial].
*   **Measured Performance:** Not given in the sources. [G]
*   **Scaling:** Not given in the sources. [G]
*   **Strengths:** Extremely compact storage; very fast merging; simple implementation [S3, unofficial].
*   **Limitations:** Numerical instability due to squaring the condition number ($A^T A$) [S3, unofficial].
*   **When to use:** Standard dual contouring with moderate precision requirements [G].
*   **When not:** When high numerical stability is required for sharp features or ill-conditioned inputs; consider [Quadric Error Function (QEF) for Sharp Features](1604-quadric-error-function-qef-for-sharp-features.md) or QR-based solvers [G].

## Background
*   **Origin:** The QEF formulation and its matrix representation were introduced in the Dual Contouring paper by Schaefer and Warren [S3, unofficial]. The specific `QefData` struct and accumulation code are from unofficial implementations [S1, unofficial][S2, unofficial].
*   **History:** Dual Contouring was proposed as an improvement over Marching Cubes, allowing for sharp feature preservation [S3, unofficial]. The QEF approach allows for the placement of a single vertex per cube to satisfy multiple edge intersections [S3, unofficial].
*   **Usage:** Widely used in real-time mesh generation, voxel-based modeling, and adaptive mesh refinement [G].

## Sources
[S1] nickgildea/DualContouringSample, https://github.com/nickgildea/DualContouringSample, fetched 2026-10-26 (unofficial)
[S2] tuckbone/DualContouringCSharp, https://github.com/tuckbone/DualContouringCSharp, fetched 2026-10-26 (unofficial)
[S3] PDF Dual Contouring: "The Secret Sauce", https://people.eecs.berkeley.edu/~jrs/meshpapers/SchaeferWarren2.pdf, fetched 2026-10-27 (unofficial)
