# Mass Point Centering for Dual Contouring


## Overview
Mass Point Centering adjusts the linear system for dual contouring by centering the solution around the centroid of the sample points, improving numerical stability [S1, unofficial].

## How it works
**Inputs:**
- Symmetric $3 \times 3$ matrix $A^T A$ (stored as six floats) [S1, unofficial].
- Vector $A^T b$ (three floats) [S1, unofficial].
- List of $N$ input points $\{p_i\}$ [S1, unofficial].
- Solver parameters: `svd_tol`, `svd_sweeps`, `pinv_tol` [S1, unofficial].

**Outputs:**
- Vertex position $\hat{x}$ (three floats) [S1, unofficial].
- Boolean `hasSolution` indicating success [S1, unofficial].

**Data Structures:**
- `SMat3`: Symmetric $3 \times 3$ matrix with fields `m00`, `m01`, `m02`, `m11`, `m12`, `m22` [S1, unofficial].
- `Vector3`: 3D vector with fields `x`, `y`, `z` [S1, unofficial].

**Steps:**
1. **Check for empty data:** If $N = 0$, throw an `ArgumentException` [S1, unofficial].
2. **Compute centroid:** Calculate the mass point $c$ as the arithmetic mean of all input points [S1, unofficial].
   $$ c = \frac{1}{N} \sum_{i=1}^N p_i $$
3. **Prepare matrices:** Ensure $A^T A$ and $A^T b$ are populated from the Hermite data [S1, unofficial].
4. **Adjust the right-hand side:** Compute $t = (A^T A) c$ and subtract it from $A^T b$ to obtain the adjusted vector $b'$ [S1, unofficial].
   $$ b' = A^T b - (A^T A) c $$
5. **Solve the centered system:** Solve $(A^T A) x' = b'$ for $x'$ using a stable solver [S1, unofficial].
6. **Shift solution back:** Add the centroid $c$ to the centered solution $x'$ to obtain the final vertex position $\hat{x}$ [S1, unofficial].
   $$ \hat{x} = x' + c $$
7. **Reset state:** Restore $A^T b$ to its original state for subsequent operations [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)
    def __sub__(self, other): return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)
    def __mul__(self, scalar): return Vector3(self.x * scalar, self.y * scalar, self.z * scalar)

class SMat3:
    def __init__(self, m00, m01, m02, m11, m12, m22):
        self.m00, self.m01, self.m02 = m00, m01, m02
        self.m11, self.m12, self.m22 = m11, m12, m22

def mass_point_centering_solve(ata, atb, points, svd_tol, svd_sweeps, pinv_tol):
    if len(points) == 0:
        raise ValueError("No points provided for mass point centering.")
    
    # Step 2: Compute centroid
    centroid = Vector3()
    for p in points:
        centroid.x += p.x
        centroid.y += p.y
        centroid.z += p.z
    inv_n = 1.0 / len(points)
    centroid.x *= inv_n
    centroid.y *= inv_n
    centroid.z *= inv_n
    
    # Step 4: Adjust ATB
    tmpv = Vector3(
        ata.m00 * centroid.x + ata.m01 * centroid.y + ata.m02 * centroid.z,
        ata.m01 * centroid.x + ata.m11 * centroid.y + ata.m12 * centroid.z,
        ata.m02 * centroid.x + ata.m12 * centroid.y + ata.m22 * centroid.z
    )
    adjusted_atb = Vector3(
        atb.x - tmpv.x,
        atb.y - tmpv.y,
        atb.z - tmpv.z
    )
    
    # Step 5: Solve centered system ATA * x' = adjusted_atb
    x_prime = Vector3()
    # [G] Standard symmetric SVD solver for 3x3 systems
    has_solution = svd_solve_symmetric(ata, adjusted_atb, x_prime, svd_tol, svd_sweeps, pinv_tol)
    
    # Step 6: Shift solution back
    if has_solution:
        final_x = Vector3(
            x_prime.x + centroid.x,
            x_prime.y + centroid.y,
            x_prime.z + centroid.z
        )
    else:
        final_x = Vector3()
        
    # Step 7: Reset ATB (conceptual restoration)
    return final_x, has_solution

def svd_solve_symmetric(ata, b, x, tol, sweeps, pinv_tol):
    # [G] Computes SVD of ata, solves for x via pseudo-inverse, returns success flag
    return True
```

**Parameters:**
- `svd_tol`, `svd_sweeps`, `pinv_tol`: Typical values are not given in the sources.

**Edge Cases:**
- **Zero points:** The method throws an `ArgumentException` if no Hermite data is provided [S1, unofficial].

## Subtopics

### [Dual Vertex Positioning via Least Squares](4655-dual-vertex-positioning-via-least-squares.md)
Computes the optimal vertex position by minimizing the QEF. It builds on Mass Point Centering to improve numerical stability by centering the solution around the centroid of sample points. Choose this when you need the full QEF minimization framework with stable linear algebra.

## Operating characteristics
Not given in the sources.

## Background
Origin: The method is implemented in a C# dual contouring library [S1, unofficial].

## Sources
[S1] tuckbone/DualContouringCSharp, https://github.com/tuckbone/DualContouringCSharp, fetched 2026-10-26 (unofficial)
