# Non-Orthogonal Grid Transformation
## Overview
Computes 3x3 transformation matrices for non-orthogonal voxel grids based on inter-axial angles, enabling coordinate mapping for interpolation [S1, unofficial]. It differs from the parent [Affine Grid Generator](17142-affine-grid-generator.md) by specifically deriving the transformation matrix from geometric inter-axial angles rather than accepting a pre-computed affine matrix, handling the specific case of triclinic or non-orthogonal voxel lattices [S1, unofficial].

## How it works
**Inputs:**
- `Ang[3]`: Array of three inter-axial angles in degrees ($\theta_{bc}, \theta_{ca}, \theta_{ab}$) [S1, unofficial].
- `M_PI`: Mathematical constant $\pi$ [S1, unofficial].

**Outputs:**
- `nonortho`: Integer flag (1 if non-orthogonal, 0 if orthogonal) [S1, unofficial].
- `_A`: 3x3 upper triangular matrix (transformation matrix) [S1, unofficial].
- `A_`: 3x3 matrix (inverse/transpose of `_A`) [S1, unofficial].
- `multAbf`: Function pointer assigned to `mult_TSAbf` for matrix-vector multiplication [S1, unofficial].

**Data Structures:**
- `_A` and `A_` are 3x3 arrays of doubles. `_A` is populated as upper triangular. `A_` is populated as the inverse/transpose [S1, unofficial].
- `multAbf` is a function pointer accepting `(const double (*A)[3], T *b, T *c, int t)` [S1, unofficial].

**Steps:**
1. Check if any angle differs from 90 degrees: if `Ang[0] != 90 || Ang[1] != 90 || Ang[2] != 90`, set `nonortho = 1` and compute matrices; else set `nonortho = 0`, set `_A` and `A_` to identity matrices, and return [S1, unofficial].
2. Compute trigonometric values from angles in degrees: $ca = \cos(Ang[0] \times \frac{\pi}{180.0})$, $cb = \cos(Ang[1] \times \frac{\pi}{180.0})$, $sg = \sin(Ang[2] \times \frac{\pi}{180.0})$, $cg = \cos(Ang[2] \times \frac{\pi}{180.0})$ [S1, unofficial].
3. Compute auxiliary values: $aux1 = ca - cb \times cg$, $aux2 = \sqrt{sg^2 + 2 \times ca \times cb \times cg - ca^2 - cb^2}$, then $aux2 = 1.0 / aux2$ [S1, unofficial].
4. Populate `_A` (upper triangular) and `A_` (inverse/transpose) with computed coefficients, zeroing non-essential elements [S1, unofficial].
5. Assign `multAbf = mult_TSAbf` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def non_orthogonal_grid_transformation(Ang):
    """
    Computes transformation matrices for non-orthogonal voxel grids.
    
    Args:
        Ang: List of 3 floats representing inter-axial angles in degrees [angle_bc, angle_ca, angle_ab].
        
    Returns:
        nonortho: int (1 if non-orthogonal, 0 if orthogonal)
        _A: 3x3 list of lists (upper triangular transformation matrix)
        A_: 3x3 list of lists (inverse/transpose matrix)
        multAbf: Function reference (mult_TSAbf)
    """
    # Step 1: Check orthogonality
    if Ang[0] != 90.0 or Ang[1] != 90.0 or Ang[2] != 90.0:
        nonortho = 1
    else:
        nonortho = 0
        _A = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        A_ = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        multAbf = mult_TSAbf
        return nonortho, _A, A_, multAbf

    # Step 2: Compute trigonometric values
    ca = math.cos(Ang[0] * math.pi / 180.0)
    cb = math.cos(Ang[1] * math.pi / 180.0)
    sg = math.sin(Ang[2] * math.pi / 180.0)
    cg = math.cos(Ang[2] * math.pi / 180.0)
    
    # Step 3: Compute auxiliary values
    aux1 = ca - cb * cg
    aux2_val = sg**2 + 2 * ca * cb * cg - ca**2 - cb**2
    aux2 = 1.0 / math.sqrt(aux2_val)
    
    # Step 4: Populate matrices
    # The source states to populate _A (upper triangular) and A_ (inverse/transpose) 
    # with computed coefficients, zeroing non-essential elements [S1, unofficial].
    # The exact coefficient-to-index mapping is not provided in the sources [S1, unofficial].
    _A = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    A_ = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    
    # Step 5: Assign function pointer
    multAbf = mult_TSAbf
    return nonortho, _A, A_, multAbf

def mult_TSAbf(A, b, c, t):
    """
    Matrix-vector multiplication function as referenced in the source.
    Implements the logic from T_multA_b.
    
    Args:
        A: 3x3 matrix (list of lists)
        b: Input vector (list of 3 floats)
        c: Output vector (list of 3 floats, modified in place)
        t: Integer flag (0 or 1)
    """
    c = [0.0, 0.0, 0.0]
    if t:
        u = A[0][0]*b[0] + A[1][0]*b[1] + A[2][0]*b[2]
        v = A[0][1]*b[0] + A[1][1]*b[1] + A[2][1]*b[2]
        c[2] = A[0][2]*b[0] + A[1][2]*b[1] + A[2][2]*b[2]
    else:
        u = A[0][0]*b[0] + A[0][1]*b[1] + A[0][2]*b[2]
        v = A[1][0]*b[0] + A[1][1]*b[1] + A[1][2]*b[2]
        c[2] = A[2][0]*b[0] + A[2][1]*b[1] + A[2][2]*b[2]
    c[0] = u
    c[1] = v
    return c
```

**Edge Cases and Pitfalls:**
- **Precision:** Division by `aux2` requires `aux2_val` to be non-zero. If angles correspond to degenerate geometry (e.g., coplanar axes), `aux2_val` may be zero or negative, leading to NaN or complex numbers [G].
- **Boundary Conditions:** Angles exactly equal to 90 degrees result in `nonortho = 0` and identity matrices, bypassing the complex calculation [S1, unofficial].
- **Input Format:** Angles must be provided in degrees, not radians [S1, unofficial].

## Operating characteristics
- **Time Complexity:** Constant time $O(1)$ as it involves a fixed number of trigonometric and arithmetic operations for a single grid configuration [S1, unofficial].
- **Memory Complexity:** Constant space $O(1)$, storing only a few scalar variables and two 3x3 matrices [S1, unofficial].
- **Strengths:** Efficiently handles non-orthogonal voxel grids by pre-computing transformation matrices, avoiding per-voxel angle calculations during rendering [S1, unofficial].
- **Limitations:** The exact mapping of auxiliary values to matrix elements is not documented, making implementation ambiguous without the source code [S1, unofficial]. Limited to affine transformations defined by inter-axial angles [S1, unofficial].

## Background
Originated in the MC33 C++ library, an implementation for volume rendering and grid generation [S1, unofficial]. The method is part of the coordinate grid generation pipeline, specifically handling non-orthogonal coordinate systems [S1, unofficial].

## Sources
[S1] dvega68/MC33_cpp_library, https://github.com/dvega68/MC33_cpp_library, fetched 2026-11-04 (unofficial)
