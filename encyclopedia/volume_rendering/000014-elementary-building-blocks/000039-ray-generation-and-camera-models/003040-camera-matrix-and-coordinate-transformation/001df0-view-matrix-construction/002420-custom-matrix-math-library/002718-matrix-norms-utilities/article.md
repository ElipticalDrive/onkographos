# Matrix Norms & Utilities

Also called: MatUtils

## Overview
Matrix Norms & Utilities provides fundamental arithmetic operations, data structures, and norm calculations required for 3D transformations in volume rendering [G]. It implements explicit linear algebra routines for 3x3 and 4x4 matrices, including Frobenius norms, off-diagonal norms, and matrix-vector products [S1, unofficial][S3]. It distinguishes itself from high-level graphics libraries by providing lightweight, explicit implementations suitable for native JavaScript or C++ environments without external dependencies, focusing on the specific matrix sizes (3x3, 4x4) and symmetry constraints common in camera models and voxel transformations [G].

## How it works
### Inputs and Outputs
- **Inputs**: Matrices ($A, B$) and vectors ($v$) stored in specific memory layouts [S1, unofficial][S3].
- **Outputs**: Norms (scalars), transformed vectors, or result matrices [S1, unofficial][S3].

### Data Structures
The library defines two primary matrix layouts [S1, unofficial]:

1. **`Mat3` (3x3 Matrix)**:
   - Layout: 9 floats in row-major order.
   - Fields: `m00, m01, m02, m10, m11, m12, m20, m21, m22`.
   - Indexing: Element $(i, j)$ is at index $3i + j$.

2. **`SMat3` (Symmetric 3x3 Matrix)**:
   - Layout: 6 floats representing the symmetric upper triangle.
   - Fields: `m00, m01, m02, m11, m12, m22`.
   - Constraint: $m_{ij} = m_{ji}$. The lower triangle is implicit [S1, unofficial].

### Formulas and Norms
The Frobenius norm measures the magnitude of a matrix [S1, unofficial].

1. **Frobenius Norm of `Mat3`**:
   $$||A||_F = \sqrt{\sum_{i=0}^{2}\sum_{j=0}^{2} a_{ij}^2} = \sqrt{a_{00}^2 + a_{01}^2 + a_{02}^2 + a_{10}^2 + a_{11}^2 + a_{12}^2 + a_{20}^2 + a_{21}^2 + a_{22}^2}$$ [S1, unofficial].

2. **Frobenius Norm of `SMat3`**:
   Exploiting symmetry ($a_{ij} = a_{ji}$), off-diagonal terms appear twice in the full sum:
   $$||A||_F = \sqrt{a_{00}^2 + 2a_{01}^2 + 2a_{02}^2 + a_{11}^2 + 2a_{12}^2 + a_{22}^2}$$ [S1, unofficial].

3. **Off-Diagonal Norm**:
   Measures the magnitude of non-diagonal elements [S1, unofficial].
   - For `Mat3`:
     $$\text{off}(A) = \sqrt{a_{01}^2 + a_{02}^2 + a_{10}^2 + a_{12}^2 + a_{20}^2 + a_{21}^2}$$
   - For `SMat3`:
     $$\text{off}(A) = \sqrt{2(a_{01}^2 + a_{02}^2 + a_{12}^2)}$$

4. **Matrix Multiplication ($C = AB$)**:
   For 3x3 matrices [S1, unofficial]:
   $$c_{ij} = \sum_{k=0}^{2} a_{ik} b_{kj}$$

5. **$A^T A$ for Symmetric Output**:
   Computing $A^T A$ stores the result in a symmetric matrix `Out` [S1, unofficial]:
   - `Out.m00` = $a_{00}^2 + a_{10}^2 + a_{20}^2$
   - `Out.m01` = $a_{00}a_{01} + a_{10}a_{11} + a_{20}a_{21}$
   - `Out.m02` = $a_{00}a_{02} + a_{10}a_{12} + a_{20}a_{22}$
   - `Out.m11` = $a_{01}^2 + a_{11}^2 + a_{21}^2$
   - `Out.m12` = $a_{01}a_{02} + a_{11}a_{12} + a_{21}a_{22}$
   - `Out.m22` = $a_{02}^2 + a_{12}^2 + a_{22}^2$

6. **Vector Magnitude**:
   For a 4D vector $u$, $\|u\| = \sqrt{\sum_{i=0}^{3} u_i^2}$ [G].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def mat3_frobenius_norm(m):
    """Computes the Frobenius norm of a 3x3 matrix stored in row-major order."""
    return math.sqrt(sum(v * v for v in m))

def smat3_frobenius_norm(m):
    """Computes the Frobenius norm of a symmetric 3x3 matrix."""
    # m[0]=m00, m[1]=m01, m[2]=m02, m[3]=m11, m[4]=m12, m[5]=m22
    return math.sqrt(m[0]**2 + m[3]**2 + m[5]**2 + 2 * (m[1]**2 + m[2]**2 + m[4]**2))

def mat3_off_diagonal_norm(m):
    """Computes the off-diagonal norm of a 3x3 matrix."""
    # Indices 0, 4, 8 are diagonal. Others are off-diagonal.
    return math.sqrt(m[1]**2 + m[2]**2 + m[3]**2 + m[4]**2 + m[6]**2 + m[7]**2)

def mat3_multiply(a, b):
    """Multiplies two 3x3 matrices A and B. Returns C = AB."""
    c = [0.0] * 9
    for i in range(3):
        for j in range(3):
            c[i * 3 + j] = sum(a[i * 3 + k] * b[k * 3 + j] for k in range(3))
    return c

def mat3_at_a(a):
    """Computes A^T * A for a 3x3 matrix A, storing result in symmetric format."""
    m00, m01, m02 = a[0], a[1], a[2]
    m10, m11, m12 = a[3], a[4], a[5]
    m20, m21, m22 = a[6], a[7], a[8]
    return [
        m00**2 + m10**2 + m20**2,
        m00*m01 + m10*m11 + m20*m21,
        m00*m02 + m10*m12 + m20*m22,
        m01**2 + m11**2 + m21**2,
        m01*m02 + m11*m12 + m21*m22,
        m02**2 + m12**2 + m22**2
    ]

def vec4_magnitude(v):
    """Computes the Euclidean norm of a 4D vector."""
    return math.sqrt(sum(val**2 for val in v))

def mat4_transpose(m):
    """Transposes a 4x4 matrix stored in row-major order."""
    out = [0.0] * 16
    for i in range(4):
        for j in range(4):
            out[j * 4 + i] = m[i * 4 + j]
    return out

def mat3_transpose_vec(m, xyz):
    """Multiplies the transpose of a 3x3 matrix by a 3D vector."""
    x, y, z = xyz
    return [
        m[0]*x + m[3]*y + m[6]*z,
        m[1]*x + m[4]*y + m[7]*z,
        m[2]*x + m[5]*y + m[8]*z
    ]
```

### Edge Cases and Pitfalls
- **Symmetry Enforcement**: When using `SMat3`, ensure that only the upper triangle is modified. The lower triangle is implicitly defined [S1, unofficial].
- **Dimensional Validity**: Matrix operations assume valid dimensions and matching types [S3].
- **Precision**: Norm and multiplication calculations are subject to standard floating-point precision limits [G].

## Subtopics

### [Matrix-Vector Multiplication](4208-matrix-vector-multiplication.md)
Computes the linear transformation of a 4-dimensional vector by a 4x4 matrix, yielding a result vector. In volume rendering camera models, this operation applies affine transformations, such as mapping screen coordinates to voxel coordinates. It is distinguished from scalar-vector multiplication by applying a full linear transformation (rotation, scale, shear, and translation) rather than uniform scaling [G].

### [Symmetric Matrix Data Structure](6259-symmetric-matrix-data-structure.md)
The Symmetric Matrix Data Structure is a compact memory layout for 3x3 symmetric matrices, storing only the 6 unique elements to eliminate redundancy. It differs from a full 9-element matrix by enforcing $m_{ij} = m_{ji}$, reducing storage and computation costs for operations like covariance analysis or stress tensor representation [G].

### Matrix Transpose (3x3)
Returns the transpose of a 4x4 matrix [S2, unofficial].
- **Step**: Initialize 4x4 matrix `mat`. Loop `i` from 0 to 3, `j` from 0 to 3. Set `mat[i][j] = this[j][i]`. Return `mat` [S2, unofficial].

### Matrix Transpose (3x3)
Multiplies the transpose of a 3x3 matrix by a 3d vector using 32-bit or 64-bit floating point arithmetic [S3].
- **Formula**: $result = mat^T \times xyz$ [S3].
- **Parameters**: `mat` (pointer to array of floats/doubles with the 3x3 matrix), `xyz` (input vector) [S3].

### Matrix Multiplication (3x2 by 2x3)
Multiplies a 2x3 matrix by a 3x3 matrix, result is a 2x3 matrix [S3]. Also supports multiplying a 3x3 matrix by a 2x3 matrix, result is a 2x3 matrix [S3].
- **Parameters**: `lhs` (2x3 or 3x3 matrix), `rhs` (3x3 or 2x3 matrix) [S3].

### Matrix Multiplication (3x2 by 2x3)
Multiplies a 3x2 matrix by a 2x3 matrix, result is a 3x3 matrix [S3].
- **Parameters**: `lhs` (3x2 matrix), `rhs` (2x3 matrix) [S3].

### Vector Magnitude
Computes the Euclidean norm (length) of a 4D vector [G].
- **Step**: Return `Math.sqrt(this.dot(this))` [G].
- **Formula**: $\|u\| = \sqrt{\sum_{i=0}^{3} u_i^2}$, where $u$ is the vector and $\|u\|$ is the magnitude [G].

## Operating characteristics
- **Time Complexity**: Matrix multiplication is $O(n^3)$ for $n \times n$ matrices. For fixed 3x3 and 4x4 sizes, this is constant time $O(1)$ [G]. Norm calculations are $O(n^2)$ [G].
- **Memory Complexity**: `Mat3` uses 9 floats (36 bytes for 32-bit). `SMat3` uses 6 floats (24 bytes for 32-bit). `Mat4` uses 16 floats (64 bytes for 32-bit) [G].
- **Performance**: Explicit implementations avoid function call overhead and library dependencies, making them suitable for embedded or native JavaScript environments [G].
- **Strengths**: Lightweight, no external dependencies, explicit control over memory layout and precision [G].
- **Limitations**: Lacks advanced features like decomposition, inversion, or optimization for large sparse matrices. Not suitable for general-purpose linear algebra beyond small fixed-size matrices [G].
- **When to Use**: When building a custom graphics engine or volume renderer in JavaScript/C++ without external libraries, and only 3x3/4x4 transformations are needed [G].
- **When Not to Use**: For large-scale linear algebra, sparse matrices, or when advanced matrix decompositions (SVD, QR) are required [G].

## Background
The methods are derived from custom implementations in dual contouring algorithms [S1, unofficial] and the OpenVDB library's math utilities [S3]. The explicit 3x3 and 4x4 operations are common in real-time graphics and voxel-based rendering where performance and memory footprint are critical [G].

## Sources
[S1] tuckbone/DualContouringCSharp, https://github.com/tuckbone/DualContouringCSharp, fetched 2026-10-26 (unofficial)
[S2] chloearluck/volume_rendering, https://github.com/chloearluck/volume_rendering, fetched 2026-10-24 (unofficial)
[S3] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
