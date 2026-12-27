# Matrix-Vector Multiplication
Also called: operator* (Mat4, Vec4)
## Overview
Matrix-vector multiplication computes the linear transformation of a 4-dimensional vector by a 4x4 matrix, yielding a result vector [S1]. In volume rendering camera models, this operation applies affine transformations, such as mapping screen coordinates to voxel coordinates [S2, unofficial]. It is distinguished from scalar-vector multiplication by applying a full linear transformation (rotation, scale, shear, and translation) rather than uniform scaling [G].
## How it works
**Inputs and Outputs:**
- Input `m`: A 4x4 matrix [S1].
- Input `v`: A 4-dimensional vector [S1].
- Output: A 4-dimensional vector $p$ representing the product $m \times v$ [S1].

**Data Structures:**
The matrix `m` is accessed via row and column indices, as demonstrated in the source code using `m[row][col]` notation [S2, unofficial]. The implementation assumes the mathematical definition where each result component is the dot product of the corresponding matrix row and the input vector [G].

**Formulas:**
For a 4x4 matrix $m$ and vector $v$, the resulting vector $p$ is calculated as:
$$p_i = \sum_{j=0}^{3} m_{ij} v_j$$
Expanded for each component:
$$p_x = m_{00}v_x + m_{01}v_y + m_{02}v_z + m_{03}v_w$$
$$p_y = m_{10}v_x + m_{11}v_y + m_{12}v_z + m_{13}v_w$$
$$p_z = m_{20}v_x + m_{21}v_y + m_{22}v_z + m_{23}v_w$$
$$p_w = m_{30}v_x + m_{31}v_y + m_{32}v_z + m_{33}v_w$$

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mat4_vec4_mul(m: list, v: list) -> list:
    """
    Computes the product of a 4x4 matrix and a 4D vector.
    
    Args:
        m: A list of 16 floats representing the 4x4 matrix, stored in row-major order.
        v: A list of 4 floats [vx, vy, vz, vw].
        
    Returns:
        A list of 4 floats [px, py, pz, pw].
    """
    vx, vy, vz, vw = v[0], v[1], v[2], v[3]
    px = m[0]*vx + m[1]*vy + m[2]*vz + m[3]*vw
    py = m[4]*vx + m[5]*vy + m[6]*vz + m[7]*vw
    pz = m[8]*vx + m[9]*vy + m[10]*vz + m[11]*vw
    pw = m[12]*vx + m[13]*vy + m[14]*vz + m[15]*vw
    return [px, py, pz, pw]
```

**Parameters and Edge Cases:**
- The matrix `m` contains 16 elements and `v` contains 4 elements, matching the 4x4 and 4d specifications [S1].
- If $v_w = 0$, the translation components ($m_{03}, m_{13}, m_{23}$) do not affect the result, effectively treating the vector as a direction rather than a point [G].
- Precision errors may accumulate in long transformation chains; double precision or re-orthogonalization may be necessary for high-fidelity rendering [G].

## Subtopics

### [Scalar-Vector Multiplication](6274-scalar-vector-multiplication.md)
Scalar-vector multiplication multiplies a scalar by a 4-dimensional vector, building on [Matrix-Vector Multiplication](4208-matrix-vector-multiplication.md). It uniformly scales the vector's magnitude without altering its direction [G].

### 4x4 Affine Transformation Matrix
Represents a 3D affine transformation as a 4x4 matrix, mapping screen coordinates to voxel coordinates via matrix multiplication [S2, unofficial]. The matrix structure consists of rows 0-2 containing rotation, scale, and shear components, and row 3 containing translation components [S2, unofficial]. The application computes the dot product of the first three matrix rows with the input vector, ignoring the $w$-component of the result for the final 3D position [S2, unofficial].

**Application Steps:**
1. Input a 4x4 matrix `m` and a 3D point `a` (implicitly extended to 4D with $w=1$) [S2, unofficial].
2. Compute the new coordinates:
   $$p.x = m_{00}a.x + m_{01}a.y + m_{02}a.z + m_{03}$$
   $$p.y = m_{10}a.x + m_{11}a.y + m_{12}a.z + m_{13}$$
   $$p.z = m_{20}a.x + m_{21}a.y + m_{22}a.z + m_{23}$$
3. Return the resulting 3D point `p` [S2, unofficial].

**Data Layout:**
The matrix `m` is a 4x4 float array using row indexing `m[row][col]` [S2, unofficial]. Column-major or row-major memory layout is not explicitly specified, but the logical indexing implies a row-major conceptual model for the formula [S2, unofficial].

**Pseudocode for Affine Transform:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def apply_affine_transform(m: list, a: list) -> list:
    """
    Applies a 4x4 affine transformation matrix to a 3D point.
    
    Args:
        m: A list of 16 floats representing the 4x4 transformation matrix.
        a: A list of 3 floats [ax, ay, az] representing the input point.
        
    Returns:
        A list of 3 floats [px, py, pz] representing the transformed point.
    """
    ax, ay, az = a[0], a[1], a[2]
    px = m[0]*ax + m[1]*ay + m[2]*az + m[3]
    py = m[4]*ax + m[5]*ay + m[6]*az + m[7]
    pz = m[8]*ax + m[9]*ay + m[10]*az + m[11]
    return [px, py, pz]
```

## Operating characteristics
The operation requires 16 multiplications and 12 additions for a full 4x4 matrix-vector product, resulting in $O(1)$ time complexity [G]. Memory usage is minimal, requiring storage for the input matrix, input vector, and output vector [G]. Performance is hardware-dependent but generally highly optimized in modern graphics APIs and math libraries [G]. For volume rendering, this operation is performed per-ray or per-voxel, making efficiency critical [G]. Strengths include universal applicability for linear transformations and computational efficiency. Limitations include the lack of inherent perspective division (requiring separate $w$ handling) and potential precision issues with large coordinate values [G]. Use for transforming points and vectors between coordinate spaces (e.g., world to view, view to voxel). Avoid for non-linear transformations or when perspective projection requires explicit division by $w$ [G].

## Background
Matrix-vector multiplication is a fundamental linear algebra operation [G]. In volume rendering, it is used in camera models to transform coordinates [G]. The specific implementation details for 4x4 matrices and 4D vectors are documented in the OpenVDB library [S1]. The application of 4x4 matrices for affine transformations in voxel-based rendering is discussed in the gvox project [S2, unofficial].

## Sources
[S1] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
[S2] wagenadl/gvox, https://github.com/wagenadl/gvox, fetched 2026-10-28 (unofficial)
