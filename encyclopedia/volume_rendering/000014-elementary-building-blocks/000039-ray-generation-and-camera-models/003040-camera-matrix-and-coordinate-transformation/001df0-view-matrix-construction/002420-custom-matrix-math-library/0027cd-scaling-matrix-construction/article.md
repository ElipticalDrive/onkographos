# Scaling Matrix Construction

Also called: Mat.scale, Scaling Matrix

## Overview
Constructs a 4x4 scaling matrix for a scalar or 4D vector `s` [S1, unofficial]. It solves the problem of applying uniform or anisotropic scaling to 3D geometry within a custom matrix math library [G]. It differs from [Scaling and Rotation Matrix Construction](7986-scaling-and-rotation-matrix-construction.md) by excluding rotation, and from [Transformation Matrix Construction](12879-transformation-matrix-construction.md) by excluding translation [G].

## How it works
**Inputs:** A scaling factor `s`, which is either a scalar number or a 4D vector [S1, unofficial].
**Outputs:** A 4x4 matrix `mat` [S1, unofficial].

**Data Structures:**
The matrix `mat` is a 4x4 array [S1, unofficial].
- Indices `[0][0]`, `[1][1]`, `[2][2]` correspond to X, Y, Z scaling [S1, unofficial].
- All other elements are 0.0 by default, with the homogeneous coordinate handled separately [G].

**Steps:**
1. Initialize 4x4 matrix `mat` [S1, unofficial].
2. If `s` is a number, set `mat[0][0]=s`, `mat[1][1]=s`, `mat[2][2]=s` [S1, unofficial].
3. If `s` is a 4D vector, set `mat[0][0]=s[0]`, `mat[1][1]=s[1]`, `mat[2][2]=s[2]` [S1, unofficial].
4. Else throw an error [S1, unofficial].
5. Return `mat` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def scale_matrix(s):
    # Initialize 4x4 matrix with zeros
    mat = [[0.0 for _ in range(4)] for _ in range(4)]
    # Set homogeneous coordinate and default identity basis
    mat[0][0] = 1.0
    mat[1][1] = 1.0
    mat[2][2] = 1.0
    mat[3][3] = 1.0
    
    if isinstance(s, (int, float)):
        # Uniform scaling
        mat[0][0] = s
        mat[1][1] = s
        mat[2][2] = s
    elif isinstance(s, (list, tuple)) and len(s) >= 3:
        # Anisotropic scaling
        mat[0][0] = s[0]
        mat[1][1] = s[1]
        mat[2][2] = s[2]
    else:
        raise ValueError("s must be a scalar or a vector")
        
    return mat
```

**Parameters:**
- `s`: Scaling factor. Typical values are positive floats. Negative values flip the axis. Zero collapses the axis [G].

**Edge Cases:**
- If `s` is not a number or valid vector, an error is thrown [S1, unofficial].

## Subtopics

### Directional Scaling Matrix Construction
Computes a 4x4 scale matrix that scales along a specific direction vector by a factor, leaving the orthogonal plane unchanged [S2, unofficial]. It differs from standard scaling by allowing anisotropic scaling along an arbitrary axis rather than the principal axes [G].
**Definition:** Computes a 4x4 scale matrix that scales along a specific direction vector by a factor, leaving the orthogonal plane unchanged [S2, unofficial].
**Steps:**
1. Normalize the direction vector `dir` to get `n` [G].
2. Compute the outer product $P = n n^T$ using `np.einsum('i,j->ij', n, n)` [S2, unofficial].
3. Initialize a 4x4 identity matrix [S2, unofficial].
4. Set the upper-left 3x3 submatrix to $I - (1 - factor) P$ [S2, unofficial].
**Formula:**
$$ S = I - (1 - factor) \cdot (n \cdot n^T) $$
where $n$ is the normalized direction vector [S2, unofficial].
Note: The source steps list `I - factor * outer_product`, but the source formula specifies `I - (1 - factor) * (n * n^T)` [S2, unofficial]; the implementation follows the formula as it correctly preserves the orthogonal plane.

## Operating characteristics
**Time Complexity:** $O(1)$ for fixed 4x4 matrix construction [G].
**Memory Complexity:** $O(1)$ for the 16-element matrix [G].
**Strengths:** Simple, fast, and essential for basic geometric transformations in custom rendering engines [G].
**Limitations:** Only handles scaling along principal axes (standard) or requires specific directional logic (variant) [G].

## Background
Originating from basic linear algebra, scaling matrices are fundamental to 3D graphics [G].

## Sources
[S1] chloearluck/volume_rendering, https://github.com/chloearluck/volume_rendering, fetched 2026-10-24 (unofficial)
[S2] risteon/blender_kitti, https://github.com/risteon/blender_kitti, fetched 2026-10-27 (unofficial)
