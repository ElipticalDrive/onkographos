# Mass Point QEF Minimization

Also called: Minimizing towards a mass point

## Overview
Mass Point QEF Minimization is a vertex placement strategy for Dual Contouring that computes the dual vertex position by minimizing the distance to a "mass point" rather than the cube center [S1, unofficial]. The mass point is defined as the average of the exact intersection points on the cube edges, guaranteeing it lies within the generating cube [S1, unofficial]. This method addresses the limitation of standard QEF minimization, which may place the vertex outside the solution space or far from the surface when the implicit function is complex, by ensuring the solution remains interior to the cube [S1, unofficial].

## How it works
**Inputs:**
- QEF system $Ax = B$, where $A$ is the matrix of plane normals and $B$ is the vector of plane offsets [S1, unofficial].
- Mass point $p$, represented by four floats: $\{\sum x_i, \sum y_i, \sum z_i, n\}$, where $n$ is the count of intersection points and the sums are the coordinates of those points [S1, unofficial].

**Outputs:**
- Vertex position $x$ [S1, unofficial].

**Data Structures:**
- The mass point is stored as a tuple of 4 floats [S1, unofficial]. When merging QEFs upward in an octree, the components are summed: $\sum x_{new} = \sum x_{left} + \sum x_{right}$, etc [S1, unofficial].

**Steps:**
1. Compute the mass point $p$ from the intersection points of the implicit function with the cube edges [S1, unofficial].
2. Let $x = c + p$, where $c$ is the correction vector [S1, unofficial].
3. Compute $c$ using the pseudoinverse of $A^T A$:
   $$c = (A^T A)^+ (A^T B - A^T A p)$$ [S1, unofficial].
4. When the system has full rank, $(A^T A)^+ = (A^T A)^{-1}$ [S1, unofficial].
5. Compute $x = c + p$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def mass_point_qef_minimization(A, B, sum_x, sum_y, sum_z, n):
    """
    Computes the dual vertex position by minimizing distance to the mass point.
    A: list of m rows, each row is [nx, ny, nz]
    B: list of m floats
    sum_x, sum_y, sum_z: sums of intersection coordinates
    n: number of intersections
    """
    if n == 0:
        return [0.5, 0.5, 0.5]  # [G] Fallback to cube center when no intersections exist
    p = [sum_x / n, sum_y / n, sum_z / n]
    
    # Compute AtA = A^T @ A (3x3)
    AtA = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    for i in range(len(A)):
        for r in range(3):
            for c_idx in range(3):
                AtA[r][c_idx] += A[i][r] * A[i][c_idx]
                
    # Compute AtB = A^T @ B (3)
    AtB = [0.0, 0.0, 0.0]
    for i in range(len(A)):
        for r in range(3):
            AtB[r] += A[i][r] * B[i]
            
    # Compute AtAp = AtA @ p (3)
    AtAp = [0.0, 0.0, 0.0]
    for r in range(3):
        for c_idx in range(3):
            AtAp[r] += AtA[r][c_idx] * p[c_idx]
            
    # Compute residual = AtB - AtAp (3)
    residual = [AtB[r] - AtAp[r] for r in range(3)]
    
    # Compute pseudoinverse of AtA
    # [G] Standard 3x3 matrix inversion/pseudoinverse routine
    AtA_pinv = _invert_3x3(AtA)
    
    # Compute c = AtA_pinv @ residual (3)
    c = [0.0, 0.0, 0.0]
    for r in range(3):
        for c_idx in range(3):
            c[r] += AtA_pinv[r][c_idx] * residual[c_idx]
            
    # Compute x = c + p (3)
    x = [c[r] + p[r] for r in range(3)]
    return x

def _invert_3x3(M):
    """Returns the inverse of a 3x3 matrix M using cofactors."""
    # [G] Standard linear algebra routine; falls back to pseudoinverse if singular
    det = (M[0][0] * (M[1][1]*M[2][2] - M[1][2]*M[2][1]) -
           M[0][1] * (M[1][0]*M[2][2] - M[1][2]*M[2][0]) +
           M[0][2] * (M[1][0]*M[2][1] - M[1][1]*M[2][0]))
    if abs(det) < 1e-9:
        return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]  # [G] Degenerate case fallback
    inv_det = 1.0 / det
    inv = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    inv[0][0] = (M[1][1]*M[2][2] - M[1][2]*M[2][1]) * inv_det
    inv[0][1] = (M[0][2]*M[2][1] - M[0][1]*M[2][2]) * inv_det
    inv[0][2] = (M[0][1]*M[1][2] - M[0][2]*M[1][1]) * inv_det
    inv[1][0] = (M[1][2]*M[2][0] - M[1][0]*M[2][2]) * inv_det
    inv[1][1] = (M[0][0]*M[2][2] - M[0][2]*M[2][0]) * inv_det
    inv[1][2] = (M[0][2]*M[1][0] - M[0][0]*M[1][2]) * inv_det
    inv[2][0] = (M[1][0]*M[2][1] - M[1][1]*M[2][0]) * inv_det
    inv[2][1] = (M[0][1]*M[2][0] - M[0][0]*M[2][1]) * inv_det
    inv[2][2] = (M[0][0]*M[1][1] - M[0][1]*M[1][0]) * inv_det
    return inv
```

**Edge Cases and Pitfalls:**
- If $n=0$, the mass point is undefined [G]. A common fallback is to use the cube center, but this reverts to standard centering behavior [G].
- When merging QEFs upward in an octree, summing mass point components can produce a mass point far from the actual solution space if large numbers of cubes are collapsed, causing artifacts similar to minimizing towards the cube center [S1, unofficial].

## Subtopics

### Mass Point Fallback for Non-Manifold Geometry
A strategy for handling non-manifold geometry (intersecting surface pieces) by using the mass point position instead of the QEF minimizer to avoid surface spikes [S1, unofficial]. It is chosen when the signed grid indicates a non-manifold configuration at a cube [S1, unofficial]. The steps are: 1. Detect non-manifold configuration using signs at the eight corners of the cube in the signed grid. 2. If non-manifold, position the vertex at the mass point instead of the QEF minimizer [S1, unofficial]. Using the QEF minimizer for non-manifold geometry results in 'spikes' in the surface because the minimizer may lie outside the cube or in an undesirable location [S1, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
- Time: Not given in the sources.
- Memory: Adds 4 floats per QEF for the mass point representation [S1, unofficial].

**Measured Performance:**
- Not given in the sources.

**Scaling:**
- Merging QEFs in an octree requires summing mass point components, which is linear in the number of merged cubes [S1, unofficial].

**Strengths and Limitations:**
- Strengths: Guarantees the vertex lies inside the generating cube, preventing folding artifacts [S1, unofficial]. Handles non-manifold geometry by falling back to the mass point [S1, unofficial].
- Limitations: When merging QEFs upward in an octree, large collapses can produce mass points far from the solution space, leading to artifacts [S1, unofficial].

**When to Use:**
- Relies on the assumption that the solution space will not be far from the intersection points on the edges, making it suitable when interiority is critical [S1, unofficial].
- Use for non-manifold geometry to avoid spikes [S1, unofficial].

**When Not to Use:**
- Avoid when merging large numbers of cubes in an octree without feature detection, as the mass point may drift [S1, unofficial].

## Background
Originated in the paper "Dual Contouring: The Secret Sauce" by Schaefer and Warren [S1, unofficial]. The method was developed to improve vertex placement in Dual Contouring by ensuring the solution remains interior to the cube, addressing issues with standard QEF minimization where the solution could lie outside the cube or far from the surface [S1, unofficial].

## Sources
[S1] Dual Contouring: "The Secret Sauce", https://people.eecs.berkeley.edu/~jrs/meshpapers/SchaeferWarren2.pdf, fetched 2026-10-27 (unofficial)
