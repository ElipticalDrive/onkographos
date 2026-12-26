# Eigenvector Computation via Cross-Product Averaging

Also called: Cross-Product Averaging Eigenvector, Eigenvector Calculation via Cross Products, Robust Eigenvector via Cross-Products, cross-product eigenvector method

## Overview
This method computes the eigenvectors of a $3 \times 3$ symmetric matrix $\mathbf{D}$ given its eigenvalues, specifically designed to handle numerical instability when eigenvalues have multiplicity greater than one [S1, unofficial]. It sets itself apart from standard null-space solvers by using pairwise cross-products of the matrix columns to estimate the eigenvector direction, then averaging these estimates to mitigate floating-point errors [S1, unofficial].

## How it works
**Inputs:**
- A $3 \times 3$ symmetric matrix $\mathbf{D}$ represented in a coordinate frame (e.g., laboratory frame) [S1, unofficial].
- The three eigenvalues $\lambda_1, \lambda_2, \lambda_3$ of $\mathbf{D}$ [S1, unofficial].

**Outputs:**
- Three orthonormal eigenvectors $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3$ corresponding to $\lambda_1, \lambda_2, \lambda_3$ [S1, unofficial].

**Data Structures:**
- Vectors $\mathbf{l}_i$ representing the columns of $\mathbf{D} - \lambda \mathbf{I}$ [S1, unofficial].
- Vectors $\mathbf{c}_i$ representing the pairwise cross products [S1, unofficial].
- Vector $\mathbf{e}$ representing the final computed eigenvector [S1, unofficial].

**Steps:**

1. **Identify Eigenvalue Multiplicity:** Determine the multiplicity of each eigenvalue. Let the distinct eigenvalues be $\lambda^{(k)}$ with multiplicities $m_k$ [S1, unofficial].

2. **Case: Multiplicity One ($m=1$):**
   For an eigenvalue $\lambda$ with multiplicity one:
   a. Construct the matrix $\mathbf{M} = \mathbf{D} - \lambda \mathbf{I}$ [S1, unofficial].
   b. Extract the column vectors $\mathbf{l}_1, \mathbf{l}_2, \mathbf{l}_3$ from $\mathbf{M}$ [S1, unofficial].
   c. Compute the three pairwise cross vectors:
      $$ \mathbf{c}_1 = \mathbf{l}_1 \times \mathbf{l}_2 $$
      $$ \mathbf{c}_2 = \mathbf{l}_1 \times \mathbf{l}_3 $$
      $$ \mathbf{c}_3 = \mathbf{l}_2 \times \mathbf{l}_3 $$
      [S1, unofficial]
   d. Identify the longest cross vector $\mathbf{c}_m$ among $\{\mathbf{c}_1, \mathbf{c}_2, \mathbf{c}_3\}$ (i.e., the one with the largest norm) [S1, unofficial].
   e. Adjust the signs of the other two cross vectors $\mathbf{c}_i$ such that their dot product with $\mathbf{c}_m$ is non-negative:
      $$ \text{if } \mathbf{c}_i \cdot \mathbf{c}_m < 0, \text{ then } \mathbf{c}_i \leftarrow -\mathbf{c}_i $$
      [S1, unofficial]
   f. Compute the final eigenvector $\mathbf{e}$ by averaging the sign-adjusted cross vectors and normalizing:
      $$ \mathbf{e} = \frac{\mathbf{c}_1 + \mathbf{c}_2 + \mathbf{c}_3}{\|\mathbf{c}_1 + \mathbf{c}_2 + \mathbf{c}_3\|} $$
      [S1, unofficial]

3. **Case: Multiplicity Two ($m=2$):**
   Suppose $\lambda_1 = \lambda_2$ (multiplicity two) and $\lambda_3$ is distinct [S1, unofficial].
   a. The rank of $\mathbf{D} - \lambda_1 \mathbf{I}$ is one. The column vectors $\mathbf{l}_i$ of this matrix are parallel to the eigenvector $\mathbf{e}_3$ associated with the distinct eigenvalue $\lambda_3$ [S1, unofficial].
   b. Perform sign adjustment on $\mathbf{l}_i$ similar to step 2e: find the longest $\mathbf{l}_m$ and flip signs of others so $\mathbf{l}_i \cdot \mathbf{l}_m \geq 0$ [S1, unofficial].
   c. Compute $\mathbf{e}_3$ by averaging the sign-adjusted $\mathbf{l}_i$ and normalizing [S1, unofficial].
   d. Choose any two mutually orthogonal unit vectors $\mathbf{e}_1, \mathbf{e}_2$ that are also orthogonal to $\mathbf{e}_3$ to span the eigenspace for $\lambda_1, \lambda_2$ [G]. A robust way to find these is to pick an arbitrary vector $\mathbf{v}$ not parallel to $\mathbf{e}_3$, compute $\mathbf{e}_1 = \frac{\mathbf{v} - (\mathbf{v} \cdot \mathbf{e}_3)\mathbf{e}_3}{\|\mathbf{v} - (\mathbf{v} \cdot \mathbf{e}_3)\mathbf{e}_3\|}$, and $\mathbf{e}_2 = \mathbf{e}_3 \times \mathbf{e}_1$ [G].

4. **Case: Multiplicity Three ($m=3$):**
   If all eigenvalues are equal ($\lambda_1 = \lambda_2 = \lambda_3$), the matrix is a scalar multiple of the identity [S1, unofficial]. Any three mutually orthogonal unit vectors may be chosen as eigenvectors [S1, unofficial]. The standard basis vectors $\mathbf{x}=(1,0,0), \mathbf{y}=(0,1,0), \mathbf{z}=(0,0,1)$ are a valid choice [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def cross_product(a, b):
    return [
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0]
    ]

def dot_product(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def vector_norm(v):
    return math.sqrt(dot_product(v, v))

def normalize(v):
    n = vector_norm(v)
    if n == 0:
        return [0, 0, 0]
    return [v[0]/n, v[1]/n, v[2]/n]

def vector_add(a, b):
    return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]

def compute_eigenvector_for_lambda(D, lam, multiplicity):
    # D is 3x3 symmetric matrix, lam is eigenvalue, multiplicity is 1 or 2
    # Returns the eigenvector for this lambda
    
    # Construct M = D - lam * I
    M = [
        [D[0][0]-lam, D[0][1], D[0][2]],
        [D[1][0], D[1][1]-lam, D[1][2]],
        [D[2][0], D[2][1], D[2][2]-lam]
    ]
    
    # Extract columns l1, l2, l3
    l1 = [M[0][0], M[1][0], M[2][0]]
    l2 = [M[0][1], M[1][1], M[2][1]]
    l3 = [M[0][2], M[1][2], M[2][2]]
    
    if multiplicity == 1:
        # Compute cross vectors
        c1 = cross_product(l1, l2)
        c2 = cross_product(l1, l3)
        c3 = cross_product(l2, l3)
        vectors = [c1, c2, c3]
    else: # multiplicity == 2
        # Columns are parallel to the distinct eigenvector
        vectors = [l1, l2, l3]
        
    # Find longest vector
    norms = [vector_norm(v) for v in vectors]
    max_idx = 0
    if norms[1] > norms[max_idx]: max_idx = 1
    if norms[2] > norms[max_idx]: max_idx = 2
    
    vm = vectors[max_idx]
    
    # Sign adjustment
    adjusted = list(vectors)
    for i in range(3):
        if i != max_idx:
            if dot_product(adjusted[i], vm) < 0:
                adjusted[i] = [-x for x in adjusted[i]]
                
    # Average and normalize
    avg = vector_add(vector_add(adjusted[0], adjusted[1]), adjusted[2])
    return normalize(avg)

def compute_eigenvectors(D, eigenvalues):
    # D is 3x3 symmetric matrix, eigenvalues is list of 3 floats
    # Returns list of 3 eigenvectors [e1, e2, e3]
    
    tol = 1e-9 # Tolerance for floating-point equality not given in sources [G]
    e1, e2, e3 = eigenvalues
    eigenvectors = [None, None, None]
    
    if abs(e1 - e2) < tol and abs(e2 - e3) < tol:
        # All equal, handled above
        pass
    elif abs(e1 - e2) < tol:
        # e1, e2 repeated
        eigenvectors[0] = compute_eigenvector_for_lambda(D, e1, 2) # This gives e3 (distinct)
        eigenvectors[2] = eigenvectors[0]
        # Find e1, e2 orthogonal to e3
        v = [1, 0, 0]
        if abs(dot_product(v, eigenvectors[2])) > 0.9:
            v = [0, 1, 0]
        proj = dot_product(v, eigenvectors[2]) * eigenvectors[2]
        e1_raw = [v[0]-proj[0], v[1]-proj[1], v[2]-proj[2]]
        eigenvectors[0] = normalize(e1_raw)
        eigenvectors[1] = cross_product(eigenvectors[2], eigenvectors[0])
    elif abs(e2 - e3) < tol:
        # e2, e3 repeated
        eigenvectors[1] = compute_eigenvector_for_lambda(D, e2, 2) # This gives e1 (distinct)
        eigenvectors[0] = eigenvectors[1]
        v = [1, 0, 0]
        if abs(dot_product(v, eigenvectors[0])) > 0.9:
            v = [0, 1, 0]
        proj = dot_product(v, eigenvectors[0]) * eigenvectors[0]
        e2_raw = [v[0]-proj[0], v[1]-proj[1], v[2]-proj[2]]
        eigenvectors[1] = normalize(e2_raw)
        eigenvectors[2] = cross_product(eigenvectors[0], eigenvectors[1])
    elif abs(e1 - e3) < tol:
        # e1, e3 repeated
        eigenvectors[0] = compute_eigenvector_for_lambda(D, e1, 2) # This gives e2 (distinct)
        eigenvectors[1] = eigenvectors[0]
        v = [1, 0, 0]
        if abs(dot_product(v, eigenvectors[1])) > 0.9:
            v = [0, 1, 0]
        proj = dot_product(v, eigenvectors[1]) * eigenvectors[1]
        e3_raw = [v[0]-proj[0], v[1]-proj[1], v[2]-proj[2]]
        eigenvectors[2] = normalize(e3_raw)
        eigenvectors[0] = cross_product(eigenvectors[1], eigenvectors[2])
    else:
        # All distinct
        eigenvectors[0] = compute_eigenvector_for_lambda(D, e1, 1)
        eigenvectors[1] = compute_eigenvector_for_lambda(D, e2, 1)
        eigenvectors[2] = compute_eigenvector_for_lambda(D, e3, 1)
        
    return eigenvectors
```

## Operating characteristics
- **Time Complexity:** $O(1)$ for a single $3 \times 3$ matrix [G].
- **Memory Complexity:** $O(1)$ [G].
- **Strengths:** Numerically robust for symmetric matrices, especially when eigenvalues are close or have multiplicity, avoiding instability of solving linear systems directly when the matrix is near-singular [S1, unofficial].
- **Limitations:** Only applicable to $3 \times 3$ symmetric matrices and requires eigenvalues to be known beforehand [S1, unofficial].
- **When to use:** Diffusion tensor visualization, where robust orientation of glyphs is required even in regions of isotropy or near-isotropy [S1, unofficial].
- **When not to use:** For non-symmetric matrices or matrices larger than $3 \times 3$ [G].

## Background
This method was described by Gordon Kindlmann in his 2004 PhD thesis "Visualization and Analysis of Diffusion Tensor Fields" [S1, unofficial]. It is used in the context of tensor field visualization, specifically for computing the orientation of glyphs (icons) that represent the shape and orientation of the tensor [S1, unofficial]. The method addresses the numerical precision issues inherent in floating-point arithmetic when computing eigenvectors for matrices with repeated eigenvalues [S1, unofficial].

## Sources
[S1] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
