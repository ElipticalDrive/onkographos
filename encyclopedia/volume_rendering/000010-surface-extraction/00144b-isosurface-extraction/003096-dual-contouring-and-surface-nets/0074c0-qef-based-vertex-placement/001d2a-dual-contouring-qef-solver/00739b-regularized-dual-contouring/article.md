# Regularized Dual Contouring

Also called: DC with centroid bias, QEF regularization

## Overview
Regularized Dual Contouring modifies the standard Dual Contouring QEF solver to prevent vertex solutions from exploding to distant locations when surface gradients are nearly coplanar [S1]. It distinguishes itself from [Mass Point Centering for Dual Contouring](3939-mass-point-centering-for-dual-contouring.md) by biasing the solution toward the centroid of zero-crossings rather than using the centroid directly [S1].

## How it works
**Inputs:**
*   Signed Distance Field $s(x)$, computed via trilinear interpolation [S1].
*   Grid cube $e$ containing zero-crossings [S1].
*   Set of zero-crossing points $\mathcal{Z}_e = \{u_e\}$ on the edges of cube $e$ [S1].
*   Regularization weight $\lambda$ [S1].

**Outputs:**
*   Vertex position $v_d$ for the dual vertex associated with cube $e$ [S1].

**Data Structures:**
*   $\mathcal{Z}_e$: List of 3D coordinates $u_e$ where the SDF crosses zero on the cube edges.
*   $\nabla s(u_e)$: Gradient vector at each zero-crossing point.

**Steps:**
1.  **Compute Gradients:** For each zero-crossing point $u_e \in \mathcal{Z}_e$, compute the gradient $\nabla s(u_e)$ via local differentiation over the SDF computed via trilinear interpolation [S1].
2.  **Compute Centroid:** Calculate the centroid $\overline{u_e}$ of the zero-crossing points:
    $$ \overline{u_e} = \frac{1}{|\mathcal{Z}_e|} \sum_{u_e \in \mathcal{Z}_e} u_e $$
3.  **Solve Regularized QEF:** Find $v_d$ that minimizes the regularized objective:
    $$ v_d = \underset{v_d}{\operatorname{argmin}} \sum_{u_e \in \mathcal{Z}_e} \nabla s(u_e) \cdot (v_d - u_e) + \lambda |v_d - \overline{u_e}| $$
    The source explicitly cites this formulation as Equation 10 [S1]. In practice, it is solved as a quadratic least-squares system $\min \|A v - b\|^2 + \lambda \|v - \overline{u_e}\|^2$ using a linear solver (e.g., PyTorch's `lstsq`) [S1, G].
4.  **Solve Linear System:** Use a linear least-squares solver to find $v_d$ [S1].

**Parameters:**
*   $\lambda$: Regularization weight. Typical values ablated: 1 and 0.01 [S1].

**Pitfalls:**
*   If gradients are nearly coplanar, the standard QEF matrix becomes ill-conditioned, causing the solution to explode to distant locations [S1].
*   The method is sensitive to the scale of the SDF inputs [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def regularized_dual_contouring(zero_crossings, gradients, lambda_val):
    """
    Computes the dual vertex position for a cube using regularized QEF.
    
    Args:
        zero_crossings: List of 3D points u_e where SDF crosses zero.
        gradients: List of 3D vectors n_e = grad s(u_e).
        lambda_val: Scalar regularization weight.
        
    Returns:
        v_d: The computed vertex position.
    """
    if not zero_crossings:
        return None
        
    n = len(zero_crossings)
    # Step 1: Compute centroid of zero-crossings
    centroid = [sum(z[i] for z in zero_crossings) / n for i in range(3)]
    
    # Step 2: Build QEF system (A^T A + lambda I) v = A^T b + lambda * centroid
    # A matrix rows are the normals, b vector elements are n_i . u_i
    b = [sum(g * u for g, u in zip(grad, u_pt)) for grad, u_pt in zip(gradients, zero_crossings)]
    
    # Compute A^T A (3x3) and A^T b (3)
    ATA = [[sum(gradients[k][i] * gradients[k][j] for k in range(n)) for j in range(3)] for i in range(3)]
    ATb = [sum(gradients[k][i] * b[k] for k in range(n)) for i in range(3)]
    
    # Apply regularization: add lambda to diagonal of ATA, add lambda*centroid to RHS
    lhs = [[ATA[i][j] + (lambda_val if i == j else 0.0) for j in range(3)] for i in range(3)]
    rhs = [ATb[i] + lambda_val * centroid[i] for i in range(3)]
    
    # Step 3: Solve 3x3 linear system using Gaussian elimination
    return solve_3x3(lhs, rhs)

def solve_3x3(A, b):
    """Solves a 3x3 linear system Ax = b via Gaussian elimination."""
    n = 3
    M = [A[i] + [b[i]] for i in range(n)]
    for i in range(n):
        pivot = M[i][i]
        for j in range(i + 1, n):
            factor = M[j][i] / pivot
            for k in range(i, n + 1):
                M[j][k] -= factor * M[i][k]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x
```

## Subtopics

### Adaptive Regularizer Weight for Dual Contouring
An adaptive strategy determines the regularization weight $\lambda$ per cube by iteratively doubling it until the QEF solution falls inside the cube or a limit is reached [S1]. The initial $\lambda$ is 0.01 and the limit is $10^6$ [S1]. This approach is very time-consuming to evaluate and hard to leverage in a general gradient-based mesh optimization framework [S1].

## Operating characteristics
*   **Time Complexity:** Dominated by constructing the QEF system from $|\mathcal{Z}_e|$ zero-crossings and solving the $3 \times 3$ linear system per cube [S1]. The adaptive weight strategy adds an iterative loop that significantly increases computation time [S1].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Prevents vertex explosion in degenerate cases with nearly coplanar gradients [S1].
*   **Limitations:** Sensitive to the scale of the SDF inputs [S1]. The adaptive weight strategy is computationally expensive [S1].
*   **When to use:** When standard Dual Contouring produces unstable vertices due to noisy or coplanar gradients [S1].

## Background
It follows the Dual Contouring implementation in the NDC source code [S1]. It is used in flexible isosurface extraction pipelines [S1].

## Sources
[S1] Flexible Isosurface Extraction for Gradient-Based Mesh Optimization, https://arxiv.org/abs/2308.05371v1, fetched 2026-10-26
