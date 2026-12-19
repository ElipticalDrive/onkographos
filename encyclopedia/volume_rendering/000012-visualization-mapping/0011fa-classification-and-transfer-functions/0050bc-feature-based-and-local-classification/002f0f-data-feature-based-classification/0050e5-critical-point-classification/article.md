# Critical Point Classification

Also called: Hessian Eigenvalue Classification, Stationary Point Classification

## Overview
Critical Point Classification identifies and categorizes stationary points (where the gradient vanishes) in a differentiable scalar field to define the topological skeleton of the data [S1, unofficial][S3]. It builds on [Data Feature-Based Classification](5934-data-feature-based-classification.md) by evaluating local differential properties rather than raw intensity values [G].

## How it works
**Inputs and Outputs:**
- Input: A differentiable scalar field $f: \mathbb{R}^d \to \mathbb{R}$ (typically discretized on a grid or mesh) [G].
- Output: A classification label for each critical point: Maximum, Minimum, Saddle, Regular, or Flat/Degenerate [S1, unofficial][S3].

**Data Structures:**
- Scalar Field $f$: Stored as a dense array or sparse structure (e.g., uniform grid) [G].
- Gradient $\nabla f$: Vector field of size $d$ at each sample point [G].
- Hessian $H_f$: Symmetric $d \times d$ matrix of second partial derivatives at each sample point [G].
- Eigenvalues $\lambda_i$: Real numbers derived from $H_f$ [G].

**Method Steps:**
1. **Gradient Computation**: Compute the gradient $\nabla f(\mathbf{x})$ at sample points $\mathbf{x}$ [G]. For discrete data, use central differences or analytical derivatives of the interpolation function (e.g., trilinear) [G]. Identify candidate critical points where $\|\nabla f(\mathbf{x})\| < \epsilon$ for a small threshold $\epsilon$ [G].
2. **Hessian Computation**: Compute the Hessian matrix $H_f(\mathbf{x})$ at candidate points [G]. The entries are defined as $H_f(\mathbf{x})_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}$ [G].
3. **Eigenvalue Decomposition**: Compute the eigenvalues $\lambda_1, \lambda_2, \dots, \lambda_d$ of $H_f(\mathbf{x})$ [G]. Since $H_f$ is symmetric, eigenvalues are guaranteed to be real [G].
4. **Classification (Non-Singular Case)**: If the Hessian is non-singular (no eigenvalue is zero):
   - **Maximum**: All eigenvalues are negative ($\lambda_i < 0 \quad \forall i$) [S1, unofficial].
   - **Minimum**: All eigenvalues are positive ($\lambda_i > 0 \quad \forall i$) [S1, unofficial].
   - **Saddle**: Eigenvalues have mixed signs (some positive, some negative) [S1, unofficial].
5. **Classification (Singular/Flat Case)**: If the Hessian is singular (at least one $\lambda_i = 0$):
   - The point is degenerate, marking flat spots, line-like degenerate critical points, or partial plateaus [S1, unofficial].
   - For precise topological classification, use the topological definition based on connected components of the preimage [S3]:
     - Let $U$ be a neighborhood of $x$.
     - Partition the preimage of $[f(x), +\infty)$ in $U \setminus \{x\}$ into $n_p$ positive connected components $\bigcup_{i=1}^{n_p} P_i$ [S3].
     - Partition the preimage of $(-\infty, f(x))$ in $U \setminus \{x\}$ into $n_n$ negative connected components $\bigcup_{j=1}^{n_n} N_j$ [S3].
     - **Regular**: $n_p = 1, n_n = 1$, and $P_1 \neq N_1$ [S3].
     - **Minimum**: $n_p = 1, n_n = 0$ [S3].
     - **Maximum**: $n_n = 1, n_p = 0$ [S3].
     - **Saddle**: $n_p + n_n > 2$ [S3].
     - **Flat**: $n_p = 1, n_n = 1$, and $P_1 = N_1$ (all points in $U$ have value $f(x)$) [S3].
     - Note: Cases $n_p=2, n_n=0$ or $n_p=0, n_n=2$ are impossible for $d \geq 2$ [S3].

**Parameters:**
- $\epsilon$: Numerical tolerance for gradient magnitude and eigenvalue singularity checks. Typical value: $10^{-6}$ [G].

**Pitfalls:**
- **Singular Hessians**: Critical points with singular Hessians represent degenerate cases (flat spots, plateaus) that require topological analysis rather than simple eigenvalue sign checks [S1, unofficial].
- **Discretization Artifacts**: In piecewise linear or trilinear fields, maxima and minima can only occur at cell vertices. If two vertices connected by an edge have the same function value, the entire edge can represent an extremum or a saddle [S3].
- **Precision**: Numerical noise in gradient/Hessian computation may falsely identify non-critical points as critical [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def classify_critical_point(hessian_matrix, epsilon=1e-6):
    """
    Classifies a critical point based on Hessian eigenvalues.
    Returns: 'maximum', 'minimum', 'saddle', or 'degenerate'.
    """
    # Compute eigenvalues of symmetric matrix using standard numerical linear algebra (e.g., QR iteration) [G]
    eigenvalues = [0.0] * len(hessian_matrix) # [G] Standard symmetric eigensolver
    
    # Check for singularity
    is_singular = any(abs(lam) < epsilon for lam in eigenvalues)
    
    if not is_singular:
        if all(lam < 0 for lam in eigenvalues):
            return 'maximum'
        elif all(lam > 0 for lam in eigenvalues):
            return 'minimum'
        else:
            return 'saddle'
    else:
        # Singular Hessian: degenerate/flat
        # Further topological analysis required for precise classification
        # (e.g., using connected components of preimage)
        return 'degenerate'
```

## Subtopics

### [Vertex Classification for Piecewise Linear Fields](22728-vertex-classification-for-piecewise-linear-fields.md)
This method classifies mesh vertices in piecewise linear ($C^0$-continuous) scalar fields as regular, maximum, minimum, or saddle points by analyzing the connectivity of an edge graph derived from the vertex's local neighborhood. It distinguishes itself from differentiable field methods (like [Critical Point Classification](14338-critical-point-classification.md)) by operating on discrete, non-differentiable data where critical points are restricted to mesh vertices, using topological connectivity rather than Hessian eigenvalues.

### Manifold Extraction
Extracts gradient flow structures connected to critical points: ascending manifolds (starting at critical point) and descending manifolds (ending at critical point) [S1, unofficial]. In 2D scalar fields, manifolds may be zero-dimensional (maxima), one-dimensional (saddle separatrices), or two-dimensional (sources) [S1, unofficial]. The Morse-Smale complex is the intersection of all ascending and descending manifolds [S1, unofficial].

### Degenerate Point Classification via Eigenvector Rotation
Classifies sectors around a degenerate point by comparing the eigenvector rotation angle $\Delta\alpha$ to the sector opening angle $\Delta\Theta$ [S2, book]. The criteria are: $\Delta\alpha = \Delta\Theta$ for radial/concentric, $\Delta\Theta - \pi/2$ for hyperbolic, and $\Delta\Theta + \pi/2$ for elliptic sectors [S2, book]. Separatrices are radial tensorlines bounding hyperbolic sectors [S2, book].

### Topological Definition of Critical Points
Provides a rigorous topological definition based on the number of connected components of the preimage of values above and below the critical point value [S3]. It handles flat regions and degenerate points where the Hessian is singular [S3].

## Operating characteristics
- **Time Complexity**: $O(N \cdot d^3)$ for $N$ sample points, where $d$ is dimensionality (due to Hessian eigenvalue decomposition) [G]. For sparse critical points, it is $O(K \cdot d^3)$ where $K$ is the number of critical points [G].
- **Memory Complexity**: $O(N \cdot d^2)$ to store Hessians if computed for all points, or $O(K \cdot d^2)$ if computed only for candidates [G].
- **Strengths**: Provides a robust topological skeleton of the scalar field; invariant to monotonic transfer function changes; handles complex structures like saddles and plateaus [G].
- **Limitations**: Computationally expensive for high-resolution volumes; sensitive to noise; degenerate points require additional topological analysis; not directly applicable to non-differentiable data without discretization-specific variants [G].
- **When to use**: When the topological structure (peaks, pits, passes) is more important than local intensity values; for simplification and feature extraction [G].
- **When not to use**: For real-time visualization of noisy data without preprocessing; when the field is not differentiable or smooth [G].

## Background
Critical point classification is adapted for scientific visualization to analyze scalar fields, with foundational work by Zomorodian [S1, unofficial] on the Morse-Smale complex. The method is widely used in volume rendering for feature-based classification and topological simplification [G].

## Sources
[S1] Multi-Field Visualization, https://kluedo.ub.rptu.de/files/2291/_diss.pdf, fetched 2026-10-27 (unofficial)
[S2] DFU, Volume 2, Scientific Visualization: Interactions, Features, Metaphors, Complete Volume, https://doi.org/10.4230/dfu.vol2.sciviz.2011, fetched 2026-10-26 (book)
[S3] Exploring Scalar Fields Using Critical Isovalues, https://escholarship.org/content/qt8h5134ht/qt8h5134ht.pdf?t=ptt27g, fetched 2026-10-27
