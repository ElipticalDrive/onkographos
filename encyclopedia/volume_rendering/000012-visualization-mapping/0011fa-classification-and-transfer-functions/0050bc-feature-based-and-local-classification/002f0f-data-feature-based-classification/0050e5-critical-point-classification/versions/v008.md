# Critical Point Classification
Also called: Hessian Eigenvalue Classification, Stationary Point Classification
## Overview
Critical Point Classification identifies and categorizes stationary points (where the gradient vanishes) in a differentiable scalar field based on Hessian eigenvalue signs [S1, unofficial]. It distinguishes itself from sibling methods like [Curvature-based Transfer Function](5452-curvature-based-transfer-function.md) by focusing on the exact locations where gradient flow originates, terminates, or passes through, rather than general curvature magnitudes for opacity mapping [G]. This method provides the foundational nodes for constructing Morse-Smale complexes and gradient flow visualizations [G].

## How it works
**Inputs:** A differentiable scalar field $f: \mathbb{R}^d \to \mathbb{R}$ (typically $d=2$ or $d=3$) [G].
**Outputs:** A classification label for each critical point $x$ (Maximum, Minimum, Saddle, Regular, or Flat) and optionally the associated ascending/descending manifolds [G].

**Data Structures:**
1.  **Gradient Field:** $\nabla f(x)$, a vector field of size $d$ [G].
2.  **Hessian Matrix:** $H_f(x)$, a $d \times d$ symmetric matrix containing second partial derivatives [G].
3.  **Eigenvalues:** $\lambda_1, \dots, \lambda_d$, the real eigenvalues of $H_f(x)$ [G].

**Steps:**

1.  **Locate Critical Points:** Find all points $x$ where the gradient is zero:
    $$ \nabla f(x) = 0 $$
    In discrete implementations, this involves solving $\nabla f(x) = 0$ numerically or identifying vertices/edges where the gradient changes sign or vanishes [S1, unofficial].

2.  **Compute Hessian:** Calculate the Hessian matrix $H_f(x)$ at the critical point $x$ [G].
    $$ H_f(x)_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} $$

3.  **Check Singularity:** Determine if $H_f(x)$ is non-singular (i.e., $\det(H_f(x)) \neq 0$) [G].
    *   If singular, the point is a **Flat** point (or degenerate critical point), representing a plateau or line-like feature [S1, unofficial]. Proceed to degenerate classification if necessary [S2, book].
    *   If non-singular, proceed to eigenvalue analysis [G].

4.  **Eigenvalue Analysis:** Compute the eigenvalues $\lambda_1, \dots, \lambda_d$ of $H_f(x)$ [G]. Classify based on signs:
    *   **Maximum:** All eigenvalues are negative ($\lambda_i < 0$ for all $i$) [S1, unofficial].
    *   **Minimum:** All eigenvalues are positive ($\lambda_i > 0$ for all $i$) [S1, unofficial].
    *   **Saddle:** Eigenvalues have mixed signs (some positive, some negative) [S1, unofficial].

    *Alternative Topological Definition (for rigorous verification):*
    Let $U$ be a neighborhood of $x$. Partition the preimage of $[F(s), +\infty)$ in $U \setminus \{x\}$ into $n_p$ positive connected components $P_i$, and the preimage of $(-\infty, F(s))$ in $U \setminus \{x\}$ into $n_n$ negative connected components $N_j$ [S3].
    *   **Regular:** $n_p = 1, n_n = 1$, and $P_1 \neq N_1$ [S3].
    *   **Minimum:** $n_p = 1, n_n = 0$ [S3].
    *   **Maximum:** $n_n = 1, n_p = 0$ [S3].
    *   **Saddle:** $n_p + n_n > 2$ [S3].
    *   **Flat:** $n_p = 1, n_n = 1$, and $P_1 = N_1$ [S3].
    *   *Note:* Cases where $n_p=2, n_n=0$ or $n_p=0, n_n=2$ are impossible for $d \geq 2$ [S3].

5.  **Manifold Extraction (Optional):** For each critical point, trace gradient lines to define:
    *   **Ascending Manifold:** Set of positions on gradient lines starting at $x$ [S1, unofficial].
    *   **Descending Manifold:** Set of positions on gradient lines ending at $x$ [S1, unofficial].
    The intersection of these manifolds forms the Morse-Smale complex [S1, unofficial].

**Pitfalls:**
*   **Singular Hessians:** Points with singular Hessians mark flat spots, representing line-like degenerate critical points or partial plateaus [S1, unofficial]. Standard eigenvalue classification fails here [G].
*   **Discrete Approximation:** In piecewise linear fields, critical points are restricted to mesh vertices, and differentiability is lost, requiring topological connectivity analysis instead of Hessian eigenvalues [S1, 22728-vertex-classification-for-piecewise-linear-fields.md, unofficial].
*   **Dimensionality:** In 2D fields, manifolds can be zero-dimensional (maxima), one-dimensional (saddle separatrices), or two-dimensional (sources) [S1, unofficial].

## Subtopics

### Manifold Extraction
Extracts gradient flow structures connected to critical points, specifically ascending manifolds (starting at the critical point) and descending manifolds (ending at the critical point) [S1, unofficial]. In 2D scalar fields, these manifolds may be zero-dimensional (the ascending manifold of a maximum is the point itself), one-dimensional (saddle separatrices), or two-dimensional (sources) [S1, unofficial]. This method is chosen when the goal is to visualize the global flow topology (Morse-Smale complex) rather than just local point classification [G].

### Degenerate Point Classification via Eigenvector Rotation
Classifies sectors around a degenerate critical point by comparing the eigenvector rotation angle $\Delta\alpha$ to the sector opening angle $\Delta\Theta$ [S2, book]. The criteria are:
*   $\Delta\alpha = \Delta\Theta$: Radial, concentric sectors.
*   $\Delta\alpha = \Delta\Theta - \pi/2$: Hyperbolic sectors.
*   $\Delta\alpha = \Delta\Theta + \pi/2$: Elliptic sectors [S2, book].
This method is used when the Hessian is singular (degenerate point) and standard eigenvalue signs are insufficient to describe the local topology [G]. Separatrices (radial tensorlines bounding hyperbolic sectors) constitute the edges of the topological graph [S2, book].

### Topological Definition of Critical Points
Uses the connectivity of positive and negative components in the neighborhood of a point to classify it, as defined by [S3]. A point $x$ is classified by counting $n_p$ (positive components of $f \geq f(x)$) and $n_n$ (negative components of $f < f(x)$) in $U \setminus \{x\}$ [S3]. This approach is robust for non-differentiable or piecewise continuous fields where Hessian computation is unstable or undefined [G]. It explicitly handles "flat" points where $P_1 = N_1$ [S3].

## Operating characteristics
**Time Complexity:** Finding critical points requires solving $\nabla f(x)=0$, which is $O(N)$ for grid-based root finding or optimization [G]. Computing the Hessian and eigenvalues is $O(d^3)$ per point, where $d$ is dimension (constant for fixed $d$) [G]. Manifold extraction involves integration along gradient lines, scaling with the number of streamlines and field resolution [G].
**Memory Complexity:** $O(N)$ to store the scalar field, gradient, and Hessian [G]. Manifold extraction requires storing trajectory data [G].
**Strengths:** Provides exact topological anchors for visualization; mathematically rigorous classification; enables construction of Morse-Smale complexes for global structure analysis [G].
**Limitations:** Sensitive to noise (gradient/Hessian estimation is unstable in noisy data); degenerate points require specialized handling; discrete fields lack differentiability, requiring alternative topological methods [S1, 22728-vertex-classification-for-piecewise-linear-fields.md, unofficial].
**When to use:** When the topological skeleton (ridges, valleys, peaks) is the primary feature of interest [G].
**When not to use:** For noisy data without smoothing; when only local intensity/opacity mapping is needed (use [Curvature-based Transfer Function](5452-curvature-based-transfer-function.md) instead) [G].

## Background
Critical point classification originates from differential topology and Morse theory. The definition of critical points as stationary points ($\nabla f = 0$) and their classification via Hessian eigenvalues is standard in mathematical analysis [S1, unofficial]. The concept of ascending and descending manifolds and the Morse-Smale complex was formalized in the context of scalar field visualization by Zomorodian [S1, Zom05, unofficial]. The topological definition using connected components of preimages provides a rigorous foundation for discrete and continuous fields alike [S3]. Degenerate point classification via eigenvector rotation extends these concepts to singular cases [S2, book].

## Sources
[S1] Multi-Field Visualization, https://kluedo.ub.rptu.de/files/2291/_diss.pdf, fetched 2026-10-27 (unofficial)
[S2] DFU, Volume 2, Scientific Visualization: Interactions, Features, Metaphors, Complete Volume, https://doi.org/10.4230/dfu.vol2.sciviz.2011, fetched 2026-10-26 (book)
[S3] Exploring Scalar Fields Using Critical Isovalues, https://escholarship.org/content/qt8h5134ht/qt8h5134ht.pdf?t=ptt27g, fetched 2026-10-27
