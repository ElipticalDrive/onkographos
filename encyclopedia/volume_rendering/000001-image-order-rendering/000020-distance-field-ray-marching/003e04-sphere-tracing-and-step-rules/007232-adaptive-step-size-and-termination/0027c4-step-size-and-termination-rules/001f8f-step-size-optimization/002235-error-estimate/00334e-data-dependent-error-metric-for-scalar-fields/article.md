# Data-Dependent Error Metric for Scalar Fields

Also called: Isovalue-Dependent Error Metric

## Overview
This method calculates a refinement error for a tetrahedral mesh element based on how close its scalar field values are to a user-specified isovalue $v_{iso}$ [S2]. It solves the problem of unnecessary computation in regions far from the isosurface by ignoring errors where the field values do not contribute to the target feature [S1]. Unlike its sibling [Mean-Square Error Metric for Scalar Fields](7137-mean-square-error-metric-for-scalar-fields.md), which sums squared differences over all sample points regardless of their proximity to the isosurface, this metric restricts refinement to regions near a specific isovalue, preventing unnecessary refinement in empty space [S1, S2].

## How it works
**Inputs:**
*   Scalar field data $F(\mathbf{x})$ defined on tetrahedra $T$ [S1, S2].
*   Linear interpolation function $f(\mathbf{x})$ within each tetrahedron [S1, S2].
*   Scalar field range $[v_{min}, v_{max}]$ [S1, S2].
*   Target isovalue $v_{iso}$ [S1, S2].

**Outputs:**
*   Precomputed coefficients $\gamma_0, \gamma_1, \gamma_2$ for each tetrahedron [S1, S2].
*   Runtime error value $\mathcal{E}_s(T)$ for a given $v_{iso}$ [S1, S2].

**Data Structures:**
For each tetrahedron $T$, store three scalar coefficients:
*   $\gamma_0$: Precomputed constant term.
*   $\gamma_1$: Precomputed linear coefficient.
*   $\gamma_2$: Precomputed quadratic coefficient.
*   $|T|$: Volume of the tetrahedron (used in precomputation).

**Numbered Steps:**
1.  For each tetrahedron $T$ in the mesh, calculate its volume $|T|$ [S1, S2].
2.  Iterate over all sample points $\mathbf{x}$ within $T$ (typically vertices or integration points) [S1, S2].
3.  Compute the difference between original and interpolated values: $\Delta F(\mathbf{x}) = F(\mathbf{x}) - f(\mathbf{x})$ [S1, S2].
4.  Compute the squared difference term: $D(\mathbf{x}) = (v_\delta + F(\mathbf{x}))^2 - (v_\delta + f(\mathbf{x}))^2$ [S1, S2].
5.  Accumulate sums for $\gamma_0, \gamma_1, \gamma_2$ using the formulas below [S1, S2].
6.  Store $\gamma_0, \gamma_1, \gamma_2$ for $T$ [S1, S2].

**Formulas:**
The error metric is defined as:
$$ \mathcal{E}_s(T) = \frac{1}{|T|} \sum_{\mathbf{x} \in T} (g(v_{iso} - F(\mathbf{x})) - g(v_{iso} - f(\mathbf{x})))^2 $$
where $|T|$ is the volume of $T$, $F(\mathbf{x})$ is the original scalar field, $f(\mathbf{x})$ is the linearly interpolated value, $v_{iso}$ is the isovalue, and $g: \mathbb{R} \to \mathbb{R}$ is a weighting function satisfying: continuous, non-negative ($g \ge 0$), strictly monotonic decreasing ($g' < 0$), and no inflection point ($g'' > 0$) within $[-v_\delta, v_\delta]$ [S1, S2].

For the quadratic case $g(x) = (v_\delta - x)^2$, the error expands to a polynomial in $v_{iso}$:
$$ \mathcal{E}_s(T) = \gamma_0 + \gamma_1 v_{iso} + \gamma_2 v_{iso}^2 $$
where the coefficients are:
$$ \gamma_0 = \frac{1}{|T|} \sum_{\mathbf{x} \in T} ((v_\delta + F(\mathbf{x}))^2 - (v_\delta + f(\mathbf{x}))^2)^2 $$
$$ \gamma_1 = -\frac{4}{|T|} \sum_{\mathbf{x} \in T} ((v_\delta + F(\mathbf{x}))^2 - (v_\delta + f(\mathbf{x}))^2)(F(\mathbf{x}) - f(\mathbf{x})) $$
$$ \gamma_2 = \frac{4}{|T|} \sum_{\mathbf{x} \in T} (F(\mathbf{x}) - f(\mathbf{x}))^2 $$
Source [S1] specifies the coefficient $-4$ for $\gamma_1$, while Source [S2] lists $-2$ [S1, S2]. The algebraic expansion of $(v_\delta - x)^2$ yields $-4$ [G].

**Parameters:**
*   $v_{iso}$: User-specified isovalue for exploration [S1, S2].
*   $\beta$: Exponent parameter for $g(x)$, typically $\beta=2$ [S1, S2].
*   $v_\delta$: Field range width, $|v_{max} - v_{min}|$ [S1, S2].

**Edge Cases and Pitfalls:**
*   **Precision:** Squaring differences can lead to loss of precision if $v_\delta$ is large and $F(x) \approx f(x)$. Use double precision for precomputation [G].
*   **Boundary Conditions:** The function $g$ is defined within $[-v_\delta, v_\delta]$. Ensure $v_{iso} - F(x)$ and $v_{iso} - f(x)$ remain within this range for the monotonicity/concavity guarantees to hold [S1, S2].
*   **Source Disagreement:** The coefficient for $\gamma_1$ differs between sources. [S1] specifies $-4$, [S2] specifies $-2$. The algebraic expansion yields $-4$. The implementation should use $-4$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_tetrahedron(T, F_original, F_interpolated, v_min, v_max):
    """
    Precompute error coefficients for a tetrahedron.
    
    Args:
        T: Tetrahedron object with method volume() and vertices.
        F_original: Function or array returning original scalar field values F(x).
        F_interpolated: Function or array returning linearly interpolated values f(x).
        v_min: Minimum scalar value in the dataset.
        v_max: Maximum scalar value in the dataset.
        
    Returns:
        (gamma0, gamma1, gamma2): Precomputed coefficients.
    """
    v_delta = abs(v_max - v_min)
    volume = T.volume()
    
    sum_gamma0 = 0.0
    sum_gamma1 = 0.0
    sum_gamma2 = 0.0
    
    # Iterate over sample points within the tetrahedron (typically vertices or quadrature points)
    for x in T.sample_points():
        F_x = F_original(x)
        f_x = F_interpolated(x)
        
        diff_F = F_x - f_x
        
        # Term U = (v_delta + F)^2 - (v_delta + f)^2
        term_U = (v_delta + F_x)**2 - (v_delta + f_x)**2
        
        # gamma0 term: U^2
        sum_gamma0 += term_U**2
        
        # gamma1 term: -4 * U * diff_F
        sum_gamma1 += -4.0 * term_U * diff_F
        
        # gamma2 term: 4 * diff_F^2
        sum_gamma2 += 4.0 * diff_F**2
        
    gamma0 = sum_gamma0 / volume
    gamma1 = sum_gamma1 / volume
    gamma2 = sum_gamma2 / volume
    
    return gamma0, gamma1, gamma2

def compute_error(gamma0, gamma1, gamma2, v_iso):
    """
    Compute the data-dependent error for a given isovalue.
    
    Args:
        gamma0, gamma1, gamma2: Precomputed coefficients.
        v_iso: Current isovalue.
        
    Returns:
        Error value E_s(T).
    """
    return gamma0 + gamma1 * v_iso + gamma2 * (v_iso**2)
```

## Subtopics

### [Mean-Square Error Metric for Scalar Fields](7137-mean-square-error-metric-for-scalar-fields.md)
The Mean-Square Error (EMS) metric quantifies the approximation error of a scalar field within a tetrahedron by comparing the original sampled data against a linearly interpolated approximation. It solves the problem of determining when a mesh element is sufficiently coarse for efficient rendering or extraction by providing a scalar error value per element. Unlike its parent [Data-Dependent Error Metric for Scalar Fields](6981-data-dependent-error-metric-for-scalar-fields.md), which restricts refinement to regions near a specific isovalue, EMS sums squared differences over all sample points within the tetrahedron regardless of their proximity to the isosurface, potentially causing unnecessary refinement in empty space.

## Operating characteristics
*   **Time Complexity:** Preprocessing is $O(N)$ where $N$ is the number of sample points in the tetrahedron. Runtime evaluation is $O(1)$ per tetrahedron, involving two multiplications and two additions [G].
*   **Memory Complexity:** Requires storing three additional floating-point values ($\gamma_0, \gamma_1, \gamma_2$) per tetrahedron [G].
*   **Performance:** Significantly reduces computation time for interactive visualization by avoiding refinement in regions far from the isovalue [S1, S2].
*   **Strengths:** Adapts to user-defined features; efficient precomputation allows real-time isovalue changes [S1, S2].
*   **Limitations:** Only applicable to scalar fields; requires global range $[v_{min}, v_{max}]$ for $v_\delta$; sensitive to the choice of $v_{iso}$ [G].
*   **When to use:** Interactive exploration of scalar fields where the user frequently changes the isovalue [S1, S2].
*   **When not to use:** Vector fields (no single isovalue); static visualization where precomputation overhead is not justified; fields with no clear isosurface features [G].

## Background
The method was introduced in the context of adaptive multi-valued volume data visualization [S1, S2]. It addresses the inefficiency of uniform refinement by focusing computational resources on regions relevant to the user's current view of the data [S1, S2]. The approach relies on the observation that refinement is only necessary near the isosurface defined by $v_{iso}$ [S1, S2].

## Sources
[S1] Adaptive Multi-Valued Volume Data Visualization using Data-Dependent Error Metrics, https://doi.org/10.2316/journal.205.2005.2.205-4291, fetched 2026-10-26
[S2] Adaptive Multi-valued Volume Data Visualization Using ..., https://web.cs.ucdavis.edu/~hamann/GrayLinsenHamannJoy2003.pdf, fetched 2026-10-27
