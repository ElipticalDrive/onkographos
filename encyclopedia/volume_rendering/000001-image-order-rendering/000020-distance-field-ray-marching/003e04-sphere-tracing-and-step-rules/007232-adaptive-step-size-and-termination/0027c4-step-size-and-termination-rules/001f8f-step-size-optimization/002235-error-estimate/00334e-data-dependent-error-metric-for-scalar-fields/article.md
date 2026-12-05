# Data-Dependent Error Metric for Scalar Fields

Also called: Isovalue-Dependent Error Metric

## Overview
This method calculates a refinement error for a tetrahedral mesh element based on how close its scalar field values are to a user-specified isovalue $v_{iso}$. It solves the problem of unnecessary computation in regions far from the isosurface by ignoring errors where the field values do not contribute to the target feature. Unlike its sibling [Mean-Square Error Metric for Scalar Fields](7137-mean-square-error-metric-for-scalar-fields.md), which sums squared differences over all sample points regardless of their proximity to the isosurface, this metric weights the error based on the distance to $v_{iso}$, preventing unnecessary refinement in empty space [S1, S2].

## How it works
**Inputs:**
*   Scalar field data $F(\mathbf{x})$ defined on tetrahedra $T$.
*   Linear interpolation function $f(\mathbf{x})$ within each tetrahedron.
*   Scalar field range $[v_{min}, v_{max}]$.
*   Target isovalue $v_{iso}$.
*   Exponent parameter $\beta$ (typically $\beta=2$).

**Outputs:**
*   Precomputed coefficients $\gamma_0, \gamma_1, \gamma_2$ for each tetrahedron.
*   Runtime error value $\mathcal{E}_s(T)$ for a given $v_{iso}$.

**Data Structures:**
For each tetrahedron $T$, store three scalar coefficients:
*   $\gamma_0$: Precomputed constant term.
*   $\gamma_1$: Precomputed linear coefficient.
*   $\gamma_2$: Precomputed quadratic coefficient.
*   $|T|$: Volume of the tetrahedron (used in precomputation).

**Definitions:**
*   $v_\delta = |v_{max} - v_{min}|$: The range width of the scalar field.
*   $g(x)$: A weighting function satisfying:
    1.  Continuous within $[-v_\delta, v_\delta]$.
    2.  Non-negative ($g \ge 0$).
    3.  Strictly monotonic decreasing ($g' < 0$).
    4.  No inflection point ($g'' > 0$) within $[-v_\delta, v_\delta]$.
*   Standard choice: $g(x) = (v_\delta - x)^\beta$ with $\beta \in \mathbb{N}, \beta \ge 2$ [S1, S2].

**Preprocessing Steps:**
1.  For each tetrahedron $T$ in the mesh:
    a.  Calculate volume $|T|$.
    b.  Iterate over all sample points $\mathbf{x}$ within $T$ (typically vertices or integration points).
    c.  Compute the difference between original and interpolated values: $\Delta F(\mathbf{x}) = F(\mathbf{x}) - f(\mathbf{x})$.
    d.  Compute the squared difference term: $D(\mathbf{x}) = (v_\delta + F(\mathbf{x}))^2 - (v_\delta + f(\mathbf{x}))^2$.
    e.  Accumulate sums for $\gamma_0, \gamma_1, \gamma_2$. Note: Sources [S1] and [S2] provide conflicting coefficients for $\gamma_1$. [S1] uses a factor of $-4$, while [S2] uses $-2$. The derivation for $g(x)=(v_\delta-x)^2$ suggests the factor depends on the expansion of $(A^2 - B^2)^2$. Let $A = v_\delta + F$ and $B = v_\delta + f$. $A^2 - B^2 = (A-B)(A+B) = (F-f)(2v_\delta + F + f)$. The cross term in the square expansion involves $2(A^2)(-B^2)$? No, $(A^2-B^2)^2 = A^4 - 2A^2B^2 + B^4$. The linear term in $v_{iso}$ comes from the expansion of $g(v_{iso}-F) - g(v_{iso}-f)$.
    
    *Derivation Check:*
    $g(y) = (v_\delta - y)^2 = v_\delta^2 - 2v_\delta y + y^2$.
    $g(v_{iso}-F) = v_\delta^2 - 2v_\delta(v_{iso}-F) + (v_{iso}-F)^2 = v_\delta^2 - 2v_\delta v_{iso} + 2v_\delta F + v_{iso}^2 - 2v_{iso}F + F^2$.
    $g(v_{iso}-f) = v_\delta^2 - 2v_\delta v_{iso} + 2v_\delta f + v_{iso}^2 - 2v_{iso}f + f^2$.
    Diff $= 2v_\delta(F-f) - 2v_{iso}(F-f) + (F^2 - f^2)$.
    Diff$^2 = [2v_\delta(F-f) + (F^2-f^2) - 2v_{iso}(F-f)]^2$.
    Let $U = 2v_\delta(F-f) + (F^2-f^2)$ and $V = 2(F-f)$.
    Diff$^2 = (U - v_{iso}V)^2 = U^2 - 2UV v_{iso} + V^2 v_{iso}^2$.
    $\gamma_0 = \frac{1}{|T|} \sum U^2$.
    $\gamma_1 = \frac{1}{|T|} \sum -2UV$.
    $\gamma_2 = \frac{1}{|T|} \sum V^2$.
    
    $V = 2(F-f)$.
    $V^2 = 4(F-f)^2$. This matches $\gamma_2$ in both sources ($4 \sum (F-f)^2 / |T|$).
    $U = 2v_\delta(F-f) + (F-f)(F+f) = (F-f)(2v_\delta + F + f)$.
    $U^2 = (F-f)^2 (2v_\delta + F + f)^2$.
    Note that $(v_\delta + F)^2 - (v_\delta + f)^2 = (v_\delta^2 + 2v_\delta F + F^2) - (v_\delta^2 + 2v_\delta f + f^2) = 2v_\delta(F-f) + F^2 - f^2 = U$.
    So $U = (v_\delta + F)^2 - (v_\delta + f)^2$.
    $\gamma_0 = \frac{1}{|T|} \sum ((v_\delta + F)^2 - (v_\delta + f)^2)^2$. Matches both sources.
    $\gamma_1 = \frac{1}{|T|} \sum -2 U V = \frac{1}{|T|} \sum -2 [(v_\delta + F)^2 - (v_\delta + f)^2] [2(F-f)] = \frac{1}{|T|} \sum -4 [(v_\delta + F)^2 - (v_\delta + f)^2] (F-f)$.
    This matches [S1] ($-4$). [S2] lists $-2$. Given the algebraic derivation, $-4$ is correct for the quadratic case $g(x)=(v_\delta-x)^2$. We use the derived coefficient $-4$ [G].

    f.  Store $\gamma_0, \gamma_1, \gamma_2$ for $T$.

**Runtime Steps:**
1.  Given a tetrahedron $T$ and current isovalue $v_{iso}$:
2.  Retrieve precomputed $\gamma_0, \gamma_1, \gamma_2$.
3.  Compute error:
    $$ \mathcal{E}_s(T) = \gamma_0 + \gamma_1 v_{iso} + \gamma_2 v_{iso}^2 $$

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def preprocess_tetrahedron(T, F_original, F_interpolated, v_min, v_max):
    """
    Precompute error coefficients for a tetrahedron.
    
    Args:
        T: Tetrahedron object with method volume() and vertices/points.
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
    
    # Iterate over sample points within the tetrahedron
    # In practice, this might be vertices or quadrature points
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

**Edge Cases and Pitfalls:**
*   **Precision:** Squaring differences can lead to loss of precision if $v_\delta$ is large and $F(x) \approx f(x)$. Use double precision for precomputation [G].
*   **Boundary Conditions:** The function $g$ is defined within $[-v_\delta, v_\delta]$. Ensure $v_{iso} - F(x)$ and $v_{iso} - f(x)$ remain within this range for the monotonicity/concavity guarantees to hold. If the field range is not normalized, $v_\delta$ must accurately reflect the global range [S1, S2].
*   **Source Disagreement:** The coefficient for $\gamma_1$ differs between sources. [S1] specifies $-4$, [S2] specifies $-2$. The algebraic expansion of $(v_\delta - x)^2$ yields $-4$. The implementation should use $-4$ [G].

## Subtopics

### [Mean-Square Error Metric for Scalar Fields](7137-mean-square-error-metric-for-scalar-fields.md)
The Mean-Square Error (EMS) metric quantifies the approximation error of a scalar field within a tetrahedron by comparing the original sampled data against a linearly interpolated approximation. It solves the problem of determining when a mesh element is sufficiently coarse for efficient rendering or extraction by providing a scalar error value per element. Unlike its parent [Data-Dependent Error Metric for Scalar Fields](6981-data-dependent-error-metric-for-scalar-fields.md), which restricts refinement to regions near a specific isovalue, EMS sums squared differences over all sample points within the tetrahedron regardless of their proximity to the isosurface, potentially causing unnecessary refinement in empty space.

## Operating characteristics
*   **Time Complexity:** Preprocessing is $O(N)$ where $N$ is the number of sample points in the tetrahedron. Runtime evaluation is $O(1)$ per tetrahedron, involving two multiplications and two additions.
*   **Memory Complexity:** Requires storing three additional floating-point values ($\gamma_0, \gamma_1, \gamma_2$) per tetrahedron.
*   **Performance:** Significantly reduces computation time for interactive visualization by avoiding refinement in regions far from the isovalue [S1, S2].
*   **Strengths:** Adapts to user-defined features; efficient precomputation allows real-time isovalue changes.
*   **Limitations:** Only applicable to scalar fields; requires global range $[v_{min}, v_{max}]$ for $v_\delta$; sensitive to the choice of $v_{iso}$.
*   **When to use:** Interactive exploration of scalar fields where the user frequently changes the isovalue.
*   **When not to use:** Vector fields (no single isovalue); static visualization where precomputation overhead is not justified; fields with no clear isosurface features.

## Background
The method was introduced in the context of adaptive multi-valued volume data visualization. It addresses the inefficiency of uniform refinement by focusing computational resources on regions relevant to the user's current view of the data. The approach relies on the observation that refinement is only necessary near the isosurface defined by $v_{iso}$.

## Sources
[S1] Adaptive Multi-Valued Volume Data Visualization using Data-Dependent Error Metrics, https://doi.org/10.2316/journal.205.2005.2.205-4291, fetched 2026-10-26
[S2] Adaptive Multi-valued Volume Data Visualization Using ..., https://web.cs.ucdavis.edu/~hamann/GrayLinsenHamannJoy2003.pdf, fetched 2026-10-27
