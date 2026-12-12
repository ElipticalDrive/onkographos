# Linear Opacity Interpolation

Also called: Grey-value based opacity mapping, Linear Opacity Transfer Function, OTF, Scalar Opacity Transfer Function, Scalar-Based Opacity Transfer Function, Seismic Volume Rendering, pokrytie

## Overview
Linear Opacity Interpolation maps scalar volume data values directly to opacity ($\alpha$) using a linear function defined by two threshold values, allowing specific intensity ranges to be rendered with controlled transparency [S3, unofficial][S5]. It differs from [Piecewise Linear Mapping and Integration](9000-piecewise-linear-mapping-and-integration.md) by restricting the opacity profile to a single linear segment between two points, whereas the parent supports multiple segments [S1, S4]. It is distinct from [Piecewise Linear Opacity Mapping with Gradient Scaling](1335-piecewise-linear-opacity-mapping-with-gradient-scaling.md) as it ignores gradient information, relying solely on scalar magnitude [G].

## How it works
**Inputs:**
- Scalar volume data value $F$ (or grey value $i$) [S1][S3, unofficial].
- Lower threshold $oa$ (or $f_{min}$) and upper threshold $ob$ (or $f_{max}$) [S3, unofficial].
- Opacity values at thresholds: $foa$ (or $\alpha_{min}$) and $fob$ (or $\alpha_{max}$) [S3, unofficial].
- Array size parameter $N$ (number of intervals) [S1, S5].

**Outputs:**
- Opacity scalar $\alpha \in [0, 1]$ [S1][S3, unofficial].

**Data Structures:**
- Pre-established linear array $O$ of size $N+1$, where each entry $O[i]$ represents the opacity for the $i$-th interval [S1, S5].
- The array is defined as:
  $$ O[i] = \alpha_{min} + \frac{\alpha_{max} - \alpha_{min}}{N} \times i, \quad 0 \leq i \leq N $$
  [S1, S5]

**Steps:**
1. **Pre-computation (Optional Array Method):**
   - Calculate step size $\Delta f = (f_{max} - f_{min}) / N$ [S1, S5].
   - Populate array $O$ using the formula above [S1, S5].
   - Map input $F$ to index $n$:
     $$ n = \begin{cases} 0 & F < f_{min} \\ (F - f_{min}) / \Delta f & f_{min} \leq F \leq f_{max} \\ N & F > f_{max} \end{cases} $$
     [S1, S5]
   - Retrieve opacity: $\alpha = O[\lfloor n \rfloor]$ [S1].

2. **Direct Linear Interpolation (Analytic Method):**
   - If $F$ is outside the range $[oa, ob]$, return $0.0$ [S3, unofficial].
   - Otherwise, compute $\alpha$ via linear interpolation:
     $$ \alpha = foa + (fob - foa) \frac{F - oa}{ob - oa} $$
     [S3, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_opacity_interpolation(F, oa, ob, foa, fob):
    """
    Calculate opacity alpha for scalar value F using linear interpolation
    between thresholds oa and ob with opacities foa and fob.
    
    Args:
        F (float): Input scalar data value.
        oa (float): Lower threshold.
        ob (float): Upper threshold.
        foa (float): Opacity at oa.
        fob (float): Opacity at ob.
        
    Returns:
        float: Opacity alpha in [0.0, 1.0].
    """
    # Edge case: Value outside range results in zero opacity
    if F < oa or F > ob:
        return 0.0
    
    # Handle degenerate case where thresholds are identical
    if ob == oa:
        return foa if F == oa else 0.0  # [G]
        
    # Linear interpolation
    alpha = foa + (fob - foa) * ((F - oa) / (ob - oa))
    
    # Clamp to valid range [0.0, 1.0] to handle precision errors [G]
    if alpha < 0.0:
        return 0.0
    if alpha > 1.0:
        return 1.0
        
    return alpha
```

**Parameters:**
- $oa, ob$: Lower and upper thresholds. Type: UINT16 or float depending on implementation [S3, unofficial].
- $foa, fob$: Opacity values at thresholds. Type: float, typically in $[0.0, 1.0]$ [S3, unofficial].
- $N$: Number of intervals in the opacity array. Typical value: Not specified [S1].

**Edge Cases and Pitfalls:**
- **Precision:** Floating-point division may introduce small errors; clamping output to $[0, 1]$ is recommended [G].
- **Boundaries:** Values exactly at $oa$ or $ob$ must map precisely to $foa$ or $fob$ respectively [S3, unofficial].
- **Degenerate Input:** If $oa = ob$, the denominator in interpolation becomes zero. This edge case is handled by returning $foa$ when $F = oa$, and $0.0$ otherwise [G].

## Subtopics

### [Bézier Curve Opacity Mapping](8485-b-zier-curve-opacity-mapping.md)
Maps scalar volume data values to opacity using a user-defined Bézier curve, allowing non-linear opacity control across a selected data range. It differs from Linear Opacity Interpolation by using smooth parametric curves instead of linear segments [Siblings]. Choose this when smooth, non-linear transitions are required.

### [Piecewise Function Scalar Opacity Transfer](12435-piecewise-function-scalar-opacity-transfer.md)
Maps scalar volume data values directly to opacity using a piecewise linear function defined by control points, allowing specific intensity ranges to be rendered transparent or opaque. It differs from Linear Opacity Interpolation by supporting arbitrary numbers of control points to create complex, non-monotonic opacity profiles. Choose this when multiple distinct opacity regions are needed.

### Non-linear Opacity Transfer Function
Uses a function of the number of voxels to be rendered to adjust transparency. Specifically, it applies a factor of $\gamma \log(m)$ where $m$ is the minimum voxel count from each of the logical $i, j, k$ dimensions in computational (not physical) space of the volume, and $\gamma$ is a user-controlled parameter [S6, unofficial]. Increasing $\gamma$ increases the overall transparency of the volume [S6, unofficial]. Choose this for dynamic opacity adjustment based on volume density [S4].

## Operating characteristics
- **Time Complexity:** $O(1)$ per sample for direct interpolation [S3, unofficial]. $O(1)$ for array lookup if precomputed [S1].
- **Memory Complexity:** $O(N)$ if using the pre-established array method [S1]. $O(1)$ for direct interpolation [S3, unofficial].
- **Performance:** Fast and simple to implement [S2, unofficial]. Suitable for real-time rendering if direct interpolation is used [S2, unofficial].
- **Strengths:** Simple to understand and implement; computationally inexpensive; effective for isolating objects with distinct scalar values [S2, unofficial][S4].
- **Limitations:** Limited to single-segment linear profiles; sensitive to threshold selection; does not account for gradients or uncertainty [S1, Siblings].
- **When to use:** When the object of interest has a grey value significantly different from the background, and a simple transparency mask is sufficient [S2, unofficial].

## Background
The method provides a basic approach for converting scalar data to opacity [S1][S2, unofficial]. It was widely used in seismic volume rendering to identify hidden structural or depositional features by making high amplitudes partially opaque and crossover amplitudes partially transparent [S4]. The array-based pre-computation approach was proposed to avoid trial-and-error coefficient modification [S1, S5].

## Sources
[S1] A volume rendering visualization method oriented to explosion field features, https://doi.org/10.1063/5.0226283, fetched 2026-10-26
[S2] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S3] besnik/parallel-volume-rendering, https://github.com/besnik/parallel-volume-rendering, fetched 2026-10-27 (unofficial)
[S4] Visualization of Geological Features Using Seismic Volume ..., https://sbgf.org.br/mysbgf/eventos/expanded_abstracts/12th_CISBGf/SBGF_3216.pdf, fetched 2026-10-28
[S5] A Volume Rendering Visualization Method Oriented to Explosion Field ..., https://www.researchsquare.com/article/rs-4492344/v1, fetched 2026-10-29
[S6] Analytic rendering of curvilinear volume data, https://doi.org/10.2172/10112506, fetched 2026-10-26 (unofficial)
