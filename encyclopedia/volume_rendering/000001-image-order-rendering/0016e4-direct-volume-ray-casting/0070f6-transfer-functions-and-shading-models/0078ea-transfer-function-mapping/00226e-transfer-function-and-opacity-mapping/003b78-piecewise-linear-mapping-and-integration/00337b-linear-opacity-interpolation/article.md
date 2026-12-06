# Linear Opacity Interpolation

Also called: Grey-value based opacity mapping, Linear Opacity Transfer Function, OTF, Scalar Opacity Transfer Function, Scalar-Based Opacity Transfer Function, Seismic Volume Rendering, pokrytie

## Overview
Linear Opacity Interpolation maps scalar volume data values to opacity ($\alpha$) using a linear relationship, typically implemented via a pre-established array or direct interpolation between two thresholds [S1][S3, unofficial][S5]. It solves the problem of converting raw scalar data (e.g., grey values, seismic amplitudes) into transparency for direct volume rendering, allowing specific data ranges to be highlighted while suppressing background noise [S2, unofficial][S4]. It differs from its siblings, such as [Piecewise Density Approximation for Reparameterized Sampling](1139-piecewise-density-approximation-for-reparameterized-sampling.md) and [Piecewise Quadratic Volume Rendering](23189-piecewise-quadratic-volume-rendering.md), by assuming a strictly linear relationship between data intensity and opacity, whereas those methods model non-linear density or quadratic opacity profiles [Siblings].

## How it works
**Inputs:**
- Scalar volume data field $F$ with global minimum $f_{min}$ and maximum $f_{max}$ [S1, S5].
- Opacity range $[\alpha_{min}, \alpha_{max}]$, typically $[0.0, 1.0]$ [S1][S3, unofficial].
- Number of intervals $N$ defining the resolution of the mapping [S1, S5].
- Thresholds $oa, ob$ (lower and upper bounds) and corresponding opacities $foa, fob$ for the interpolation range [S3, unofficial].

**Outputs:**
- Opacity value $\alpha$ for a given data value $F$ [S1][S3, unofficial].

**Data Structures:**
1. **Pre-established Array $O$**: An array of size $N+1$ storing opacity values [S1, S5].
   - Layout: $O[0 \dots N]$.
   - Content: $O[i] = \alpha_{min} + \frac{\alpha_{max} - \alpha_{min}}{N} \times i$ for $0 \leq i \leq N$ [S1, S5].
2. **Step Size $\Delta f$**: Calculated as $\Delta f = \frac{f_{max} - f_{min}}{N}$ [S1, S5].

**Steps:**
1. **Pre-computation**:
   - Calculate $\Delta f = \frac{f_{max} - f_{min}}{N}$ [S1, S5].
   - Populate array $O$ where $O[i] = \alpha_{min} + \frac{\alpha_{max} - \alpha_{min}}{N} \times i$ [S1, S5].
2. **Mapping for a data value $F$**:
   - Determine the index $n$ in the array $O$ corresponding to $F$ [S1, S5]:
     $$
     n = \begin{cases} 
     0 & F < f_{min} \\
     \lfloor \frac{F - f_{min}}{\Delta f} \rfloor & f_{min} \leq F \leq f_{max} \\
     N & F > f_{max}
     \end{cases}
     $$
     [S1, S5]
   - Retrieve opacity: $\alpha = O[n]$ [S1].
   
   *Alternative Threshold-Based Interpolation (S3):*
   If using explicit thresholds $oa, ob$ and opacities $foa, fob$:
   - If $i < oa$ or $i > ob$, return $\alpha = 0.0$ [S3, unofficial].
   - Otherwise, apply linear interpolation:
     $$
     \alpha = foa + (fob - foa) \frac{i - oa}{ob - oa}
     $$
     [S3, unofficial]

**Parameters:**
- $N$: Number of intervals. Typical value: Not specified, but defines array size $N+1$ [S1, S5].
- $oa, ob$: Lower and upper thresholds (UINT16) [S3, unofficial].
- $foa, fob$: Opacity values at thresholds (float, typically 0.0–1.0) [S3, unofficial].

**Edge Cases and Pitfalls:**
- **Clamping**: Data values outside $[f_{min}, f_{max}]$ must be clamped to indices 0 or $N$ to avoid out-of-bounds access [S1, S5].
- **Precision**: The mapping assumes linearity [S1].
- **Seismic Specifics**: In seismic volume rendering, high amplitudes are made partially opaque and crossover amplitudes partially transparent to identify hidden features [S4].
- **Division by Zero**: If $f_{max} = f_{min}$ or $ob = oa$, the denominator becomes zero; return $foa$ or $\alpha_{min}$ as a fallback [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def linear_opacity_interpolation(data_value, f_min, f_max, alpha_min, alpha_max, N, oa=None, ob=None, foa=None, fob=None):
    """
    Calculate opacity for a scalar data value using linear interpolation.
    Implements both array-based (S1, S5) and threshold-based (S3) methods.
    """
    if oa is not None and ob is not None and foa is not None and fob is not None:
        # Threshold-based interpolation (S3)
        if data_value < oa or data_value > ob:
            return 0.0
        if ob == oa:
            return foa
        return foa + (fob - foa) * (data_value - oa) / (ob - oa)
    else:
        # Array-based interpolation (S1, S5)
        if f_max == f_min:
            return alpha_min
        delta_f = (f_max - f_min) / N
        if data_value < f_min:
            n = 0
        elif data_value > f_max:
            n = N
        else:
            n = math.floor((data_value - f_min) / delta_f)
            n = max(0, min(N, n))
        return alpha_min + (alpha_max - alpha_min) * n / N
```

## Subtopics

### [Bézier Curve Opacity Mapping](8485-b-zier-curve-opacity-mapping.md)
Bézier Curve Opacity Mapping maps scalar volume data values to opacity using a user-defined Bézier curve, allowing non-linear opacity control across a selected data range. It differs from Linear Opacity Interpolation by using smooth parametric curves instead of linear segments, enabling more complex opacity profiles [Siblings]. Choose this when smooth transitions or specific curve shapes are required.

### [Piecewise Function Scalar Opacity Transfer](12435-piecewise-function-scalar-opacity-transfer.md)
Piecewise Function Scalar Opacity Transfer maps scalar volume data values directly to opacity ($\alpha$) using a piecewise linear function defined by control points, allowing specific intensity ranges to be rendered transparent or opaque. It differs from Linear Opacity Interpolation by supporting arbitrary numbers of control points to create complex, non-monotonic opacity profiles. Choose this when multiple distinct opacity regions are needed.

### Non-linear Opacity Transfer Function
Non-linear Opacity Transfer Function uses a function of the number of voxels to be rendered to control transparency, where $m$ is the minimum voxel count from each of the logical $i, j, k$ dimensions in computational space [S6, unofficial]. The parameter $m$ influences the "overall" transparency, with increasing $\gamma$ (user-controlled) increasing transparency [S6, unofficial]. Choose this for curvilinear volume data where voxel density affects visibility.

## Operating characteristics
- **Time Complexity**: $O(1)$ per sample for array lookup or direct interpolation [S1][S3, unofficial].
- **Memory Complexity**: $O(N)$ for the pre-established array $O$ [S1, S5].
- **Strengths**: Simple to implement, computationally efficient, effective for highlighting specific data ranges [S2, unofficial][S4].
- **Limitations**: Assumes linear relationship between data and opacity [S1].
- **Usage Context**: Applied in seismic volume rendering to identify hidden structural or depositional features by making high amplitudes partially opaque and crossover amplitudes partially transparent [S4].

## Background
Linear Opacity Interpolation originated as a basic method for direct volume rendering, where opacity is mapped directly from scalar data values [S1, S5]. The method is often implemented via look-up tables for efficiency [S2, unofficial]. It has been applied in seismic volume rendering to identify hidden structural or depositional features by making high amplitudes partially opaque [S4].

## Sources
[S1] A volume rendering visualization method oriented to explosion field features, https://doi.org/10.1063/5.0226283, fetched 2026-10-26
[S2] Iso-Surface Volume Rendering : speed and accuracy for medical applications, https://doi.org/10.3990/1.9789036513982, fetched 2026-10-26 (unofficial)
[S3] besnik/parallel-volume-rendering, https://github.com/besnik/parallel-volume-rendering, fetched 2026-10-27 (unofficial)
[S4] Visualization of Geological Features Using Seismic Volume ..., https://sbgf.org.br/mysbgf/eventos/expanded_abstracts/12th_CISBGf/SBGF_3216.pdf, fetched 2026-10-28
[S5] A Volume Rendering Visualization Method Oriented to Explosion Field ..., https://www.researchsquare.com/article/rs-4492344/v1, fetched 2026-10-29
[S6] Analytic rendering of curvilinear volume data, https://doi.org/10.2172/10112506, fetched 2026-10-26 (unofficial)
