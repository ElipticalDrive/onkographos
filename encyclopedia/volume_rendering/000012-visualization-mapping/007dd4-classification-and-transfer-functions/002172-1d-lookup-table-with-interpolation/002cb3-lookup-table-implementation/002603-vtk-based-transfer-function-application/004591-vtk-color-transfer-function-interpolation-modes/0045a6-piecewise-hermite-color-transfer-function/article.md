# Piecewise Hermite Color Transfer Function

Also called: VTK color mapping, vtkColorTransferFunction interpolation

## Overview
The Piecewise Hermite Color Transfer Function is a method for mapping scalar values to RGB colors using modified piecewise Hermite interpolation within a specified color space [S1]. It solves the problem of defining smooth, perceptually controlled color gradients between user-defined nodes, supporting interpolation ranging from piecewise constant to piecewise linear [S1]. It is distinguished from its sibling [Piecewise Linear Color Transfer Function](11524-piecewise-linear-color-transfer-function.md) by the inclusion of `midpoint` and `sharpness` parameters, which allow for non-linear blending curves that can "squish" the transition or shift the average color location within an interval [S1].

## How it works
**Inputs and Outputs**
*   **Input:** A scalar value $x$ (double) [S1].
*   **Output:** An RGB color triplet $(R, G, B)$ with components in the range $[0, 1]$ [S1].
*   **Configuration:** A set of nodes defining the transfer function, interpolation parameters (`midpoint`, `sharpness`), color space, scale, and boundary handling flags [S1].

**Data Structures**
The nodes are stored in an interleaved double array [S1]. For $n$ nodes, the memory layout is:
$$ [X_1, R_1, G_1, B_1, X_2, R_2, G_2, B_2, \dots, X_n, R_n, G_n, B_n] $$
where $X_i$ is the scalar position and $R_i, G_i, B_i$ are the color components for the $i$-th node [S1].

**Numbered Steps**
1.  **NaN Check:** If the input scalar $x$ is NaN, return `nanColor` (or `nanColorRGBA` if alpha is required) [S1].
2.  **Scale Transformation:** If `scale` is `logarithmic`, transform $x$ to $x' = \log_{10}(x)$; otherwise, $x' = x$ [S1].
3.  **Boundary Handling:** If $x' < X_{min}$: if `useBelowRangeColor` is true, return `belowRangeColor`; otherwise, if `clamping` is true, return the color of the nearest boundary node $(R_1, G_1, B_1)$ [S1]. If $x' > X_{max}$: if `useAboveRangeColor` is true, return `aboveRangeColor`; otherwise, if `clamping` is true, return the color of the nearest boundary node $(R_n, G_n, B_n)$ [S1].
4.  **Interval Selection:** Locate the interval $[X_i, X_{i+1}]$ such that $X_i \le x' \le X_{i+1}$ [S1].
5.  **Normalization:** Compute the normalized distance $t$ within the interval:
    $$ t = \frac{x' - X_i}{X_{i+1} - X_i} $$
    [S1].
6.  **Hermite Interpolation:** Evaluate the modified piecewise Hermite basis functions using $t$, `midpoint` ($m$), and `sharpness` ($s$) to compute the blending weights [S1]. Interpolation is performed directly in the coordinates of the selected `colorSpace` [G].
7.  **Return:** Return the final $(R, G, B)$ triplet [S1].

**Formulas**
*   $t = \frac{x' - X_i}{X_{i+1} - X_i}$: Normalized distance within the interval [S1].
*   $C_{interp} = H_0(t) C_i + H_1(t) C_{i+1}$: Blending equation for color coordinates [S1].
*   $x' = \log_{10}(x)$: Logarithmic scale transformation [S1].
*   The exact mathematical definition of the modified Hermite basis functions $H_0(t)$ and $H_1(t)$ is not provided in the sources [S1].

**Parameters**
*   **midpoint:** A normalized distance $m \in [0, 1]$ between two bounding nodes. It specifies the exact location along the interval where the interpolated color reaches the arithmetic average of the two bounding node colors [S1].
*   **sharpness:** A control parameter $s$ that adjusts the interpolation curve. Higher values "squish" the Hermite basis function, creating more abrupt transitions; lower values create smoother transitions [S1].
*   **colorSpace:** Enum specifying the interpolation domain. Supported values are `RGB`, `HSV`, `CIELAB`, `PROLAB`, `Diverging`, and `Step` [S1].
*   **scale:** Enum specifying the scalar mapping domain. Supported values are `linear` and `logarithmic` (`log10`) [S1].
*   **clamping:** Boolean flag. When enabled, scalar values outside the defined node range are clamped to the color of the nearest boundary node [S1].
*   **belowRangeColor / aboveRangeColor:** RGB triplets assigned to scalars falling strictly below or above the minimum/maximum node $X$ values. Controlled by `useBelowRangeColor` and `useAboveRangeColor` boolean flags [S1].
*   **nanColor / nanOpacity:** RGBA color and opacity values returned when the input scalar is NaN. Alpha is only supported for NaN handling via the `NanColorRGBA` feature [S1].

**Edge Cases and Pitfalls**
*   **Alpha Channel:** Alpha channel interpolation is not supported for standard color transfer. Transparency is strictly limited to the NaN color override feature [S1].
*   **Precision:** The use of `log10` requires handling of non-positive inputs carefully to avoid domain errors [G].
*   **Degenerate Input:** Not given in the sources [S1].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def piecewise_hermite_color_transfer(x, nodes_flat, params):
    """
    x: scalar value to map
    nodes_flat: interleaved list/array [X1, R1, G1, B1, X2, R2, G2, B2, ..., Xn, Rn, Gn, Bn]
    params: dict containing 'midpoint', 'sharpness', 'colorSpace', 'scale', 
            'clamping', 'belowRangeColor', 'aboveRangeColor', 'useBelowRangeColor', 
            'useAboveRangeColor', 'nanColor'
    """
    # 1. NaN Check
    if math.isnan(x):
        return params['nanColor']

    # 2. Scale Transformation
    if params['scale'] == 'logarithmic':
        if x <= 0:
            x_scaled = -math.inf
        else:
            x_scaled = math.log10(x)
    else:
        x_scaled = x

    # Parse interleaved layout
    n = len(nodes_flat) // 4
    if n == 0:
        return (0.0, 0.0, 0.0)

    X_min = nodes_flat[0]
    X_max = nodes_flat[4 * (n - 1)]

    # 3. Boundary Handling
    if x_scaled < X_min:
        if params['useBelowRangeColor']:
            return params['belowRangeColor']
        elif params['clamping']:
            return (nodes_flat[1], nodes_flat[2], nodes_flat[3])
        else:
            return (nodes_flat[1], nodes_flat[2], nodes_flat[3])

    if x_scaled > X_max:
        if params['useAboveRangeColor']:
            return params['aboveRangeColor']
        elif params['clamping']:
            idx = 4 * (n - 1)
            return (nodes_flat[idx + 1], nodes_flat[idx + 2], nodes_flat[idx + 3])
        else:
            idx = 4 * (n - 1)
            return (nodes_flat[idx + 1], nodes_flat[idx + 2], nodes_flat[idx + 3])

    # 4. Interval Selection
    i = 0
    for j in range(n - 1):
        if nodes_flat[4 * j] <= x_scaled <= nodes_flat[4 * (j + 1)]:
            i = j
            break
    else:
        i = n - 2

    X_i = nodes_flat[4 * i]
    R_i, G_i, B_i = nodes_flat[4 * i + 1], nodes_flat[4 * i + 2], nodes_flat[4 * i + 3]
    X_ip1 = nodes_flat[4 * (i + 1)]
    R_ip1, G_ip1, B_ip1 = nodes_flat[4 * (i + 1) + 1], nodes_flat[4 * (i + 1) + 2], nodes_flat[4 * (i + 1) + 3]

    # 5. Normalization
    denom = X_ip1 - X_i
    t = 0.0 if denom == 0 else (x_scaled - X_i) / denom

    # 6. Hermite Interpolation
    m = params['midpoint']
    s = params['sharpness']
    
    # Modified Hermite basis implementation [G]
    # Exact formula not provided in sources [S1]
    t_shifted = (t - m) / (1.0 - m)
    t_shifted = math.copysign(abs(t_shifted) ** s, t_shifted)
    t_shifted = max(0.0, min(1.0, t_shifted))
    H0 = 2 * t_shifted**3 - 3 * t_shifted**2 + 1
    H1 = -2 * t_shifted**3 + 3 * t_shifted**2
    
    # Interpolate in target color space [G]
    if params['colorSpace'] == 'RGB':
        C_i = [R_i, G_i, B_i]
        C_ip1 = [R_ip1, G_ip1, B_ip1]
    else:
        C_i = rgb_to_color_space([R_i, G_i, B_i], params['colorSpace'])
        C_ip1 = rgb_to_color_space([R_ip1, G_ip1, B_ip1], params['colorSpace'])
        
    C_interp = [H0 * C_i[k] + H1 * C_ip1[k] for k in range(3)]

    # Convert back to RGB if necessary [G]
    if params['colorSpace'] == 'RGB':
        R, G, B = C_interp
    else:
        R, G, B = color_space_to_rgb(C_interp, params['colorSpace'])

    # Clamp to valid range [G]
    R = max(0.0, min(1.0, R))
    G = max(0.0, min(1.0, G))
    B = max(0.0, min(1.0, B))

    return (R, G, B)

def rgb_to_color_space(rgb, space):
    """Standard conversion helper [G]. Sources do not specify formulas for CIELAB, PROLAB, Diverging, or Step [S1]."""
    if space == 'HSV':
        r, g, b = rgb
        max_c = max(r, g, b)
        min_c = min(r, g, b)
        diff = max_c - min_c
        if diff == 0:
            h = 0.0
        elif max_c == r:
            h = 60.0 * (((g - b) / diff) % 6)
        elif max_c == g:
            h = 60.0 * (((b - r) / diff) + 2)
        else:
            h = 60.0 * (((r - g) / diff) + 4)
        s = 0.0 if max_c == 0 else diff / max_c
        v = max_c
        return [h, s, v]
    return rgb

def color_space_to_rgb(c, space):
    """Standard conversion helper [G]. Sources do not specify formulas for CIELAB, PROLAB, Diverging, or Step [S1]."""
    if space == 'HSV':
        h, s, v = c
        if s == 0:
            return [v, v, v]
        h = h / 60.0
        i = int(h)
        f = h - i
        p = v * (1 - s)
        q = v * (1 - s * f)
        t = v * (1 - s * (1 - f))
        if i == 0:
            return [v, t, p]
        elif i == 1:
            return [q, v, p]
        elif i == 2:
            return [p, v, t]
        elif i == 3:
            return [p, q, v]
        elif i == 4:
            return [t, p, v]
        else:
            return [v, p, q]
    return c
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Strengths:** Provides fine-grained control over color transitions via `midpoint` and `sharpness` [S1]. Supports multiple color spaces for perceptual uniformity [G].
*   **Limitations:** Alpha is not interpolated across the range [S1]. Requires careful tuning of `midpoint` and `sharpness` for desired effects [G].
*   **When to use:** When smooth, customizable color gradients are needed, and perceptual uniformity is important (using HSV/CIELAB) [G].
*   **When not to use:** When alpha blending is required across the range, or when simple linear interpolation is sufficient [G].

## Background
The method is implemented in the Visualization Toolkit (VTK) as `vtkColorTransferFunction` [S1]. It is based on the `vtkPiecewiseFunction` class, which provides the underlying piecewise Hermite interpolation mechanism [S1]. The class was introduced as part of VTK's visualization mapping capabilities [S1].

## Sources
[S1] vtkColorTransferFunctions, http://www.vtk.org/doc/nightly/html/classvtkColorTransferFunction.html, fetched 2026-10-29
