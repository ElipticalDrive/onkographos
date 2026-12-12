# Discrete Color Table Lookup

Also called: Discrete LUT, Index-based Color Lookup, L(d), Linear Interpolation Lookup, Linear TF, Linear Transfer Function

## Overview
Discrete Color Table Lookup maps volumetric scalar data values to color and opacity using a user-defined lookup table [S1, unofficial]. The user specifies a minimum and maximum data value that correspond to the first and last entries of the table, respectively, with linear interpolation applied between these bounds [S1, unofficial].

## How it works
**Inputs:**
- `dataValue`: The scalar value of the current voxel or sample point [G].
- `minValue`: The minimum data value in the volume (maps to index 0) [S1, unofficial].
- `maxValue`: The maximum data value in the volume (maps to the last index) [S1, unofficial].
- `colorTable`: An array of size $N$ containing color and opacity entries [S1, unofficial].

**Outputs:**
- `color`: The RGBA color corresponding to `dataValue` [S1, unofficial].
- `opacity`: The opacity corresponding to `dataValue` [S1, unofficial].

**Data Structures:**
- `colorTable`: Array of size $N$. Each element stores color and opacity values [S1, unofficial].

**Steps:**
1. Calculate the step size between table entries: $step = \frac{maxValue - minValue}{N - 1}$ [S2, unofficial].
2. Round the input `dataValue` to the nearest step boundary: $value_{rounded} = \text{round}\left(\frac{dataValue}{step}\right) \cdot step$ [S2, unofficial].
3. Calculate the integer index into the table: $index = \left\lfloor \frac{-minValue + value_{rounded}}{step} \right\rfloor$ [S2, unofficial].
4. Return `colorTable[index]` if $0 \le index < N$, else return `null` [S2, unofficial].

**Formulas:**
- $step = \frac{maxValue - minValue}{N - 1}$
- $value_{rounded} = \text{round}\left(\frac{dataValue}{step}\right) \cdot step$
- $index = \left\lfloor \frac{-minValue + value_{rounded}}{step} \right\rfloor$
Where $N$ is the length of `colorTable`, `round()` rounds to the nearest integer, and $\lfloor \cdot \rfloor$ denotes the floor function.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def discrete_color_table_lookup(data_value, min_value, max_value, color_table):
    n = len(color_table)
    if n < 2:
        return None

    step = (max_value - min_value) / (n - 1)
    if step == 0:
        return color_table[0]

    value_rounded = round(data_value / step) * step
    index = math.floor((-min_value + value_rounded) / step)

    if 0 <= index < n:
        return color_table[index]
    else:
        return None
```

**Parameters:**
- `minValue`, `maxValue`: Define the dynamic range of the volume [S1, unofficial]. Typical values are Not given in the sources. [G]
- `colorTable`: User-defined. Size $N$ is Not given in the sources. [G]

**Edge Cases and Pitfalls:**
- **Boundaries:** Values outside `[minValue, maxValue]` map to indices outside `[0, N-1]`. The method returns `null` for out-of-bounds indices [S2, unofficial].
- **Degenerate Input:** If `minValue == maxValue`, `step` becomes 0. The implementation must handle this by returning the first (or only) table entry [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources. [G]
- **Memory Complexity:** Not given in the sources. [G]
- **Performance:** Not given in the sources. [G]
- **Strengths:** Not given in the sources. [G]
- **Limitations:** Not given in the sources. [G]
- **When to use:** Not given in the sources. [G]
- **When not to use:** Not given in the sources. [G]

## Background
The method was described as a convenient method for mapping data values to color and opacity with user-controlled parameters [S1, unofficial]. The transfer function is denoted as $L(d)$ where $d$ is the input data value [S1, unofficial]. History and development are Not given in the sources. [G]

## Sources
[S1] Analytic rendering of curvilinear volume data, https://doi.org/10.2172/10112506, fetched 2026-10-26 (unofficial)
[S2] amitukind/webgl-radar-rendering, https://github.com/amitukind/webgl-radar-rendering, fetched 2026-10-27 (unofficial)
