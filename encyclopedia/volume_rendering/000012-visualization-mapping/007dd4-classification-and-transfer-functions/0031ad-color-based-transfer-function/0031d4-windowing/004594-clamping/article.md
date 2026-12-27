# Clamping

Also called: Range Clamping, Scalar Clamping

## Overview
Clamping is a technique to handle scalar values outside the defined transfer function range by mapping them to boundary colors or black [S1]. It differs from the default behavior of mapping out-of-range values to black by instead saturating them to the boundary colors of the transfer function, ensuring that extreme values remain visible rather than disappearing into the background [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A scalar value $s$, the transfer function range $[x_1, x_2]$, the transfer function node array of size $N$, and a boolean flag `clamping_enabled` [G].
*   **Output:** A color value [G].

**Data Structures:**
The transfer function is defined by a set of nodes with positions and colors [S1]. The function range is $[x_1, x_2]$, the function has size $N$ nodes, and function values are regularly spaced between $x_1$ and $x_2$ [S1].

**Steps:**
1. Evaluate the `clamping_enabled` flag [G].
2. If `clamping_enabled` is true: map scalar values below $x_1$ to the first node color, and scalar values above $x_2$ to the last node color [S1].
3. If `clamping_enabled` is false: map scalar values outside the range $[x_1, x_2]$ to black [S1].
4. For scalar values within $[x_1, x_2]$, perform standard interpolation between the surrounding nodes [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def clamp_transfer(s, x1, x2, nodes, clamping_enabled):
    """
    s: scalar value
    x1: lower range bound
    x2: upper range bound
    nodes: list of (position, color) tuples, sorted by position, size N
    clamping_enabled: boolean
    """
    if clamping_enabled:
        if s < x1:
            return nodes[0].color
        elif s > x2:
            return nodes[-1].color
        else:
            # Perform standard interpolation between surrounding nodes [G]
            return standard_interpolation(s, nodes)
    else:
        if s < x1 or s > x2:
            return (0.0, 0.0, 0.0, 0.0)
        else:
            # Perform standard interpolation between surrounding nodes [G]
            return standard_interpolation(s, nodes)

def standard_interpolation(s, nodes):
    # Find surrounding nodes and interpolate linearly [G]
    i = 0
    while i < len(nodes) - 1 and nodes[i+1].pos < s:
        i += 1
    if i >= len(nodes) - 1:
        return nodes[-1].color
    p0, c0 = nodes[i]
    p1, c1 = nodes[i+1]
    t = (s - p0) / (p1 - p0) if p1 != p0 else 0.0
    return c0 + t * (c1 - c0)
```

**Edge Cases and Pitfalls:**
Not given in the sources.

## Subtopics

### [Sigmoid Clamping](13010-sigmoid-clamping.md)
Sigmoid Clamping smooths and clips scalar objective function values to the range $[0, 1]$. It differs from hard [Clamping](11530-clamping.md) by using a sigmoidal transition near the boundaries to preserve differentiability for optimization.

## Operating characteristics
Not given in the sources.

## Background
Clamping is implemented as a standard feature in visualization libraries such as VTK (Visualization Toolkit), specifically in `vtkColorTransferFunction` [S1].

## Sources
[S1] vtkColorTransferFunctions, http://www.vtk.org/doc/nightly/html/classvtkColorTransferFunction.html, fetched 2026-10-29
