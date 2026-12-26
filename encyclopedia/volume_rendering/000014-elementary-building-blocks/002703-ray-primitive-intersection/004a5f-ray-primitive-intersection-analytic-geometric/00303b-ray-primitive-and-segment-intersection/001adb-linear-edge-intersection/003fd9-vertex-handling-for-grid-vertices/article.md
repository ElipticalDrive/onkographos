# Vertex Handling for Grid Vertices

Also called: F >= 0 Handling, Strictly Positive Field at Vertices

## Overview
Vertex Handling for Grid Vertices resolves topological ambiguities when a scalar field's surface passes exactly through grid vertices [S1]. It establishes a deterministic sign convention by treating the field as strictly positive whenever $F \ge 0$ [S1].

## How it works
**Inputs and Outputs:**
*   Input: Scalar field values $F(v)$ at grid vertices $v$ [G].
*   Output: Boolean classification of each vertex as inside ($F < 0$) or outside ($F \ge 0$) [S1].

**Data Structures:**
*   Not given in the sources.

**Steps:**
1. For every vertex $v$ in the grid, retrieve the scalar field value $F(v)$ [G].
2. Apply the strict positive field convention: classify the vertex as outside if $F(v) \ge 0$, and inside if $F(v) < 0$ [S1].
3. Pass the resulting classifications to the edge intersection routine [Linear Edge Intersection](868-linear-edge-intersection.md) to compute exact crossing positions [G].

**Formulas:**
$$
\text{Class}(v) = \begin{cases} 
\text{Inside} & \text{if } F(v) < 0 \\
\text{Outside} & \text{if } F(v) \ge 0 
\end{cases}
$$

**Parameters:**
*   Threshold: Implicitly $0$ for zero-crossing surfaces [S1].

**Edge Cases and Pitfalls:**
*   **Vertex Passage:** When the surface passes exactly through a grid vertex, the $F \ge 0$ rule prevents double-counting or gaps by consistently assigning the vertex to the positive side [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def classify_vertex(field_value):
    """
    Classifies a vertex based on the strictly positive field convention.
    
    Args:
        field_value (float): The scalar value F(v) at the vertex.
        
    Returns:
        bool: True if the vertex is considered 'Outside' (F >= 0), False if 'Inside' (F < 0).
    """
    return field_value >= 0
```

## Subtopics

### Consistent Vertex Ordering for Facet Normals
A vertex ordering regimen to ensure consistent planar coefficients and signed area cross products for shared facets, mitigating numeric inaccuracies in nearly parallel ray/cell intersections [S2, unofficial]. Within a cell, vertices of adjacent facets are numbered in opposite directions (CW or CCW) to attain consistent vector directions [S2, unofficial]. Adjacent facets sharing a 'corner' leg also order vertices in opposite directions [S2, unofficial]. Adjacent cells are classified as 'even' and 'odd' in all three logical mesh dimensions (checkerboard pattern) [S2, unofficial]. The vertex order direction for facets of an odd cell is set opposite to that of even cells [S2, unofficial]. These directed line segments generate planar coefficients and signed area cross products for the ray-through-facet test [S2, unofficial].

## Operating characteristics
**Time and Memory Complexity:**
*   Not given in the sources.

**Measured Performance:**
*   Not given in the sources.

**Scaling:**
*   Not given in the sources.

**Strengths and Limitations:**
*   **Strengths:** Deterministic sign convention eliminates topological ambiguities at vertices [S1].
*   **Limitations:** Not given in the sources.

**When to use it:**
*   Use when extracting isosurfaces from grid-based scalar fields where vertex values may exactly match the threshold [S1].

**When not:**
*   Not given in the sources.

## Background
Origin: [S1] Isotopic approximation of implicit curves and surfaces (2004). The method is applied during isosurface extraction to resolve cases where the implicit surface passes directly through grid vertices [S1].

## Sources
[S1] Isotopic approximation of implicit curves and surfaces, https://doi.org/10.1145/1057432.1057465, fetched 2026-10-29
[S2] Ray tracing through a hexahedral mesh in HADES, https://digital.library.unt.edu/ark:/67531/metadc1413331/?q=segment tracing, fetched 2026-10-29 (unofficial)
