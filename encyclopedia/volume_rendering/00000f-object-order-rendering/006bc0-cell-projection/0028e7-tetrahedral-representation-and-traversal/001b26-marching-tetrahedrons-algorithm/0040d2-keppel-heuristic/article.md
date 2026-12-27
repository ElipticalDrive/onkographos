# Keppel Heuristic
Also called: Keppel Tetrahedron Method
## Overview
The Keppel Heuristic is a contour tiling method that determines the next vertex in a triangulated surface between parallel contour lines by comparing the volumes of constructed tetrahedra [S1, unofficial]. It distinguishes itself from area- or span-based heuristics by relying exclusively on tetrahedral volume comparisons [S1, unofficial].
## How it works
The method determines the connectivity between two contour segments by evaluating the volume of tetrahedra formed by contour points and interior reference points [S1, unofficial].

**Inputs and Outputs:**
- Input: Two parallel contour segments with vertices $V_{i,j}$, $V_{i,j+1}$, $V_{i+1,j}$, and $V_{i+1,j+1}$, along with interior reference points $O_p$ and $O_q$ [S1, unofficial].
- Output: The selection of the next vertex in the tiling sequence, either $V_{i,j+1}$ or $V_{i+1,j}$ [S1, unofficial].

**Data Structures:**
- Contour vertices: Points $P_j, Q_i, Q_{i+1}, Q_{j+1}$ representing the current and adjacent vertices on the contour lines [S1, unofficial].
- Interior points: Extra points $O_p$ and $O_q$ located strictly inside the contours [S1, unofficial].

**Steps:**
1. Identify the current vertex pair on the contour grid, denoted as $V_{i,j}$ [S1, unofficial].
2. Construct a vertical tetrahedron using points $P_j, Q_i, Q_{i+1}$ and the interior point $O_p$ [S1, unofficial].
3. Construct a horizontal tetrahedron using points $P_j, Q_{j+1}, Q_i$ and the interior point $O_q$ [S1, unofficial].
4. Calculate the volume of the vertical tetrahedron, $T_{i,j}^v$ [S1, unofficial].
5. Calculate the volume of the horizontal tetrahedron, $T_{i,j}^h$ [S1, unofficial].
6. Compare the volumes: if $T_{i,j}^v > T_{i,j}^h$, consider the next vertex $V_{i,j+1}$; otherwise, mark the arc and consider the vertex $V_{i+1,j}$ [S1, unofficial].

**Formulas:**
The volume of a tetrahedron defined by vertices $A, B, C, D$ is computed as [G]:
$$ V = \frac{1}{6} | (\vec{B}-\vec{A}) \cdot ((\vec{C}-\vec{A}) \times (\vec{D}-\vec{A})) | $$
The specific volumes for the heuristic are [S1, unofficial]:
$$ T_{i,j}^v = f(P_j, Q_i, Q_{i+1}, O_p) $$
$$ T_{i,j}^h = f(P_j, Q_{j+1}, Q_i, O_q) $$
where $f$ denotes the tetrahedron volume function [G].

**Parameters:**
- Interior points $O_p, O_q$: Their exact positions are not specified in the sources, other than being interior to the contours [S1, unofficial].

**Edge Cases and Pitfalls:**
- The calculation must be performed on a series of convex or concave parts, requiring significant pre-processing to decompose the contour geometry appropriately [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def keppel_heuristic(P_j, Q_i, Q_i_plus_1, Q_j_plus_1, O_p, O_q):
    """
    Determines the next vertex in contour tiling based on tetrahedron volumes.
    Returns 'next_j' for V_{i,j+1} or 'next_i' for V_{i+1,j}.
    """
    def sub(u, v):
        return (u[0]-v[0], u[1]-v[1], u[2]-v[2])
    def cross(u, v):
        return (u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0])
    def dot(u, v):
        return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]
    def volume(A, B, C, D):
        return abs(dot(sub(B, A), cross(sub(C, A), sub(D, A)))) / 6.0
    T_v = volume(P_j, Q_i, Q_i_plus_1, O_p)
    T_h = volume(P_j, Q_j_plus_1, Q_i, O_q)
    if T_v > T_h:
        return 'next_j'  # Select V_{i,j+1}
    else:
        return 'next_i'  # Select V_{i+1,j}
```
## Subtopics

### [Planar Contour Tiling](10346-planar-contour-tiling.md)
Planar Contour Tiling is a deterministic method for generating a triangulated surface between two parallel contour lines by strictly defining triangle segments, or "tiles," that connect the contours. It solves the geometric problem of joining triangle sections between contours by enforcing topological consistency rules, distinguishing itself from heuristic approaches by relying on exact graph-theoretic constraints rather than cost minimization.

## Operating characteristics
- Time Complexity: Not given in the sources.
- Memory Complexity: Not specified, though the method requires significant pre-processing to decompose contours into convex or concave parts and stores contour segments [S1, unofficial].
- Strengths: Relies on geometric volume properties to determine connectivity [S1, unofficial].
- Limitations: Requires significant pre-processing to decompose contour geometry into convex or concave parts before calculation [S1, unofficial].
- When to use: Not given in the sources.

## Background
The Keppel Heuristic was described by Keppel as detailed in [GD82] [S1, unofficial]. It is one of the major heuristic methods for contour tiling, alongside methods by Fuchs and Christianson [S1, unofficial].

## Sources
[S1] An Overview of Rendering from Volume Data --- including Surface and Volume Rendering, https://core.ac.uk/download/63614.pdf, fetched 2026-10-30 (unofficial)
