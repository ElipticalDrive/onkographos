# Asymptotic Decider

Also called: Nielson and Hamann decider, Nielson-Hamann Asymptotic Decider, Nielson-Hamann Face Disambiguation

## Overview
The Asymptotic Decider (AD) is a method for resolving topological ambiguities in the standard Marching Cubes algorithm by analyzing the geometry of the bilinear interpolant on ambiguous cube faces [S1, S2, S4]. It determines the correct connectivity of intersection points on faces where two diagonally opposite vertices have one sign and the other two have the opposite sign, ensuring that adjacent voxels produce a consistent, manifold mesh [S1][S7, unofficial]. Unlike the original Marching Cubes table which arbitrarily selects one of two valid triangulations for these cases, the Asymptotic Decider uses the scalar values at the vertices to shift the output for a better fit to the underlying scalar field [S7, unofficial].

## How it works
The Asymptotic Decider operates on a scalar field $f$ defined on a regular 3D grid and an isovalue $I$ [G]. It specifically targets the 12 faces of a voxel that exhibit "face ambiguity," defined as a configuration where the four vertices of the face have alternating signs relative to the isovalue (i.e., two diagonally opposite vertices are positive and the other two are negative, or vice versa) [S1][S7, unofficial].

### Data Structures
The method requires access to the scalar values at the four corners of the ambiguous face [S1]. Let the scalar values at the four vertices of a face be denoted as $V_{00}, V_{01}, V_{10}, V_{11}$, corresponding to the corners $(0,0), (0,1), (1,0), (1,1)$ in the local 2D coordinate system of the face [G].

### Algorithm Steps
1.  **Identify Ambiguous Faces**: For each face of the current voxel, check if the vertices have alternating signs [S1]. A face is ambiguous if:
    $$ (V_{00} > I \land V_{11} > I \land V_{01} < I \land V_{10} < I) \lor (V_{00} < I \land V_{11} < I \land V_{01} > I \land V_{10} > I) $$
    [S1][S7, unofficial]. Note: Strict inequality is used; vertices exactly on the isovalue are handled by the standard Marching Cubes case index logic [S5, unofficial].

2.  **Compute the Decider Value $V$**: For each ambiguous face, compute the value $V$ using the bilinear interpolant [S4]:
    $$ V = V_{00}V_{11} - V_{01}V_{10} - I(V_{00} + V_{11} - V_{01} - V_{10}) $$
    where $V_{ij}$ are the scalar values at the face corners and $I$ is the isovalue [S4].

3.  **Determine Topology**:
    *   If $V < 0$, the isocontour on the face is a rectangular hyperbola in the first and third quadrants (relative to the saddle point) [S4]. The intersection points on the edges are connected such that the top-left and bottom-right edges are linked, and the top-right and bottom-left edges are linked [S4].
    *   If $V > 0$, the isocontour is a rectangular hyperbola in the second and fourth quadrants [S4]. The intersection points are connected such that the top-left and top-right edges are linked to the bottom-left and bottom-right edges respectively (forming a "Z" or "S" shape depending on orientation) [S4].

4.  **Select Triangulation**: Use the result from Step 3 to select the appropriate sub-case from the extended Marching Cubes table [S1]. Nielson and Hamann added 11 new cases to the original 14-case table, creating subcases for original cases 3, 6, 7, 10, 12, and 13, which are the cases that exhibit face ambiguity [S1]. The sign of $V$ dictates the edge connections on the ambiguous face [S9].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def asymptotic_decider_face(v00, v01, v10, v11, isovalue):
    """
    Determines the connectivity of an ambiguous face.
    
    Args:
        v00: Scalar value at corner (0,0)
        v01: Scalar value at corner (0,1)
        v10: Scalar value at corner (1,0)
        v11: Scalar value at corner (1,1)
        isovalue: The threshold I
        
    Returns:
        int: 0 if V < 0 (hyperbola in 1st/3rd quadrants), 
             1 if V > 0 (hyperbola in 2nd/4th quadrants)
    """
    # Compute the decider value V using the bilinear interpolant formula [S4]
    V = (v00 * v11) - (v01 * v10) - isovalue * (v00 + v11 - v01 - v10)
    
    if V < 0:
        return 0 # Connect (0,0)-(1,1) and (0,1)-(1,0)
    else:
        return 1 # Connect (0,0)-(0,1) and (1,0)-(1,1) or equivalent Z-shape
```

### Parameters
*   **Isovalue ($I$)**: The scalar threshold for surface extraction [G].
*   **Vertex Values**: The scalar field values at the grid vertices [G].

### Edge Cases and Pitfalls
*   **Precision**: The calculation of $V$ involves subtraction of potentially large numbers, which can lead to floating-point precision issues [G].
*   **$V = 0$**: If $V$ is exactly zero, the saddle point lies exactly on the isovalue. This is a degenerate case. The sources do not specify a unique resolution for $V=0$, but typically it can be treated as either 0 or 1, or handled by a small epsilon comparison [G].
*   **Complexity**: Implementing the Asymptotic Decider adds considerable complexity to the Marching Cubes implementation due to the need to evaluate the decider for each face and manage the expanded case table [S6, unofficial].

## Subtopics

### [Ambiguous Face Triangulation for Regular Grid](10105-ambiguous-face-triangulation-for-regular-grid.md)
Ambiguous Face Triangulation is a technique to resolve topological ambiguity in cell triangulation when a single face has sign changes along all four edges, resulting in four vertices on that face. It sets itself apart from the parent [Asymptotic Decider](790-asymptotic-decider.md) by using a geometric connectivity rule based on face orientation to determine the triangulation, ensuring that adjacent cells fit together topologically.

### Lopes and Brodlie Extension
An extension of Natarajan's tests to all ambiguous cases of Marching Cubes [S1]. Proposed by Lopes and Brodlie in 2003 [S1].

### Asymptotic Decider Interpolant
An alternative interpolant for ambiguous faces using the Asymptotic Decider [14] to resolve ambiguity [S10, book]. It produces four triangular sections and a flat diamond in the middle [S10, book].

## Operating characteristics
*   **Time Complexity**: The Asymptotic Decider adds a constant amount of work per ambiguous face [G].
*   **Memory Complexity**: Requires storing an extended triangulation table [S1].
*   **Strengths**: Resolves face ambiguities, ensuring topological consistency across voxel boundaries [S1]. It provides a better fit to the underlying scalar field by using vertex values to determine connectivity [S7, unofficial].
*   **Limitations**: Does not resolve interior ambiguities (ambiguities within the volume of the cube), which were later addressed by Natarajan and others [S1, S2]. Adds implementation complexity [S6, unofficial].
*   **When to use**: When topological correctness of the surface mesh is critical [S1].
*   **When not to use**: When performance is the primary concern and topological errors are acceptable [S6, unofficial].

## Background
The Asymptotic Decider was proposed by Nielson and Hamann in 1991 [S1, S2][S5, S7, unofficial]. It was introduced in the paper "The Asymptotic Decider: Resolving the Ambiguity in Marching Cubes" [S5, S7, unofficial]. The method was developed to address the face ambiguities in the original Marching Cubes algorithm, which could lead to topological inconsistencies in the generated mesh [S1][S6, unofficial]. Natarajan observed in 1994 that the ambiguity problem also occurs inside the cube, leading to further extensions [S2].

## Sources
[S1] A Evolucao do Algoritmo Marching Cubes, https://doi.org/10.5540/03.2017.005.01.0107, fetched 2026-10-26
[S2] Marching Cubes algorithm, https://en.wikipedia.org/wiki/Marching_cubes, fetched 2026-10-26
[S3] Isosurface, https://en.wikipedia.org/wiki/Isosurface, fetched 2026-10-26
[S4] Topologically Accurate Dual Isosurfacing Using Ray Intersection, https://doi.org/10.20385/1860-2037/4.2007.4, fetched 2026-10-26
[S5] RobertBoettcherSF/Ada-Marching-Cubes, https://github.com/RobertBoettcherSF/Ada-Marching-Cubes, fetched 2026-10-27 (unofficial)
[S6] Procedural Generation of Voxel Worlds with Castles, https://researchcommons.waikato.ac.nz/entities/publication/70d98783-1629-43df-9d01-b973ddbb5d75, fetched 2026-10-28 (unofficial)
[S7] Resolving Ambiguities in Marching Squares - BorisTheBrave.Com, https://www.boristhebrave.com/2022/01/03/resolving-ambiguities-in-marching-squares/, fetched 2026-10-28 (unofficial)
[S8] 3.4 Pitfalls, https://kev.pulo.com.au/sv3/sv3_1999_assignment1/node15.html, fetched 2026-10-30
[S9] New metric for evaluating the accuracy of marching isosurfacing algorithms, https://doi.org/10.1145/2638404.2638484, fetched 2026-11-05
[S10] Interpolants Induced by Marching Cases, https://doi.org/10.4230/dfu.vol2.sciviz.2011.48, fetched 2026-10-26 (book)
