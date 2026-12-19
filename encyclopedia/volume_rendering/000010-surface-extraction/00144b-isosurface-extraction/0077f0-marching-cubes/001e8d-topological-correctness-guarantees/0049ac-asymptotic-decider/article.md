# Asymptotic Decider

Also called: Nielson and Hamann decider, Nielson-Hamann Asymptotic Decider, Nielson-Hamann Face Disambiguation

## Overview
The Asymptotic Decider (AD) is a local disambiguation test used in Marching Cubes to resolve topological ambiguities on the faces of a voxel where vertex signs alternate [S1, S2]. It determines the correct connectivity of intersection points on an ambiguous face by comparing the isovalue against the saddle point value of the bilinear interpolant defined on that face [S4, S9]. Unlike the original Marching Cubes algorithm, which arbitrarily selects one of two valid triangulations for ambiguous cases, the Asymptotic Decider uses the scalar values at the vertices to select the configuration that best approximates the true zero-crossing set of the trilinear interpolant [S7, unofficial]. It specifically addresses face ambiguities, leaving interior ambiguities (saddle points within the voxel volume) to other methods such as Natarajan’s test or Marching Cubes 33 [S2][S5, unofficial].

## How it works
The Asymptotic Decider operates on a single voxel face that exhibits sign alternation [S1]. It computes a discriminant value $V$ based on the scalar values at the four corners of the face and the isovalue [S4]. This value determines whether the isosurface forms a hyperbola connecting opposite corners (diagonal 1) or the other pair of opposite corners (diagonal 2) [S4].

### Inputs and Outputs
*   **Inputs**:
    *   $I$: The isovalue scalar [S4].
    *   $T_{00}, T_{01}, T_{10}, T_{11}$: The scalar field values at the four corners of the ambiguous face. The indices $(i,j)$ correspond to the local 2D coordinates of the face corners, where $i,j \in \{0,1\}$ [S4].
*   **Outputs**:
    *   A boolean or integer flag indicating which diagonal pair of edges should be connected [G].
    *   If $V < 0$, the isocontour connects the corners $(0,0)$ and $(1,1)$ (first and third quadrants) [S4].
    *   If $V > 0$, the isocontour connects the corners $(0,1)$ and $(1,0)$ (second and fourth quadrants) [S4].

### Data Structures
The method requires access to the scalar values at the vertices of the specific face being evaluated [G]. No additional global data structures are required for the test itself, though the Marching Cubes triangulation table must be extended with subcases for the ambiguous configurations [S1].

### Algorithm Steps
1.  **Identify Ambiguous Face**: Determine if the current face has alternating signs [S1]. Specifically, if $(T_{00} > 0 \land T_{11} > 0 \land T_{01} < 0 \land T_{10} < 0)$ or $(T_{00} < 0 \land T_{11} < 0 \land T_{01} > 0 \land T_{10} > 0)$, the face is ambiguous [S7, unofficial].
2.  **Compute Discriminant $V$**: Calculate the value $V$ using the bilinear interpolation saddle point test [S4]:
    $$ V = T_{00}T_{11} - T_{01}T_{10} - I(T_{00} + T_{11} - T_{01} - T_{10}) $$
    Where:
    *   $T_{00}$ is the value at corner $(0,0)$ [S4].
    *   $T_{11}$ is the value at corner $(1,1)$ [S4].
    *   $T_{01}$ is the value at corner $(0,1)$ [S4].
    *   $T_{10}$ is the value at corner $(1,0)$ [S4].
    *   $I$ is the isovalue [S4].
3.  **Resolve Connectivity**:
    *   If $V < 0$, the isosurface is a rectangular hyperbola in the first and third quadrants [S4]. Connect the intersection points on the edges adjacent to $(0,0)$ and $(1,1)$ [S4].
    *   If $V > 0$, the isosurface is a rectangular hyperbola in the second and fourth quadrants [S4]. Connect the intersection points on the edges adjacent to $(0,1)$ and $(1,0)$ [S4].
    *   If $V = 0$, the saddle point lies exactly on the isovalue [G]. In practice, this is treated as $V \le 0$ or $V \ge 0$ consistently, or handled by a small epsilon tolerance, as the topology is critical [G].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def asymptotic_decider(T_00, T_01, T_10, T_11, I):
    """
    Resolves face ambiguity for Marching Cubes.
    Only valid when the face exhibits alternating vertex signs.
    
    Args:
        T_00: Scalar value at face corner (0,0)
        T_01: Scalar value at face corner (0,1)
        T_10: Scalar value at face corner (1,0)
        T_11: Scalar value at face corner (1,1)
        I:    Isovalue
        
    Returns:
        int: 0 if connecting (0,0)-(1,1) diagonal, 1 if connecting (0,1)-(1,0) diagonal.
             Returns -1 if the face is not ambiguous (guard against misuse).
    """
    # Guard: AD must only be applied to faces with alternating signs [S1]
    signs = [T_00 > 0, T_01 > 0, T_10 > 0, T_11 > 0]
    # Check for alternating pattern: (+,+,-,-) or (-,-,+,+)
    is_ambiguous = (signs[0] and signs[3] and not signs[1] and not signs[2]) or \
                   (not signs[0] and not signs[3] and signs[1] and signs[2])
    if not is_ambiguous:
        return -1  # Not an ambiguous face; do not override standard lookup

    # Calculate the discriminant V [S4]
    # Formula: V = T00*T11 - T01*T10 - I*(T00 + T11 - T01 - T10)
    V = (T_00 * T_11) - (T_01 * T_10) - I * (T_00 + T_11 - T_01 - T_10)
    
    # Determine connectivity based on the sign of V [S4]
    # V < 0 -> 1st/3rd quadrants -> connect (0,0) and (1,1)
    # V > 0 -> 2nd/4th quadrants -> connect (0,1) and (1,0)
    if V < 0:
        return 0  # Connect diagonal 00-11
    else:
        return 1  # Connect diagonal 01-10
```

### Parameters
*   **Isovalue ($I$)**: The threshold value for the scalar field [G].
*   **Vertex Values ($T_{ij}$)**: The scalar field samples at the voxel corners [S7, unofficial].

### Edge Cases and Pitfalls
*   **Precision**: The calculation involves products of scalar values. If the scalar values are large, floating-point precision errors may affect the sign of $V$ [G]. It is recommended to use double-precision arithmetic for the calculation of $V$ if the input scalars are large [G].
*   **Degenerate Case ($V=0$)**: When $V=0$, the saddle point lies exactly on the isosurface [G]. Standard implementations typically treat $V=0$ as either $<0$ or $>0$ arbitrarily, or use a small epsilon to break ties, as this case has measure zero in continuous data [G].
*   **Non-Ambiguous Faces**: The test should only be applied to faces with alternating signs [S1]. Applying it to non-ambiguous faces without a guard will overwrite correct triangulations and collapse mesh topology [G].

## Subtopics

### [Ambiguous Face Triangulation for Regular Grid](10105-ambiguous-face-triangulation-for-regular-grid.md)
Ambiguous Face Triangulation is a technique to resolve topological ambiguity in cell triangulation when a single face has sign changes along all four edges, resulting in four vertices on that face. It sets itself apart from the parent [Asymptotic Decider](790-asymptotic-decider.md) by using a geometric connectivity rule based on face orientation to determine the triangulation, ensuring that adjacent cells fit together topologically.

### Lopes and Brodlie Extension
An extension of Natarajan's tests to all ambiguous cases of Marching Cubes [S1]. Proposed by Lopes and Brodlie in 2003 [S1].

### Asymptotic Decider Interpolant
An alternative interpolant for ambiguous faces using the Asymptotic Decider to resolve ambiguity [S10, book]. It produces four triangular sections and a flat diamond in the middle [S10, book].

## Operating characteristics
*   **Time Complexity**: $O(1)$ per face [G]. The test involves a constant number of arithmetic operations (multiplications and additions) [G].
*   **Memory Complexity**: $O(1)$ auxiliary space [G]. No additional storage is required beyond the vertex values [G].
*   **Strengths**:
    *   Resolves face ambiguities in Marching Cubes by using scalar values to shift the output for a better fit, determining connectivity via $V$ [S7, unofficial].
    *   Simple to implement and computationally inexpensive [S2].
    *   Produces a smoother approximation of the surface by using asymptotic points (intersection points based on bilinear interpolation) rather than midpoints [S7, unofficial].
*   **Limitations**:
    *   Does not resolve interior ambiguities (saddle points inside the voxel) [S2][S5, unofficial].
    *   Adds complexity to the implementation by requiring extended case tables (subcases) for the ambiguous configurations [S6, unofficial].
    *   Requires access to the scalar values at the vertices, which must be available during the triangulation phase [G].
*   **When to use**: Use when topological correctness on faces is required and the dataset does not exhibit complex interior saddle structures, or when used in conjunction with interior disambiguation methods like Marching Cubes 33 [G].
*   **When not to use**: Do not rely on it alone for volumes with significant interior ambiguities [G]. Consider [Marching Tetrahedra](1733-marching-tetrahedra.md) or [Marching Cubes 33](961-marching-cubes-with-hermite-data-and-full-case-table.md) for full topological correctness [G].

## Background
The Asymptotic Decider was proposed by Nielson and Hamann in 1991 in the paper "The Asymptotic Decider: Resolving the Ambiguity in Marching Cubes" [S1, S2][S5, unofficial]. Prior to this, the original Marching Cubes algorithm by Lorensen and Cline (1987) used a lookup table that arbitrarily selected one of two valid triangulations for ambiguous cases, leading to potential topological inconsistencies [S2]. Nielson and Hamann observed that the trilinear interpolant on an ambiguous face has a saddle point, and the position of this saddle point relative to the isovalue determines the correct topology [S4, S9]. They introduced the test to correctly track the interpolant on the faces of the cube [S2].

In 1994, Natarajan observed that the ambiguity problem also occurs inside the cube (interior ambiguity) and proposed a disambiguation test based on interpolant critical points, adding four new cases to the Marching Cubes table [S2]. However, the Asymptotic Decider specifically addresses the face ambiguities [S5, unofficial]. The method was sufficient to guarantee continuity in many cases but did not resolve all topological incoherencies, particularly those arising from interior ambiguities [S1].

Later, Lopes and Brodlie (2003) extended Natarajan's tests to all ambiguous cases of Marching Cubes [S1].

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
