# Natarajan's Method

Also called: Natarajan 1994, Natarajan's Asymptotic Decider, Natarajan's Disambiguation Test

## Overview
Natarajan's Method resolves topological ambiguities in Marching Cubes by evaluating the scalar field at critical points within the voxel to determine the correct connectivity of the isosurface [S1][S2, unofficial]. Unlike the standard lookup table which relies solely on vertex signs, this method distinguishes between multiple valid triangulations for ambiguous cases by detecting interior saddle points [S2, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A voxel defined by 8 vertices $V_0 \dots V_7$ with scalar field values $f(V_i)$, and an isovalue $f_{iso}$ [S1].
*   **Output:** A set of triangles consistent with the topology of the trilinear interpolant inside the voxel [S2, unofficial].

**Data Structures:**
The method extends the standard Marching Cubes lookup table by adding four new cases (subcases) for ambiguous configurations to handle interior topologies [S2, unofficial].

**Steps:**
1.  **Compute Vertex Signs:** Determine the sign of $f(V_i) - f_{iso}$ for all 8 vertices [G].
2.  **Identify Ambiguity:** Check if the vertex configuration corresponds to an ambiguous case in the standard table, specifically cases 3, 4, 6, and 7 which have face ambiguities and potential interior ambiguities [S2, unofficial].
3.  **Find Critical Points:** For the trilinear interpolant inside the voxel, solve for critical points where the gradient is zero [G].
4.  **Evaluate Critical Values:** Calculate the scalar value at each critical point found in step 3 [S1].
5.  **Disambiguation Test:** Compare the scalar value at the critical points with the isovalue and the vertex values [S1]. If a critical point exists inside the cube, its value determines the topology [S1].
6.  **Select Triangulation:** Use the result of the comparison to select the appropriate triangulation from the extended table [S2, unofficial].

**Parameters:**
*   Isovalue $f_{iso}$: Scene-dependent [S1].
*   Trilinear Interpolation: Standard linear interpolation along edges, bilinear on faces, trilinear in volume [G].

**Edge Cases and Pitfalls:**
*   The method is incomplete. It cannot correctly represent all possible behaviors of the trilinear interpolant in the cube interior, particularly complex tunnel structures that do not align with the four added cases [S1].
*   Solving for critical points involves solving quadratic equations; numerical precision issues may arise if the critical point lies exactly on the boundary or if the discriminant is near zero [G].

## Operating characteristics
*   **Time Complexity:** Higher than standard Marching Cubes due to the need to solve for critical points (roots of quadratic systems) and evaluate the interpolant at those points [G].
*   **Memory Complexity:** Requires storage for the extended lookup table with subcases [S2, unofficial].
*   **Strengths:** Correctly identifies interior tunnels and saddle points that standard Marching Cubes misses [S1].
*   **Limitations:** The solution is not exhaustive; it misses some topological configurations possible with the trilinear interpolant [S1].

## Background
Proposed by Natarajan in 1994, this method was the first to consider the possibility of "tunnels" (isosurfaces homeomorphic to a cylinder) existing entirely within the interior of a voxel [S1]. It observed that the ambiguity problem also occurs inside the cube, and proposed a disambiguation test based on interpolant critical points [S2, unofficial]. Although it added four new cases to the Marching Cubes table, it was later superseded by Chernyaev's Marching Cubes 33 (1995), which provided a more complete solution [S1][S2, unofficial].

## Sources
[S1] A Evolucao do Algoritmo Marching Cubes, https://doi.org/10.5540/03.2017.005.01.0107, fetched 2026-10-26
[S2] PDF An Extended Triangulation to the Marching Cubes 33 Algorithm, https://www.researchgate.net/publication/333905250_An_extended_triangulation_to_the_Marching_Cubes_33_algorithm/fulltext/5d0bc41e458515c11cead8ca/An-extended-triangulation-to-the-Marching-Cubes-33-algorithm.pdf, fetched 2026-11-05 (unofficial)
