# Marching Cubes Edge Intersection and Topology Test

Also called: Marching Cubes Case 1-11 Logic, testInterior

## Overview
This method resolves topological ambiguities in Marching Cubes cases 1 through 11 by computing intersection values on the cube edges and testing their signs to determine the correct triangulation [S1, unofficial]. It differs from standard lookup tables by dynamically evaluating the interior of the cube to disambiguate cases where multiple triangulations are geometrically possible, ensuring a consistent manifold mesh [G].

## How it works
**Inputs:**
- `cube`: Array of 8 scalar values representing the field at the cube vertices, indexed 0–7 [S1, unofficial].
- `alongEdgeIdx`: Integer index of the edge being processed (0–11) [S1, unofficial].
- `case_idx`: Integer identifying the ambiguous case (1–11) [S1, unofficial].

**Outputs:**
- Integer result:
  - Positive `alongEdgeIdx`: The edge is part of the surface [G].
  - Negative `alongEdgeIdx`: The edge is part of the surface, but the triangle winding is inverted [G].
  - 0: The edge is not part of the surface [G].

**Data Structures:**
- `cube[8]`: Float or double array.
- $A_t, B_t, C_t, D_t$: Values at the four intersection points on the face edges [S1, unofficial].
- `test`: Integer bitmask.

**Steps:**

1. **Calculate Intersection Values:**
   For the specific case (1–11), calculate the interpolation parameter $t$ and the values $A_t, B_t, C_t, D_t$ on the relevant edges of the cube [S1, unofficial]. The formulas are:

   - **Case 1 (Edge Index 0):**
     $$ t = \frac{cube[1]}{cube[1] - cube[0]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[0] + (cube[1] - cube[0]) \times t $$
     $$ C_t = cube[4] + (cube[5] - cube[4]) \times t $$
     $$ D_t = cube[5] + (cube[6] - cube[5]) \times t $$

   - **Case 2 (Edge Index 1):**
     $$ t = \frac{cube[2]}{cube[2] - cube[3]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[1] + (cube[0] - cube[1]) \times t $$
     $$ C_t = cube[5] + (cube[4] - cube[5]) \times t $$
     $$ D_t = cube[6] + (cube[7] - cube[6]) \times t $$

   - **Case 3 (Edge Index 2):**
     $$ t = \frac{cube[3]}{cube[3] - cube[0]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[2] + (cube[1] - cube[2]) \times t $$
     $$ C_t = cube[6] + (cube[5] - cube[6]) \times t $$
     $$ D_t = cube[7] + (cube[4] - cube[7]) \times t $$

   - **Case 4 (Edge Index 3):**
     $$ t = \frac{cube[4]}{cube[4] - cube[5]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[7] + (cube[6] - cube[7]) \times t $$
     $$ C_t = cube[3] + (cube[2] - cube[3]) \times t $$
     $$ D_t = cube[0] + (cube[1] - cube[0]) \times t $$

   - **Case 5 (Edge Index 4):**
     $$ t = \frac{cube[5]}{cube[5] - cube[6]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[4] + (cube[7] - cube[4]) \times t $$
     $$ C_t = cube[0] + (cube[3] - cube[0]) \times t $$
     $$ D_t = cube[1] + (cube[2] - cube[1]) \times t $$

   - **Case 6 (Edge Index 5):**
     $$ t = \frac{cube[6]}{cube[6] - cube[7]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[5] + (cube[4] - cube[5]) \times t $$
     $$ C_t = cube[1] + (cube[0] - cube[1]) \times t $$
     $$ D_t = cube[2] + (cube[3] - cube[2]) \times t $$

   - **Case 7 (Edge Index 6):**
     $$ t = \frac{cube[7]}{cube[7] - cube[4]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[6] + (cube[5] - cube[6]) \times t $$
     $$ C_t = cube[2] + (cube[1] - cube[2]) \times t $$
     $$ D_t = cube[3] + (cube[0] - cube[3]) \times t $$

   - **Case 8 (Edge Index 7):**
     $$ t = \frac{cube[0]}{cube[0] - cube[4]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[3] + (cube[7] - cube[3]) \times t $$
     $$ C_t = cube[2] + (cube[6] - cube[2]) \times t $$
     $$ D_t = cube[1] + (cube[5] - cube[1]) \times t $$

   - **Case 9 (Edge Index 8):**
     $$ t = \frac{cube[1]}{cube[1] - cube[5]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[0] + (cube[4] - cube[0]) \times t $$
     $$ C_t = cube[3] + (cube[7] - cube[3]) \times t $$
     $$ D_t = cube[2] + (cube[6] - cube[2]) \times t $$

   - **Case 10 (Edge Index 9):**
     $$ t = \frac{cube[2]}{cube[2] - cube[6]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[1] + (cube[5] - cube[1]) \times t $$
     $$ C_t = cube[0] + (cube[4] - cube[0]) \times t $$
     $$ D_t = cube[3] + (cube[7] - cube[3]) \times t $$

   - **Case 11 (Edge Index 10):**
     $$ t = \frac{cube[3]}{cube[3] - cube[7]} $$
     $$ A_t = 0 $$
     $$ B_t = cube[2] + (cube[6] - cube[2]) \times t $$
     $$ C_t = cube[1] + (cube[5] - cube[1]) \times t $$
     $$ D_t = cube[0] + (cube[4] - cube[0]) \times t $$

2. **Compute Test Bitmask:**
   Create a bitmask `test` based on the signs of the intersection values $A_t, B_t, C_t, D_t$ [S1, unofficial]:
   ```python
   test = 0
   if A_t >= 0: test += 1
   if B_t >= 0: test += 2
   if C_t >= 0: test += 4
   if D_t >= 0: test += 8
   ```

3. **Return Result:**
   Based on the value of `test`, return the computed result [S1, unofficial]:
   ```python
   if test <= 4:
       return -alongEdgeIdx
   elif test == 5:
       return (A_t * C_t - B_t * D_t) * alongEdgeIdx
   elif test == 6:
       return -alongEdgeIdx
   elif test == 7:
       return alongEdgeIdx
   elif test <= 9:
       return -alongEdgeIdx
   elif test == 10:
       return -(A_t * C_t - B_t * D_t) * alongEdgeIdx
   elif test == 11:
       return alongEdgeIdx
   elif test == 12:
       return -alongEdgeIdx
   else:
       return alongEdgeIdx
   ```

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- Invalid `edgeIdx` or `caseIdx` triggers an assertion failure [S1, unofficial].
- The fallback `|d1 - d0| < 1e-5 \rightarrow t = 0.5` is removed in some implementations because a crossed edge always has one end above 0.5 and one at or below it [S4, unofficial].

## Subtopics

### [Marching Cubes Edge Processing Logic](3702-marching-cubes-edge-processing-logic.md)
This method generates two triangles for a voxel edge based on sign changes between the corners of four adjacent nodes, using `processEdgeMask` to identify the specific edge. It differs from standard Marching Cubes by relying on a directional mask and sign-change detection rather than a full 256-case lookup table, and is typically used in dual contouring or octree-based surface extraction where edge topology is managed via node indices.

### [Brute-Force Geometric Neighbor Triangulation](22315-brute-force-geometric-neighbor-triangulation.md)
Brute-Force Geometric Neighbor Triangulation is a procedural algorithm for generating the Marching Cubes triangle lookup table by dynamically computing edge intersections and forming triangles based on geometric proximity for all 256 vertex configurations. It differs from standard lookup tables by deriving topology through a "nearest neighbor" heuristic on edge points rather than relying on pre-defined topological cases, aiming to avoid intersection and duplication through explicit geometric rules.

### [Topologically Accurate Dual Isosurfacing](23116-topologically-accurate-dual-isosurfacing.md)
Topologically Accurate Dual Isosurfacing extracts the topology of an analytical isosurface within a voxel cell using trilinear interpolation, specifically resolving ambiguous face configurations to ensure topological correctness. Unlike standard Marching Cubes which may produce topological errors in ambiguous cases, this method guarantees accuracy by determining specific diagonals for ray intersection based on the signs of ambiguous faces and the connectivity of diagonal vertices. It builds on [Marching Cubes Edge Intersection and Topology Test](2251-marching-cubes-edge-intersection-and-topology-test.md) by providing the precise diagonal selection logic required when trilinear interpolation creates multiple potential intersection paths within a single cell.

### Custodio et al. Correction
An implementation of MC33 with a new interior ambiguity test to fix errors in Chernyaev's original test [S3]. It applies a new interior ambiguity test specifically to resolve the failure in case 13 [S3]. Proposed by Custodio, Etiene, Pesco, and Silva in 2013 [S3].

### Marching Cubes Edge Interpolation and AO
Places vertices at the exact iso-surface crossing along mesh edges and computes AO based on local density [S4, unofficial]. It removes the unreachable cube index 0/255 check, as EDGE_TABLE is 0 there, and removes the `|d1−d0| < 1e-5 → t = 0.5` fallback, as a crossed edge always has one end above 0.5 and one at or below it [S4, unofficial]. The Ambient Occlusion is calculated as $AO = 0.6 + 0.4 \times (1 - d)$, where $d$ is the sampled density at the vertex position [S4, unofficial]. A pitfall is that every marching-cubes vertex sits on the 0.5 isosurface, making smooth-terrain AO a constant 0.8 [S4, unofficial].

### Nielson-Hamann Ambiguity Decider
A method to resolve ambiguous face triangulations in Marching Cubes by determining the connectivity of vertices on a face based on the behavior of the bilinear interpolation function at its saddle point [S5, unofficial]. If $AD < BC$, the saddle point is inside solid space; choose the triangulation with a single component [S5, unofficial]. If $AD \ge BC$, the saddle point is outside solid space; choose the triangulation with two separated components [S5, unofficial]. The bilinear interpolation function $F(s, t)$ on a face with corner values $A, B, C, D$ is defined as: $F(s, t) = (1 - t)[(1 - s)A + sB] + t[(1 - s)C + sD]$, where $s$ and $t$ vary linearly from zero to one over the face [S5, unofficial]. The saddle point $(s_0, t_0)$ is found by setting partial derivatives to zero, yielding: $s_0 = \frac{A - C}{A - B - C + D}$, $t_0 = \frac{A - B}{A - B - C + D}$ [S5, unofficial]. The value at the saddle point is $F(s_0, t_0) = \frac{AD - BC}{A - B - C + D}$ [S5, unofficial]. Since the denominator is always positive when $A,D \ge 0$ and $B,C < 0$, the sign is determined by the numerator $AD - BC$ [S5, unofficial].

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Not given in the sources.
- **Scaling:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
Custodio et al. identified errors in Chernyaev's original interior ambiguity test, specifically in case 13, and proposed a correction [S3]. The method is used in volume rendering and surface extraction algorithms [S2].

## Sources
[S1] upupming/marching-cubes, https://github.com/upupming/marching-cubes, fetched 2026-10-27 (unofficial)
[S2] An Evaluation of Reconstruction Filters for Volume Rendering, https://www.cs.cornell.edu/~srm/publications/Vis94-filters.pdf, fetched 2026-10-30
[S3] A Evolucao do Algoritmo Marching Cubes, https://doi.org/10.5540/03.2017.005.01.0107, fetched 2026-10-26
[S4] [ENG-F9-06] Voxel meshes fail a test when their behaviour changes, https://github.com/WrackedFella/moho/issues/370, fetched 2026-10-27 (unofficial)
[S5] PDF Voxel-Based Terrain for Real-Time Virtual Simulations, https://www.transvoxel.org/Lengyel-VoxelTerrain.pdf, fetched 2026-10-29 (unofficial)
