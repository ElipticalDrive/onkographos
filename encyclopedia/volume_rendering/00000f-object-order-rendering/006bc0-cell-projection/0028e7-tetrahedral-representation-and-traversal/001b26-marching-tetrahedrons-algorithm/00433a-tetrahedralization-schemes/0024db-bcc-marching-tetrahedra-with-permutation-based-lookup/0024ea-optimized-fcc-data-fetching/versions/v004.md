# Optimized FCC Data Fetching

Also called: Box-Spline Isosurface Raycasting Fetch Pattern, Branchless FCC Fetch, FCC Branchless Raycasting, Optimized FCC Evaluation (Branchless)

## Overview
Optimized FCC Data Fetching is a branchless, lookup-table-free algorithm for determining the tetrahedral polynomial type and fetching the 19 required data samples for Box-Spline isosurface raycasting on Face-Centered Cubic (FCC) lattices [S1]. It solves the performance bottleneck of conditional branches and memory lookups inherent in naive tetrahedral decomposition methods [S1]. Unlike its sibling [BCC Marching Tetrahedra with Permutation-Based Lookup](3414-bcc-marching-tetrahedra-with-permutation-based-lookup.md), which handles BCC lattices via permutation tables, this method operates directly on FCC datasets by deriving a rotation vector and offset to align the local tetrahedral coordinate system, enabling a sequential fetch pattern where the coordinate change between adjacent stencils is minimized [S1][S2, unofficial].

## How it works
**Inputs:**
- `p_in`: The 3D raycast position in continuous space (`vec3`) [S1].

**Outputs:**
- `c`: A list of 19 fetched Box-Spline coefficients [S1].
- `p_local`: The transformed local fractional coordinate used for evaluation [S1].

**Data Structures:**
- `f`: `ivec3`, the integer base coordinate of the voxel containing `p_in` [S1].
- `R`: `ivec3`, the rotation vector determining the direction and magnitude of coordinate updates during fetching [S1].
- `vitet`: `vec4`, boolean indicators for tetrahedron classification [S1].
- `c`: Array of 19 floats storing the fetched coefficients [S1].

**Steps:**

1. **Compute Integer Base and Fractional Part:**
   Calculate the integer floor of the input position and the fractional part within the unit cube [S2, unofficial].
   $$ f = \lfloor p_{in} \rfloor $$
   $$ p_{cube} = p_{in} - f $$

2. **Determine Parity:**
   Compute the parity of the integer coordinate sum to distinguish between the two tetrahedral orientations in the FCC lattice [S1].
   $$ parity = (f.x + f.y + f.z) \& 1 $$

3. **Transform Fractional Part:**
   Adjust the fractional coordinate based on parity to align with the reference tetrahedron [S1].
   $$ p_{cube} = p_{cube} + float(parity) \cdot (1 - 2 \cdot p_{cube}) $$

4. **Classify Tetrahedron Type:**
   Determine which of the 8 tetrahedra within the cubic cell contains the point by testing against knot planes [S1].
   $$ v_{itet} = \begin{bmatrix} dot(p_{cube}, (-1, -1, -1)) > -1 \\ dot(p_{cube}, (1, 1, -1)) > 1 \\ dot(p_{cube}, (1, -1, 1)) > 1 \\ dot(p_{cube}, (-1, 1, 1)) > 1 \end{bmatrix} $$
   $$ type = 1 - (v_{itet}.x + v_{itet}.y + v_{itet}.z + v_{itet}.w) $$

5. **Compute Tetrahedral Index:**
   Map the classification and parity to a unique integer index `itet` that identifies the specific tetrahedron and its orientation [S1].
   $$ itet = int(dot(v_{itet}.yzw, (1, 2, 3))) + 4 \cdot int(type) + parity \cdot 5 $$

6. **Compute Offset and Rotation:**
   Calculate the integer offset to the origin of the fetch pattern and the rotation vector `R` that defines the axis-aligned steps for fetching [S1].
   $$ offset = int(v_{itet}.y + v_{itet}.z + v_{itet}.w) \cdot (1 - ivec3(v_{itet}.wzy)) $$
   $$ offset = offset + parity \cdot (1 - 2 \cdot offset) $$
   $$ R = 1 - 2 \cdot offset $$
   $$ R = R \cdot 2 $$

7. **Update Origin:**
   Shift the integer base coordinate `f` by the computed offset [S1].
   $$ f = f + offset $$

8. **Fetch Coefficients:**
   Execute the sequential fetch pattern. The order is carefully arranged to minimize coordinate jumps between adjacent stencils [S1]. The variable `f` tracks the current fetch coordinate and is updated after each fetch [S1].

   *Pseudocode for Fetching:*
   ```python
   import math

   def optimized_fcc_fetch(p_in, volume):
       # Step 1-2: Base, fraction, parity [S1]
       f = (int(math.floor(p_in[0])), int(math.floor(p_in[1])), int(math.floor(p_in[2])))
       p_cube = (p_in[0] - f[0], p_in[1] - f[1], p_in[2] - f[2])
       parity = (f[0] + f[1] + f[2]) & 1

       # Step 3: Transform fraction [S1]
       p_cube = (p_cube[0] + parity * (1.0 - 2.0 * p_cube[0]),
                 p_cube[1] + parity * (1.0 - 2.0 * p_cube[1]),
                 p_cube[2] + parity * (1.0 - 2.0 * p_cube[2]))

       # Step 4-5: Classify and index [S1]
       d0 = -p_cube[0] - p_cube[1] - p_cube[2] > -1
       d1 =  p_cube[0] + p_cube[1] - p_cube[2] > 1
       d2 =  p_cube[0] - p_cube[1] + p_cube[2] > 1
       d3 = -p_cube[0] + p_cube[1] + p_cube[2] > 1
       vitet = (d0, d1, d2, d3)
       type_val = 1 - (int(d0) + int(d1) + int(d2) + int(d3))
       itet = int(d1 + 2*d2 + 3*d3) + 4 * int(type_val) + parity * 5

       # Step 6: Offset and rotation [S1]
       s = int(d1 + d2 + d3)
       offset = (s * (1 - d3), s * (1 - d2), s * (1 - d1))
       offset = (offset[0] + parity * (1 - 2 * offset[0]),
                 offset[1] + parity * (1 - 2 * offset[1]),
                 offset[2] + parity * (1 - 2 * offset[2]))
       R = (1 - 2 * offset[0], 1 - 2 * offset[1], 1 - 2 * offset[2])
       R = (2 * R[0], 2 * R[1], 2 * R[2])

       # Step 7: Update origin [S1]
       f = (f[0] + offset[0], f[1] + offset[1], f[2] + offset[2])

       # Step 8: Fetch 19 coefficients [S1]
       c = [0.0] * 19
       c[0] = volume[f[0]][f[1]][f[2]]
       f = (f[0] + R[0], f[1], f[2])
       c[1] = volume[f[0]][f[1]][f[2]]
       f = (f[0] - R[0], f[1] + R[1], f[2])
       c[2] = volume[f[0]][f[1]][f[2]]
       f = (f[0], f[1] - R[1], f[2] + R[2])
       c[3] = volume[f[0]][f[1]][f[2]]
       f = (f[0] + R[0], f[1] + R[1] >> 1, f[2] - R[2] >> 1)
       c[4] = volume[f[0]][f[1]][f[2]]
       f = (f[0] - R[0], f[1], f[2])
       c[5] = volume[f[0]][f[1]][f[2]]
       f = (f[0], f[1], f[2] - R[2])
       c[6] = volume[f[0]][f[1]][f[2]]
       f = (f[0], f[1] - R[1], f[2])
       c[7] = volume[f[0]][f[1]][f[2]]
       f = (f[0], f[1], f[2] + R[2])
       c[8] = volume[f[0]][f[1]][f[2]]
       f = (f[0] + R[0] >> 1, f[1] + (3 * R[1]) >> 1, f[2])
       c[9] = volume[f[0]][f[1]][f[2]]
       f = (f[0], f[1] - R[1], f[2])
       c[10] = volume[f[0]][f[1]][f[2]]
       f = (f[0] - R[0], f[1], f[2])
       c[11] = volume[f[0]][f[1]][f[2]]
       f = (f[0], f[1], f[2] - R[2])
       c[12] = volume[f[0]][f[1]][f[2]]
       f = (f[0] + R[0], f[1], f[2])
       c[13] = volume[f[0]][f[1]][f[2]]
       f = (f[0], f[1] + R[1] >> 1, f[2] + (3 * R[2]) >> 1)
       c[14] = volume[f[0]][f[1]][f[2]]
       f = (f[0], f[1], f[2] - R[2])
       c[15] = volume[f[0]][f[1]][f[2]]
       f = (f[0] - R[0], f[1], f[2])
       c[16] = volume[f[0]][f[1]][f[2]]
       f = (f[0], f[1] - R[1], f[2])
       c[17] = volume[f[0]][f[1]][f[2]]
       f = (f[0] + R[0], f[1], f[2])
       c[18] = volume[f[0]][f[1]][f[2]]

       # Step 9: Local coordinate for evaluation [S1]
       p_local = (offset[0] + R[0] * p_cube[0],
                  offset[1] + R[1] * p_cube[1],
                  offset[2] + R[2] * p_cube[2])
       return c, p_local
   ```

9. **Evaluate Box-Spline:**
   Use the fetched coefficients and the local coordinates `p_local` to compute the final value using the simplified symbolic box-spline formula [S2, unofficial].

**Parameters:**
- Not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** Integer arithmetic for `offset` and `R` updates must be exact. The algorithm relies on boolean-to-integer conversions and arithmetic operations to avoid conditional branches, which are expensive on GPUs [S1].
- **Boundary Conditions:** The method assumes the raycast position is within the valid volume bounds. Boundary checks must be performed before calling this method [G].
- **Branchless Requirement:** Do not introduce `if` statements for tetrahedron selection or fetch ordering, as branch divergence severely degrades GPU performance [S1].

## Operating characteristics
- **Performance:** Achieves a 10 to 16-fold performance improvement over naive implementations that use conditional branches and lookup tables [S1].
- **Hardware:** Tested on NVIDIA GeForce GTX 460 and Intel Core i7 860 @2.80 GHz [S2, unofficial].
- **Strengths:** Eliminates conditional branches and lookup table overhead, which are major bottlenecks on GPUs [S1]. The fetch pattern is ordered to minimize coordinate change between adjacent stencils [S1].
- **Limitations:** Requires FCC dataset storage. Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
The method was introduced to enable real-time isosurface raycasting of FCC datasets using Box-Splines [S1][S2, unofficial]. Previous methods suffered from performance degradation due to conditional branches and lookup tables [S1]. This optimized version removes these overheads, enabling interactive frame rates [S1]. It is part of a broader effort to utilize FCC/BCC lattices for volume rendering, FEM, and implicitization [S2, unofficial].

## Sources
[S1] GPU Isosurface Raycasting of FCC Datasets, https://minho-kim-uos.github.io/papers/kim12gpu.pdf, fetched 2026-10-29
[S2] GPU Isosurface Raycasting of Volume Datasets Based On Box-Splines, https://minho-kim-uos.github.io/papers/birs13.pdf, fetched 2026-10-29 (unofficial)
