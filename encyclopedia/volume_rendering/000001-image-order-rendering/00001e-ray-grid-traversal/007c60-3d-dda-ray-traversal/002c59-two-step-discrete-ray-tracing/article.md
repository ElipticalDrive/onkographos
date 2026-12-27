# Two-Step Discrete Ray Tracing

Also called: Two-step DDA, Two step ray tracing, Fujimoto et al. 3DDDA, Three-dimensional DDA, Discrete Ray-Tracing DDA, Two-Step Discrete Ray Tracing with Octree

## Overview
Two-Step Discrete Ray Tracing is a ray traversal optimization for huge voxel spaces that divides the traversal task into two resolution steps to maintain performance at high resolutions [S1, unofficial]. It solves the performance penalty of traversing empty space at high resolution by first stepping through a coarse octree grid, then initializing a second three-dimensional DDA inside an occupied coarse voxel at a finer resolution [S1, unofficial]. It differs from single-step discrete ray-tracing by using an octree to represent the scene at several resolutions, bypassing memory limits and optimizing traversal time [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** An octree representing the voxel space; a ray defined by origin $O$ and direction $D$; the total number of octree levels $L_{total}$ [S1, unofficial].
*   **Output:** A sequence of occupied voxels (or object lists) encountered by the ray, ordered by distance [S1, unofficial].

**Data Structures:**
*   **Octree Cell:** A simple array of eight elements, each identifying a sub-octant and containing a pointer to a descendent cell or a null pointer if the sub-octant is empty [S1, unofficial].
*   **XYZ Register:** A single integer variable containing the three coordinates of the current voxel packed into one register [S1, unofficial]. The width of each coordinate in bits corresponds to the number of levels of the octree in the current step [S1, unofficial].
*   **Fixed-Point Variables:** 64-bit integers used to represent real values ($l_1, l_2, q_1, q_2$) to maintain precision beyond the 53-bit mantissa limit of double-precision floats [S1, unofficial].

**Numbered Steps:**
1.  **Initialization (Step 1):** Calculate inverse slopes for the coarse resolution: $q_1 = \frac{\Delta d}{\Delta i_1}$ and $q_2 = \frac{\Delta d}{\Delta i_2}$ [S1, unofficial]. Determine signs of increments $inc_1, inc_2, inc_d$ based on direction components [S1, unofficial]. Calculate initial intersection distances $l_1$ and $l_2$ using heights $h_1, h_2$ and slopes [S1, unofficial]. Convert $l_1, l_2, q_1, q_2$ to 64-bit fixed-point notation [S1, unofficial]. Initialize $XYZ$ and $mask$. Set $XYZ_{ant} = XYZ$ and $end\_condition = mask \ll 1$ [S1, unofficial].
2.  **Step 1 Traversal (Coarse Octree):** Loop while the current voxel's octant parent bits remain unchanged from the initial value ($XYZ_{ant}$) [S1, unofficial]. If no incremental axis transition is imminent ($d \ge limit$), increment the driving axis coordinate ($XYZ += inc_{drive}$), increment $d$ ($d++$), and check for octant exit [S1, unofficial]. If an incremental axis transition is imminent ($d < limit$), select the nearest incremental axis ($i_1$ or $i_2$), increment that axis coordinate, update the intersection distance ($l += q$), update the limit, and check for octant exit [S1, unofficial]. If the ray exits the empty octant (parent bits change), break the loop [S1, unofficial].
3.  **Transition to Step 2:** If a non-empty voxel is reached in Step 1, initialize Step 2 parameters [S1, unofficial]. Convert ray parameters ($d', i'_1, i'_2$) to the finer resolution (second step) [S1, unofficial]. If Step 2 does not reach a non-empty voxel, continue tracing in Step 1 [S1, unofficial].
4.  **Step 2 Traversal (Fine Sub-grid):** Execute a three-dimensional DDA within the fine sub-grid using the same integer/fixed-point logic as Step 1 [S1, unofficial]. After advancing, retrieve the object list: $list = ObjectList[X][Y][Z]$ [S1, unofficial]. Loop while $list == NIL$ [S1, unofficial].

**Formulas:**
*   Slope calculation for incremental steps: $q_1 = \frac{\Delta d}{\Delta i_1}$ and $q_2 = \frac{\Delta d}{\Delta i_2}$, where $\Delta d$ is the ray step size and $\Delta i_1, \Delta i_2$ are voxel grid spacings [S1, unofficial].

**Parameters:**
*   **Step 1 Levels ($L_1$):** Optimal value is 6 [S1, unofficial].
*   **Step 2 Levels ($L_2$):** $L_{total} - L_1$ [S1, unofficial].
*   **Connection Type:** Algorithm must use 6-connected neighborhood for continuity in the second step [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision Error:** Standard double precision (53-bit mantissa) propagates errors rapidly in incremental calculus [S1, unofficial]. Fixed-point notation is required to maintain precision for connection-6 continuity [S1, unofficial].
*   **Transition Errors:** The transition between the two levels is calculated in floating-point arithmetic, which causes precision errors at lower screen resolutions [S1, unofficial].
*   **Resolution Scaling:** The advantage of the two-step process decreases for lower screen resolutions due to floating-point calculation errors during the transition between the two steps [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def two_step_dda_octree(ray_origin, ray_direction, octree_root, total_levels, grid_bounds):
    L1 = 6  # Optimal levels for first step [S1, unofficial]
    L2 = total_levels - L1
    bits = L1
    SHIFT = 32  # Fixed-point scaling factor [G]

    dx, dy, dz = ray_direction
    abs_dx, abs_dy, abs_dz = abs(dx), abs(dy), abs(dz)
    
    # Determine driving axis and incremental axes
    if abs_dx >= abs_dy and abs_dx >= abs_dz: drive, i1, i2 = 0, 1, 2
    elif abs_dy >= abs_dx and abs_dy >= abs_dz: drive, i1, i2 = 1, 0, 2
    else: drive, i1, i2 = 2, 0, 1

    d_prime = abs(dx); i1_prime = abs(dy); i2_prime = abs(dz)
    if i1_prime == 0: i1_prime = 1.0
    if i2_prime == 0: i2_prime = 1.0

    spacing = 1.0
    d_prime /= spacing; i1_prime /= spacing; i2_prime /= spacing
    q1 = d_prime / i1_prime; q2 = d_prime / i2_prime

    inc1 = 1 if dx > 0 else -1; inc2 = 1 if dy > 0 else -1
    if drive == 0: inc_drive = 1 if dx > 0 else -1
    elif drive == 1: inc_drive = 1 if dy > 0 else -1
    else: inc_drive = 1 if dz > 0 else -1

    x0, y0, z0 = int(ray_origin[0]//spacing), int(ray_origin[1]//spacing), int(ray_origin[2]//spacing)
    h1 = (x0 + (1 if inc1 > 0 else 0)) * spacing - ray_origin[i1]
    h2 = (y0 + (1 if inc2 > 0 else 0)) * spacing - ray_origin[i2]

    d = int(d_prime); i1_v = int(i1_prime); i2_v = int(i2_prime)
    if d_prime < 0:
        l1 = h1 * q1 - d_prime; l2 = h2 * q2 - d_prime
        d = -d; inc_q1 = -q1; inc_q2 = -q2; inc_d = -1
    else:
        l1 = h1 * q1 + d_prime; l2 = h2 * q2 + d_prime
        inc_q1 = q1; inc_q2 = q2; inc_d = 1

    l1_fp = int(l1 * (1<<SHIFT)); l2_fp = int(l2 * (1<<SHIFT))
    q1_fp = int(inc_q1 * (1<<SHIFT)); q2_fp = int(inc_q2 * (1<<SHIFT))

    XYZ = (x0 << 2*bits) | (y0 << bits) | z0
    mask = (1 << bits) - 1
    XYZ_ant = XYZ & mask

    def run_dda_loop(step_bits, step_spacing):
        nonlocal x0, y0, z0, d, l1_fp, l2_fp, q1_fp, q2_fp, XYZ, mask, XYZ_ant
        while (XYZ & mask) != XYZ_ant:
            limit = min(l1_fp >> SHIFT, l2_fp >> SHIFT)
            if d >= limit:
                if drive == 0: x0 += inc_drive
                elif drive == 1: y0 += inc_drive
                else: z0 += inc_drive
                XYZ = (x0 << 2*step_bits) | (y0 << step_bits) | z0
                d += inc_d
            else:
                if l1_fp < l2_fp:
                    if i1 == 0: x0 += inc1
                    elif i1 == 1: y0 += inc1
                    else: z0 += inc1
                    XYZ = (x0 << 2*step_bits) | (y0 << step_bits) | z0
                    l1_fp += q1_fp
                else:
                    if i2 == 0: x0 += inc2
                    elif i2 == 1: y0 += inc2
                    else: z0 += inc2
                    XYZ = (x0 << 2*step_bits) | (y0 << step_bits) | z0
                    l2_fp += q2_fp
            if (XYZ & mask) != XYZ_ant:
                XYZ_ant = XYZ & mask
                break

    while True:
        # Step 1 Loop (Coarse Traversal)
        run_dda_loop(L1, spacing)
        
        # Check occupancy in coarse voxel
        occupied = octree_root.check_occupied(x0, y0, z0, L1)
        
        if occupied:
            # Transition to Step 2: convert parameters to fine resolution [G]
            fine_spacing = spacing / (1 << L2)
            # Recalculate DDA variables for fine grid using fine_spacing [G]
            # Fixed-point conversion and loop follow identical structure to Step 1 [G]
            run_dda_loop(L2, fine_spacing)
            
            # Object retrieval in fine grid
            obj_list = octree_root.get_object_list(x0, y0, z0)
            if obj_list is not None:
                return obj_list
            # If Step 2 does not reach a non-empty voxel, continue tracing in Step 1 [S1, unofficial]
        else:
            # Continue Step 1 if Step 2 didn't find anything [S1, unofficial]
            continue
```

## Subtopics

### [Hierarchical DDA / Multi-step DDA](5258-hierarchical-dda-multi-step-dda.md)
Hierarchical DDA is a ray traversal optimization for huge voxel spaces that replaces a single deep octree traversal with a multi-level hierarchy of coarser and finer grids. It solves the performance penalty of traversing empty space at high resolution by first stepping through a coarse grid, then transitioning ray parameters into a finer sub-grid only when an occupied coarse voxel is hit. It differs from standard DDA by preserving inverse slopes across the level boundary to avoid recalculation, and from Two-Step Discrete Ray Tracing by explicitly defining the coordinate conversion and limit calculation logic required for the transition.

## Operating characteristics
*   **Time Complexity:** Reduces global time by about 50% over previous implementations by keeping the DDA in a closed loop in empty regions [S1, unofficial]. Achieves a five-fold reduction in time compared to a single-step implementation [S1, unofficial]. For the largest 3D grid ($2048^3$) and largest image resolution, it takes one-fifth of the single-step process time [S1, unofficial].
*   **Memory Complexity:** Uses an octree to represent the scene at several resolutions, bypassing memory limits of high-resolution 3D grids [S1, unofficial].
*   **Performance:** Optimal performance is achieved with 6 levels in the first step [S1, unofficial]. The advantage decreases for lower screen resolutions due to floating-point calculation errors during the transition between the two steps [S1, unofficial].
*   **Strengths:** Ideal for very high resolution 3D grids and large images [S1, unofficial]. Uses integer/fixed-point arithmetic for efficiency and accuracy [S1, unofficial].
*   **Limitations:** Precision errors can occur if standard double precision (53-bit mantissa) is used; fixed-point notation is required [S1, unofficial]. The transition between levels is calculated in floating-point arithmetic, requiring high precision [S1, unofficial].

## Background
*   **Origin:** Proposed by Fujimoto et al. [S1, unofficial].
*   **History:** Developed to address the memory and performance problems of discrete ray-tracing in huge voxel spaces [S1, unofficial]. It builds on the 3DDDA method by Fujimoto et al. [7] and improves upon Sung's algorithm by eliminating the "ComplexSkipParent" procedure [S1, unofficial].
*   **Usage:** Used for visualizing huge volumetric data realistically, ideal for very high resolution 3D grids and large images [S1, unofficial].

## Sources
[S1] Discrete Ray-Tracing of Huge Voxel Spaces - doczz.net, https://doczz.net/doc/7276913/discrete-ray-tracing-of-huge-voxel-spaces, fetched 2026-10-25 (unofficial)
