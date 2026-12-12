# Finest Level Lerp

## Overview
Finest Level Lerp computes the value of a coarser-side octant vertex by averaging all leaf cells that touch the vertex [S1, unofficial]. It solves the problem of ghost artifacts at level boundaries by ensuring the interpolant relies only on actual leaf data [S1, unofficial]. Unlike [Coarsest-Level Lerp](2770-coarsest-level-lerp.md), which interpolates using the coarsest level involved, this method uses the finest level, providing a qualitatively superior result that is fast and trivially simple to code [S1, unofficial]. It is used by default in the referenced implementation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Two adjacent octants, $D[0]$ (finer side) and $D[X']$ (coarser side), sharing a boundary. Each octant has a level $l$, a vertex value $v$, and a position $p$ [S1, unofficial]. The position of the vertex is $oct[X'].p$ [S1, unofficial].
- Output: The interpolated value $oct[X'].v$ [S1, unofficial].

**Data Structures:**
- Octant $D$: Contains integer level $l$, float value $v$, and position $p$ [S1, unofficial].
- Dual Cell $D'$: A logical cell at the finest level containing vertices with values $v$ [S1, unofficial].

**Steps:**
1. Determine the minimum and maximum levels involved in the boundary:
   $$ l_{min} = \min(D[0].l, D[X'].l) $$
   $$ l_{max} = \max(D[0].l, D[X'].l) $$ [S1, unofficial].
2. If $l_{min} == l_{max}$, the vertex is not on a level boundary [S1, unofficial]. Compute the average of the two adjacent octant values:
   $$ oct[X'].v = \frac{D[0].v + D[X'].v}{2.0} $$ [S1, unofficial].
3. If $l_{min} \neq l_{max}$, the vertex lies on a boundary [S1, unofficial]. Find the finest level logical dual cell $D'$ that contains the vertex position $oct[X'].p$ [S1, unofficial].
4. Compute the value as the average of all vertices of the dual cell $D'$:
   $$ oct[X'].v = \frac{\sum_{v \in D'.vertices} v.v}{\text{count}(D'.vertices)} $$ [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def finest_level_lerp(D0, DX_prime, finest_l):
    # D0 is the finer side octant, DX_prime is the coarser side octant
    l_min = min(D0.l, DX_prime.l)
    l_max = max(D0.l, DX_prime.l)
    
    if l_min == l_max:
        # Not a boundary between different levels
        return (D0.v + DX_prime.v) / 2.0
    else:
        # Boundary case: find the finest level dual cell containing the vertex
        D_prime = find_dual_cell(finest_l, DX_prime.p)
        # Average all vertex values in the dual cell
        values = [v.v for v in D_prime.vertices]
        return sum(values) / len(values)

def find_dual_cell(finest_l, position):
    # Returns the logical dual cell at the finest level containing position.
    # Exact grid traversal depends on the AMR implementation [G].
    pass
```

**Parameters and Edge Cases:**
- `finest_l`: The global finest level of the AMR dataset [S1, unofficial].
- Pitfall: This method does not support ray-isosurface intersections directly, as the interpolant is defined by leaf cells only on the boundary, making ray-isosurface intersections unclear [S1, unofficial].

## Subtopics

### Current-Sample Leaf-Level Interpolation
This variant performs interpolation on the leaf level specific to each sample point rather than using a fixed finest level for the vertex [S2, unofficial]. It is adaptive and locally trilinear, but discontinuous across level boundaries [S2, unofficial]. In regions except boundaries, it is identical to trilinear interpolation on that region’s leaf level [S2, unofficial]. It is simple and fast but lacks the continuity of Finest Level Lerp [S2, unofficial].

## Operating characteristics
- **Time Complexity:** Fast and trivially simple to code [S1, unofficial]. The cost depends on finding the dual cell and averaging its vertices [S1, unofficial].
- **Memory Complexity:** Not given in the sources [S1, unofficial].
- **Strengths:** Qualitatively one of the best methods found for calculating the coarser side octant's value; removes ghost artifacts by using actual leaf cells only on the boundary [S1, unofficial].
- **Limitations:** Unclear how to perform ray-isosurface intersections with this interpolant [S1, unofficial].
- **When to use:** Default choice for coarser side octant value calculation in the referenced AMR volume rendering implementation [S1, unofficial].

## Background
Originating from research on CPU isosurface ray tracing of AMR data, this method is described in the context of OSPRay's volume rendering techniques [S1, unofficial]. It is used by default for calculating the coarser side octant's value in the referenced results [S1, unofficial].

## Sources
[S1] PDF CPU Isosurface Ray Tracing of Adaptive Mesh Refinement Da, https://www.sci.utah.edu/~feng/assets/papers/Fen-AMR-VIS18.pdf, fetched 2026-10-26 (unofficial)
[S2] CPU volume rendering of adaptive mesh refinement data, https://www.researchgate.net/publication/321321949_CPU_volume_rendering_of_adaptive_mesh_refinement_data, fetched 2026-10-26 (unofficial)
