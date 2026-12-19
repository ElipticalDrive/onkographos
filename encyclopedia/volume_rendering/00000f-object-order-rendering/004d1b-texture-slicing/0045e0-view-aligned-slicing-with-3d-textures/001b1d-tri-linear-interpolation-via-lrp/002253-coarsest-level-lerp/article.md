# Coarsest-Level Lerp
## Overview
Coarsest-Level Lerp computes the value of a coarser-side octant vertex in Adaptive Mesh Refinement (AMR) volume rendering by performing trilinear interpolation on the coarsest level involved for any of the inputs [S1, unofficial]. It is one of four interpolation options introduced to guarantee continuous, adaptive, accurate, and locally rectilinear interpolants at AMR boundaries [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   Input: An octant `oct` at level `oct.l`, a point `oct[X].p` representing the vertex position, and a dual cell structure `D` containing level information `D[0].l` and `D[X].l` for the adjacent cells [S1, unofficial].
*   Output: The interpolated vertex value `oct[X].v` [S1, unofficial].

**Data Structures:**
*   `oct.l`: The integer level index of the current octant [S1, unofficial].
*   `oct[X].p`: The 3D spatial coordinate of the vertex [S1, unofficial].
*   `oct[X].v`: The scalar value stored at the vertex [S1, unofficial].
*   `D[i].l`: The integer level index of the dual cell associated with neighbor `i` [S1, unofficial].
*   `D[i].v`: The scalar value of the dual cell [S1, unofficial].

**Algorithm Steps:**
1.  Calculate the logical coordinate index `lX` by taking the minimum of the levels of the two adjacent dual cells:
    $$ lX = \min(D[0].l, D[X].l) $$ [S1, unofficial]
2.  Check if `lX` equals the current octant level `oct.l` [S1, unofficial].
3.  If `lX == oct.l`, the vertex lies on the boundary where the refinement levels match [S1, unofficial]. Set the vertex value to the average of the two adjacent dual cell values:
    $$ oct[X].v = \text{avg}(D[0].v, D[X].v) $$ [S1, unofficial]
4.  If `lX != oct.l`, perform trilinear interpolation on the calculated coarsest level `lX` using the vertex position:
    $$ oct[X].v = \text{lerpOnLevel}(lX, oct[X].p) $$ [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compute_coarser_side_vertex(oct, X, D):
    # Step 1: Calculate logical coordinate index
    lX = min(D[0].l, D[X].l)
    # Step 2 & 3: Check level match and average if equal
    if lX == oct.l:
        oct[X].v = (D[0].v + D[X].v) / 2.0
    else:
        # Step 4: Interpolate on the coarsest level involved
        oct[X].v = lerp_on_level(lX, oct[X].p)
    return oct[X].v

def lerp_on_level(level, point):
    # Find dual cell at given level for point
    D = find_dual(level, point)
    # Perform trilinear interpolation
    return D.lerp(point)

def find_dual(level, point):
    # Standard AMR dual cell lookup: finds the cell at `level` containing `point`
    # and returns a structure with cell values and geometry for interpolation.
    # Not given in the sources.
    pass
```

**Parameters and Edge Cases:**
*   **Performance Pitfall:** In most cases, multiple `lerpOnLevel` calls for different vertices will find the same dual cell `D` [S1, unofficial]. A performance-oriented implementation should detect this redundancy and replace the interpolation with direct averaging of the respective inputs [S1, unofficial].

## Subtopics

### [Finest Level Lerp](2945-finest-level-lerp.md)
Finest Level Lerp computes the value of a coarser-side octant vertex by averaging all leaf cells that touch the vertex. It solves the problem of ghost artifacts at level boundaries by ensuring the interpolant relies only on actual leaf data. Unlike Coarsest-Level Lerp, which interpolates using the coarsest level involved, this method uses the finest level, providing a qualitatively superior result that is fast and trivially simple to code. It is used by default in the referenced implementation.

### Current-Level Lerp
Current-Level Lerp performs interpolation on the leaf cell (current level) rather than the coarsest level, making the interpolant adaptive [S1, unofficial]. It calculates `lX = min(D[0].l, D[X].l)` and if `lX != oct.l`, it finds the leaf cell level via `findLeafCell(oct[X].p).l` before interpolating [S1, unofficial]. Unlike Coarsest-Level Lerp, which uses the coarsest involved level, this method adapts to the finest resolution present at the point, offering better local accuracy but potentially different continuity properties [S1, unofficial].

### Finest-Level Interpolation
Finest-Level Interpolation performs trilinear interpolation on a fixed logical level `l`, viewing the level as a structured grid where non-existing cells are defined via the Closest Existing Cell (CEC) operator [S2, unofficial]. It is cheap and continuous but not adaptive [S2, unofficial]. It differs from Coarsest-Level Lerp by allowing the selection of any fixed logical level rather than dynamically choosing the coarsest involved level, and by using CEC to handle missing data rather than relying on the AMR hierarchy's natural boundaries [S2, unofficial].

## Operating characteristics
Direct averaging is used when levels match, optimizing the common case where adjacent cells share the same refinement level [S1, unofficial].

## Background
It is one of four options introduced to guarantee continuous, adaptive, accurate, and locally rectilinear interpolants at AMR boundaries [S1, unofficial]. The method builds on the logical grid abstraction where each refinement level is viewed as a structured grid [S1, unofficial].

## Sources
[S1] PDF CPU Isosurface Ray Tracing of Adaptive Mesh Refinement Da, https://www.sci.utah.edu/~feng/assets/papers/Fen-AMR-VIS18.pdf, fetched 2026-10-26 (unofficial)
[S2] CPU volume rendering of adaptive mesh refinement data, https://www.researchgate.net/publication/321321949_CPU_volume_rendering_of_adaptive_mesh_refinement_data, fetched 2026-10-26 (unofficial)
