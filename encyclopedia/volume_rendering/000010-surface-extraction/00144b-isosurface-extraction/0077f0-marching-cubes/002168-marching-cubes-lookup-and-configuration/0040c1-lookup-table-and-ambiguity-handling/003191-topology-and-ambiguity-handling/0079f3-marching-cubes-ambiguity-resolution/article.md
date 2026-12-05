# Marching Cubes Ambiguity Resolution

Also called: Ambiguity Resolution for Marching Cubes, Marching Cubes Isosurface Tie-Breaking, Marching Cubes Tie-Breaking, Topological Ambiguity Resolution

## Overview
Marching Cubes Ambiguity Resolution is a deterministic tie-breaking rule applied to the Marching Cubes algorithm to resolve ambiguous triangulations when an isosurface value exactly equals a voxel value [S1, unofficial]. It prevents holes in the mesh caused by adjacent cubes selecting incompatible face triangulations for shared faces [S1, unofficial]. The method ensures that the topology of the extracted surface is consistent with the underlying interpolated field, specifically addressing cases where standard lookup tables fail to agree on shared edges [S2, unofficial].

## How it works
The method modifies the cube classification step of the Marching Cubes algorithm [S1, unofficial]. It operates on the residuals between voxel values and the isovalue to determine the sign used for lookup table indexing [S1, unofficial].

**Inputs and Outputs:**
*   **Input:** The eight voxel values $v_0, \dots, v_7$ at the corners of a single cube, and the isovalue $L$ [S1, unofficial].
*   **Output:** A modified set of residuals $r'_0, \dots, r'_7$ used to compute the cube configuration index [S1, unofficial].

**Steps:**
1.  For each corner $i \in \{0, \dots, 7\}$, compute the residual $r_i = v_i - L$ [S1, unofficial].
2.  If $r_i$ is exactly zero, replace it with a small positive value $\epsilon$ to break the tie deterministically [S1, unofficial].
3.  Use the sign of the modified residuals to calculate the lookup-table index for cube classification [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def resolve_marching_cubes_ambiguity(voxel_values, isovalue):
    """
    Resolves Marching Cubes ambiguity by applying a deterministic tie-break
    for residuals that are exactly zero.
    """
    # Step 1: Calculate residuals
    residuals = voxel_values - isovalue
    
    # Step 2: Apply corrected tie-breaking rule
    # Machine epsilon for float64
    eps_mach = np.spacing(1.0)
    
    # Restrict tie-break to actual zero residuals to preserve scale invariance
    zero_mask = residuals == 0.0
    residuals[zero_mask] = eps_mach
    
    # Step 3: The modified residuals are used to determine the sign
    # for the lookup table index (typically sign(residual) > 0)
    return residuals
```

**Parameters:**
*   $\epsilon_{mach}$: Machine epsilon, typically `np.spacing(1.0)` in Python/NumPy [S1, unofficial].
*   Tie-break value: A small positive value, often set to $\epsilon_{mach}$ itself [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Scale Invariance Violation:** Applying the tie-break to nonzero residuals (values where $|v_i - L| < \epsilon_{mach}$ but not exactly zero) breaks scale invariance [S1, unofficial]. If the scalar field is multiplied by a small positive scale factor, near-isosurface values may be incorrectly forced to positive epsilon, changing the surface topology or causing "No surface found" errors [S1, unofficial].
*   **Correct Implementation:** The deterministic tie-break must be restricted to actual zero residuals (or preserve the sign of every nonzero residual) to maintain scale invariance [S1, unofficial]. The initial reference implementation incorrectly forced all values with magnitude below machine epsilon to positive epsilon [S1, unofficial].
*   **Topological Consistency:** The method chooses contour lines on a face so that their topology is consistent with the field bilinearly interpolated from the four vertices [S2, unofficial]. It also triangulates the interior of the cube to be consistent with the trilinearly interpolated field [S2, unofficial].

## Operating characteristics
*   **Strengths:** Eliminates cracks and holes in the mesh caused by inconsistent face triangulations on shared edges [S1, unofficial]. Ensures deterministic output [S1, unofficial].
*   **Limitations:** If implemented incorrectly (applying to nonzero residuals), it breaks scale invariance and can alter the surface topology for scaled fields [S1, unofficial].
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.

## Background
The original Marching Cubes algorithm identified 256 possible cases for a cube, reduced to 14 essentially different ones by symmetry [S2, unofficial]. Ambiguous faces were not always treated the same on adjacent cubes, creating cracks in the surface [S2, unofficial]. Hamann and Nielson showed how to resolve this ambiguity by choosing contour lines consistent with bilinear interpolation [S2, unofficial]. Nielson further showed how to triangulate the interior consistent with trilinear interpolation [S2, unofficial]. The specific tie-breaking implementation discussed here addresses practical issues in software libraries like scikit-image, where exact zero residuals could lead to inconsistent classifications [S1, unofficial].

## Subtopics

### [Hermite Dual Marching Cubes](2197-hermite-dual-marching-cubes.md)
Uses gradient information to resolve ambiguities, providing smoother surfaces compared to standard tie-breaking [G]. Choose when surface smoothness is prioritized over strict topological consistency with bilinear or trilinear interpolation [G].

### [Marching Cubes with Disjoint Patch Decomposition](5004-marching-cubes-with-disjoint-patch-decomposition.md)
Decomposes the cube into disjoint patches to handle ambiguities, offering a different topological guarantee [G]. Choose when patch-based decomposition aligns with the rendering pipeline [G].

## Sources
[S1] Fix marching cubes ties at isosurface values, https://github.com/scikit-image/scikit-image/pull/8275, fetched 2026-10-26 (unofficial)
[S2] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
