# Marching Cubes Ambiguity Resolution

Also called: Ambiguity Resolution for Marching Cubes, Marching Cubes Isosurface Tie-Breaking, Marching Cubes Tie-Breaking, Topological Ambiguity Resolution

## Overview
Marching Cubes Ambiguity Resolution is a deterministic tie-breaking rule applied to the Marching Cubes algorithm to resolve ambiguous triangulations when an isosurface value exactly equals a voxel value [S1, unofficial]. It prevents holes in the mesh caused by adjacent cubes selecting incompatible face triangulations for shared faces [S1, unofficial]. The method ensures that the connectivity of the surface is consistent with the underlying trilinear interpolant, specifically addressing cases where the standard lookup table fails to guarantee a consistent manifold [G].

## How it works
The method operates on the residuals between voxel values and the isovalue [S1, unofficial]. It modifies these residuals before the lookup table index is calculated to ensure that all eight corners of a cube are classified consistently, particularly when values are exactly at the isosurface threshold [S1, unofficial].

### Inputs and Outputs
- **Input**: A scalar field value $v_i$ for each of the 8 cube corners $i \in \{0, \dots, 7\}$, and the isosurface value $v_{iso}$ [S1, unofficial].
- **Output**: Modified residuals $r'_i$ used to determine the cube classification index [S1, unofficial].

### Data Structures
The algorithm processes 8 scalar values per cube [G]. No complex data structures are required beyond the local cube corner values [G].

### Steps
1. **Calculate Residuals**: For each of the eight cube corners, calculate the residual value $r_i$ by subtracting the isovalue from the voxel value:
   $$ r_i = v_i - v_{iso} $$
2. **Check for Exact Ties**: Determine if the residual is exactly zero. (The initial implementation checked if the magnitude was below machine epsilon, but this incorrectly affected nonzero values) [S1, unofficial].
3. **Apply Tie-Break**:
   - If the residual is exactly zero, replace it with a small positive value $\delta$ (typically $\epsilon_{mach}$ or a similar small positive constant) [S1, unofficial].
   - If the residual is nonzero, preserve its sign and magnitude exactly [S1, unofficial].
   $$ r'_i = \begin{cases} \delta & \text{if } r_i = 0.0 \\ r_i & \text{otherwise} \end{cases} $$
4. **Lookup Table Index**: Use the modified residuals $r'_i$ to determine the sign of each corner ($+1$ if $r'_i \ge 0$, $-1$ if $r'_i < 0$) and calculate the standard 8-bit lookup table index [S1, unofficial].
5. **Triangulation**: Use the resulting index to retrieve the triangle configuration from the lookup table. For the 8 ambiguous cases, the topology is consistent with the field bilinearly/trilinearly interpolated from the vertices [S2, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def resolve_marching_cubes_ambiguity(voxel_values, isovalue):
    """
    Resolve Marching Cubes ambiguity for a single cube.
    
    Args:
        voxel_values: Array of 8 scalar values for the cube corners.
        isovalue: The isosurface threshold value.
        
    Returns:
        modified_residuals: Array of 8 modified residuals for classification.
    """
    # Step 1: Calculate residuals
    residuals = voxel_values - isovalue
    
    # Step 2 & 3: Apply tie-break
    # Restrict replacement to exact zeros to preserve scale invariance [S1, unofficial].
    # The flawed implementation used np.abs(residuals) < epsilon_mach, 
    # which incorrectly forced nonzero near-zero values to positive epsilon.
    epsilon_mach = np.spacing(1.0)
    modified_residuals = np.where(residuals == 0.0, epsilon_mach, residuals)
    
    return modified_residuals

def classify_cube(modified_residuals):
    """
    Classify cube based on modified residuals.
    """
    # Determine sign: +1 if >= 0, 0 if < 0
    signs = np.where(modified_residuals >= 0, 1, 0)
    
    # Calculate lookup table index (bitmask)
    index = 0
    for i in range(8):
        index |= (signs[i] << i)
        
    return index
```

### Parameters
- **Machine Epsilon ($\epsilon_{mach}$)**: The smallest representable difference between 1.0 and the next larger floating-point number [G]. For IEEE 754 double precision, this is $2^{-52} \approx 2.22 \times 10^{-16}$ [G].
- **Tie-Break Value ($\delta$)**: Typically set to $\epsilon_{mach}$ or a small positive constant [S1, unofficial].

### Edge Cases and Pitfalls
- **Scale Invariance**: Applying the tie-break to non-zero residuals (values where $|value - level| < \epsilon_{mach}$ but not exactly zero) breaks scale invariance [S1, unofficial]. If the scalar field is multiplied by a small positive scale factor, near-isosurface values may be incorrectly forced to positive epsilon, changing the surface topology or causing "No surface found" errors [S1, unofficial]. The implementation must restrict the deterministic tie-break to actual zero residuals (or preserve the sign of every nonzero residual) [S1, unofficial].
- **Exact Zeros**: If a voxel value exactly equals the isovalue, the residual is exactly 0 [S1, unofficial]. Without resolution, adjacent cubes may disagree on the sign of this corner, leading to cracks [S1, unofficial].

## Operating characteristics
- **Time Complexity**: $O(1)$ per cube [G]. The additional check and replacement are constant-time operations [G].
- **Memory Complexity**: $O(1)$ per cube [G]. No additional storage is required beyond the local residuals [G].
- **Strengths**: Guarantees manifold connectivity for ambiguous cases; prevents visual artifacts (holes/cracks) in the mesh [S1, unofficial].
- **Limitations**: Introduces a dependency on floating-point precision; incorrect implementation (forcing all small values to positive) breaks scale invariance [S1, unofficial].

## Background
The original Marching Cubes algorithm by Lorensen and Cline identified 256 possible cases for a cube, reduced by symmetry to 14 essentially different ones [S2, unofficial]. However, ambiguous faces were not always treated the same on adjacent cubes, creating cracks in the surface [S2, unofficial]. Hamann and Nielson showed how to resolve this ambiguity by choosing contour lines consistent with bilinear interpolation [S2, unofficial]. Nielson further showed how to triangulate the interior of a cube consistent with trilinear interpolation [S2, unofficial]. The specific tie-breaking rule for exact isosurface values discussed here was implemented in scikit-image to fix issues where adjacent cubes selected incompatible face triangulations [S1, unofficial].

## Sources
[S1] Fix marching cubes ties at isosurface values, https://github.com/scikit-image/scikit-image/pull/8275, fetched 2026-10-26 (unofficial)
[S2] Progress in Scientific Visualization, https://digital.library.unt.edu/ark:/67531/metadc874140/?q=vector field volume rendering, fetched 2026-10-28 (unofficial)
