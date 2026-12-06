# Adaptive Coordinate Conversion


## Overview
Adaptive Coordinate Conversion is a technique for visualizing 3D ultrasound datasets by dynamically transforming points from their native pyramidal coordinate system into a Cartesian grid during rendering [S1]. Unlike methods that rely on pre-interpolation or iterative mapping where one polar pixel maps to many Cartesian pixels, this approach leverages a direct one-to-one correspondence between grid rings to perform grid transformation [S2]. It is primarily used in GPU-accelerated raycasting to enable real-time visualization of volumetric data acquired in non-Cartesian geometries [S1].

## How it works
The method transforms points from a native pyramidal/polar grid (USPG) to a Cartesian grid (CG) for visualization [S1, S2].

### Inputs and Outputs
- **Input**: 3D ultrasound dataset defined in a native pyramidal/polar grid (USPG) [S1, S2].
- **Output**: Rendered image on a Cartesian grid (CG) [S1, S2].

### Data Structures
The method relies on the structural equivalence between the USPG and the target Cartesian Grid (CG) [S2].
- **USPG Structure**: Composed of concentric rings $R_n$ [S2].
- **Ring Indexing**: Each ring $R_n$ has a head ($H_n$) and a tail meeting on the positive X-axis [S2]. Numbering starts at the head and proceeds anti-clockwise [S2].
- **Grid Count**: Ring $R_n$ contains $n_g = 4(2^n - 1)$ grids [S2].
- **Head Recurrence**: The head element index $H_n$ is determined by:
  $$ H_{n+1} = H_n + 4(2^n - 1) $$
  where $H_1 = 0$ and $n = 1, 2, \dots, N/2$ [S2].
- **Parameters**: Not given in the sources.

### Steps
1. **Identify Ring Correspondence**: Determine the ring index $n$ for the current sample point in the USPG [S2]. The total number of grids in ring $R_n$ of the USPG is identical to the number of grids in the corresponding square ring of the Cartesian Grid [S2].
2. **Calculate Local Offset**: Determine the position of the sample point within ring $R_n$ relative to the head $H_n$ [S2].
3. **Map to Cartesian**: Use the one-to-one correspondence to map the USPG grid index directly to the Cartesian grid index [S2]. Since the grid counts are identical, no interpolation between multiple Cartesian pixels is required for the ring structure itself [S2].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_coordinate_conversion(uspg_ring, uspg_local_idx, max_ring):
    """
    Converts a point from USPG to Cartesian grid using direct one-to-one mapping.
    
    Args:
        uspg_ring: Ring index n for the sample point.
        uspg_local_idx: Local index within the ring (0 to n_g - 1).
        max_ring: Maximum ring index N/2 for bounds checking.
        
    Returns:
        Cartesian grid index corresponding to the USPG point.
    """
    if uspg_ring < 1 or uspg_ring > max_ring:
        raise ValueError("Ring index out of bounds")
        
    # Calculate the head index of the current ring using the recurrence relation
    # H_1 = 0
    # H_{n+1} = H_n + 4*(2^n - 1)
    head_idx = 0
    for n in range(1, uspg_ring):
        head_idx += 4 * (2**n - 1)
        
    # Total grids in this ring: n_g = 4*(2^n - 1)
    grids_in_ring = 4 * (2**uspg_ring - 1)
    
    # Validate local index
    if not (0 <= uspg_local_idx < grids_in_ring):
        raise ValueError("Local index out of bounds for ring")
        
    # Direct one-to-one mapping: Cartesian local index equals USPG local index
    cartesian_local_idx = uspg_local_idx
        
    # Return the mapped Cartesian index (head_idx + local offset)
    # In practice, this index is used to sample the Cartesian grid buffer.
    return head_idx + cartesian_local_idx
```

### Edge Cases and Pitfalls
- **Boundary Conditions**: The head and tail of the ring meet on the positive X-axis, requiring careful handling to ensure continuity across this boundary [S2].
- **Degenerate Input**: The method assumes a valid USPG structure where rings are well-defined [S2].

## Subtopics

### USPG to Cartesian Grid Mapping
A specific implementation of adaptive coordinate conversion for 2D/3D image reconstruction using algebraic algorithms [S2]. It differs from other variants by explicitly leveraging the one-to-one correspondence between USPG rings and Cartesian square rings, which have the same number of grids [S2]. This allows for a direct mapping without the need for interpolation or iterative techniques where one polar pixel maps to many Cartesian pixels [S2].

## Operating characteristics
- **Time Complexity**: $O(1)$ per sample point for the mapping calculation, assuming precomputed ring heads or efficient bit-shift operations for $2^n$ [G]. The overall complexity is dominated by the raycasting traversal [S1].
- **Memory Complexity**: Requires storage for the Cartesian grid, which has the same number of elements as the USPG grid, so memory usage is comparable to the native dataset size [S2].
- **Performance**: Enables real-time visualization on GPU by avoiding expensive pre-interpolation steps [S1]. The direct mapping reduces computational overhead compared to iterative methods [S2].
- **Strengths**: Simple, straightforward, and efficient. Eliminates artifacts associated with interpolation or iterative mapping [S2].
- **Limitations**: Limited to cases where the USPG and CG grid structures have a one-to-one correspondence [S2].

## Background
The technique was introduced by Lim et al. in the context of GPU-based raycasting for visualizing 3D ultrasound datasets [S1]. It was developed to address the challenge of rendering data acquired in a native pyramidal coordinate system, which is common in ultrasound imaging, onto a standard Cartesian grid for display [S1]. The specific USPG to Cartesian mapping variant was further detailed in work on uniformly sampled polar and cylindrical grids for algebraic reconstruction [S2].

## Sources
[S1] Volume Visualization: A Technical Overview with a Focus on ..., https://pmc.ncbi.nlm.nih.gov/articles/PMC3138940/, fetched 2026-10-27
[S2] Uniformly Sampled Polar and Cylindrical Grid Approach for 2D, 3D Image Reconstruction using Algebraic Algorithm, https://arxiv.org/abs/2208.12964v1, fetched 2026-10-27
