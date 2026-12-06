# Linear Sampling Method

Also called: 1D/2D Inverse Distance Interpolation for Tetrahedra, Linear Interpolation in Tetrahedral Cells

## Overview
The Linear Sampling Method is an accelerated interpolation technique for estimating scalar values within tetrahedral cells during direct volume ray casting [S1]. It exploits the linearity of scalar change in any direction within a tetrahedron to avoid expensive repeated 3D inverse distance interpolations [S1]. It sets itself apart from the conventional 3D inverse distance method by decomposing the 3D estimation into cheaper 2D and 1D operations, leveraging intersection test results to minimize computational overhead [S1].

## How it works
**Inputs and Outputs:**
- Input: A tetrahedral cell defined by four vertices with associated scalar values, a ray segment passing through the cell defined by entry and exit points, and a target sampling point on this segment [S1].
- Output: The estimated scalar value at the target sampling point [S1].

**Data Structures:**
The tetrahedral cell data is stored in two arrays containing vertex coordinates and scalar values [S1]. Standard implementation requires access to vertex positions and scalars for the four corners and the three vertices of the two triangular faces intersected by the ray [S1].

**Method Steps:**
1. **Identify Intersected Faces:** Determine which two triangular faces of the tetrahedron the ray enters and exits [S1].
2. **Estimate Entry Scalar:** Perform 2D inverse distance interpolation using the scalar values at the three vertices of the entry face and the entry point position to estimate the scalar value at the entry point [S1].
3. **Estimate Exit Scalar:** Perform 2D inverse distance interpolation using the scalar values at the three vertices of the exit face and the exit point position to estimate the scalar value at the exit point [S1].
4. **Estimate Point Scalar:** Perform 1D inverse distance interpolation along the line segment connecting the entry and exit points using the estimated entry and exit scalars and the target point position to estimate the scalar value at the target point [S1].

**Formulas:**
The method uses inverse distance interpolation [S1]. For a set of $n$ known points $V_i$ with values $S_i$ and a query point $P$, the estimate is:
$$ S(P) = \frac{\sum_{i=1}^{n} \frac{S_i}{d_i^k}}{\sum_{i=1}^{n} \frac{1}{d_i^k}} $$
where $d_i = \| P - V_i \|$ is the Euclidean distance, and $k$ is the power parameter [G].
For the **2D step** (Face Interpolation), given face vertices $V_1, V_2, V_3$ with scalars $S_1, S_2, S_3$ and intersection point $P_{face}$:
$$ S_{face} = \frac{\sum_{j=1}^{3} \frac{S_j}{\| P_{face} - V_j \|^k}}{\sum_{j=1}^{3} \frac{1}{\| P_{face} - V_j \|^k}} $$
For the **1D step** (Line Interpolation), given entry point $P_{in}$ with scalar $S_{in}$, exit point $P_{out}$ with scalar $S_{out}$, and target point $P$ on the segment:
$$ S(P) = \frac{\frac{S_{in}}{\| P - P_{in} \|^k} + \frac{S_{out}}{\| P - P_{out} \|^k}}{\frac{1}{\| P - P_{in} \|^k} + \frac{1}{\| P - P_{out} \|^k}} $$

**Parameters:**
- Sampling interval $D_t$: The method's performance relative to the conventional method depends on $D_t$ [S1].
- Power $k$: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** Division by zero occurs if the sampling point $P$ coincides exactly with $P_{in}$ or $P_{out}$. Guard clauses returning the precomputed scalar are required [G].
- **Intersection Reuse:** The method calculates values at very low cost by utilizing the results of computations performed during the intersection tests [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def linear_sampling_method(vertices, scalars, ray_entry, ray_exit, point_p, k=2):
    """
    Estimate scalar at point_p inside a tetrahedron using Linear Sampling Method.
    
    Args:
        vertices: List of 4 vertex coordinates [V0, V1, V2, V3].
        scalars: List of 4 scalar values [S1].
        ray_entry: Point P_in where ray enters the tetrahedron.
        ray_exit: Point P_out where ray exits the tetrahedron.
        point_p: Point P where scalar is estimated.
        k: Power for inverse distance weighting.
        
    Returns:
        Estimated scalar value.
    """
    # 1. Identify intersected faces
    # Face identification logic is not provided in the source; it must be implemented via standard ray-tetrahedron intersection [S1].
    # We assume entry_face_indices and exit_face_indices are provided by the intersection step.
    entry_face_indices = [0, 1, 2]  # Example: vertices V0, V1, V2
    exit_face_indices = [0, 1, 3]    # Example: vertices V0, V1, V3 (sharing edge V0-V1)
    
    entry_face_vertices = [vertices[i] for i in entry_face_indices]
    entry_face_scalars = [scalars[i] for i in entry_face_indices]
    
    exit_face_vertices = [vertices[i] for i in exit_face_indices]
    exit_face_scalars = [scalars[i] for i in exit_face_indices]
    
    # 2. Estimate scalar at entry point (2D IDW)
    s_in = inverse_distance_weighted(entry_face_vertices, entry_face_scalars, ray_entry, k)
    
    # 3. Estimate scalar at exit point (2D IDW)
    s_out = inverse_distance_weighted(exit_face_vertices, exit_face_scalars, ray_exit, k)
    
    # 4. Estimate scalar at point P (1D IDW)
    dist_in = distance(point_p, ray_entry)
    dist_out = distance(point_p, ray_exit)
    
    # Guard against division by zero [G]
    if dist_in < 1e-9:
        return s_in
    if dist_out < 1e-9:
        return s_out
        
    # 1D IDW formula
    weight_in = 1.0 / (dist_in ** k)
    weight_out = 1.0 / (dist_out ** k)
    
    s_p = (s_in * weight_in + s_out * weight_out) / (weight_in + weight_out)
    
    return s_p

def inverse_distance_weighted(face_vertices, face_scalars, point, k):
    """Standard IDW interpolation for a face."""
    numerator = 0.0
    denominator = 0.0
    
    for v, s in zip(face_vertices, face_scalars):
        d = distance(point, v)
        if d < 1e-9:
            return s
        w = 1.0 / (d ** k)
        numerator += s * w
        denominator += w
        
    return numerator / denominator

def distance(p1, p2):
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2)**0.5
```

## Subtopics

### Inverse Distance Weighted Interpolation
A scheme where the value of the underlying function at a point is estimated as a weighted sum of values at nearby points, with influence decreasing as distance increases [G]. It sets itself apart from other interpolation methods by explicitly weighting contributions by geometric distance rather than relying on local polynomial fitting or grid structure [G]. Choose this when smooth interpolation from scattered data is needed [Link](2336-inverse-distance-weighted-interpolation.md).

## Operating characteristics
- **Time Complexity**: The method reduces the complexity of interpolation inside a tetrahedron from a full 3D IDW calculation to two 2D IDW calculations and one 1D IDW calculation [S1].
- **Measured Performance**: The method is faster than the conventional method for equi-distant sampling schemas only when the sampling interval $D_t$ is small [S1]. It may perform worse than the conventional method for mid-point sampling schemas in theory, but performs better in practice because the values needed are calculated at very low cost by utilizing the results of computations performed during intersection tests [S1].
- **Strengths**: Significant speedup for dense sampling (small $D_t$) due to reuse of intersection data [S1].
- **Limitations**: Performance gain is conditional on sampling density [S1].
- **When to use**: Use when high-frequency sampling (small $D_t$) is required within tetrahedral volumes and intersection tests are already being performed [S1].
- **When not to use**: Use with caution for very sparse sampling where the overhead of 2D/1D calls outweighs the benefit of avoiding a single 3D call [S1].

## Background
The Linear Sampling Method was introduced in the context of direct volume rendering of unstructured grids [S1]. It was developed to address the computational expense of repeated 3D inverse distance interpolation within tetrahedral cells [S1]. The method exploits the linear change of scalar values in any direction within a tetrahedral cell, a property inherent to the linear nature of the underlying scalar field representation in such cells [S1].

## Sources
[S1] Direct volume rendering of unstructured grids, https://doi.org/10.1016/s0097-8493(03)00034-7, fetched 2026-10-24
