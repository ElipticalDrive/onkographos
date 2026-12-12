# Vector Normalization

Also called: MaxIndex, Normalize 3-tuple, PV.unitize, Sun Direction Normalization

## Overview
Vector normalization computes the unit vector of a 3D input or identifies its dominant axis, serving as a prerequisite for compression, rendering, and geometric operations [S1][S2, S3, unofficial]. It differs from [Octahedral Normal Encoding](5029-octahedral-normal-encoding.md) by producing a full 3D float vector rather than a compressed 2D representation, and from [VolPack Normal Vector Encoding/Decoding](5078-volpack-normal-vector-encoding-decoding.md) by not using specific texture storage formats [G]. It handles degenerate zero-length vectors by returning a zero vector or leaving the input unchanged, depending on the implementation variant [S3, S8, unofficial].

## How it works
### Inputs and Outputs
- **Input**: A 3D vector $\mathbf{v} = (v_x, v_y, v_z)$, typically stored as floating-point components [S1][S3, unofficial].
- **Output**: A normalized vector $\mathbf{u}$ such that $\|\mathbf{u}\| = 1$, or an index indicating the maximum component [S1][S2, S3, unofficial].

### Data Structures
- **Vector**: A structure or array of three numeric values; in-place variants modify the input buffer directly [S2, unofficial].

### Steps
1. Compute the magnitude (L2 norm) of the input vector $\mathbf{v}$:
   $$ n = \sqrt{v_x^2 + v_y^2 + v_z^2} $$
2. Check for degeneracy: if $n < \epsilon$, return the zero vector $(0, 0, 0)$ [S3, unofficial] or return the vector unchanged [S8, unofficial].
3. Divide each component by $n$:
   $$ u_i \leftarrow \frac{v_i}{n} \quad \text{for } i \in \{x, y, z\} $$
4. For grid normalization, iterate over all active voxels in the volume grid, apply the standard normalization to each vector value, and store the result in a dictionary keyed by coordinate with a background value of $(0,0,0)$ [S3, unofficial].
5. For MaxIndex, compare the absolute values of the components $|v_x|, |v_y|, |v_z|$ and return the index (0, 1, or 2) corresponding to the component with the largest absolute value [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def normalize_vector(v: tuple, epsilon: float = 1e-7) -> tuple:
    """Standard Euclidean normalization. Returns (0,0,0) if near-zero [S3, unofficial]."""
    x, y, z = v
    n = math.sqrt(x*x + y*y + z*z)
    if n < epsilon:
        return (0.0, 0.0, 0.0)
    inv_n = 1.0 / n
    return (x * inv_n, y * inv_n, z * inv_n)

def normalize_vector_inplace(v: list, epsilon: float = 1e-7) -> list:
    """In-place normalization. Modifies input buffer directly [S2, unofficial]."""
    x, y, z = v[0], v[1], v[2]
    n = math.sqrt(x*x + y*y + z*z)
    if n < epsilon:
        v[0] = 0.0
        v[1] = 0.0
        v[2] = 0.0
        return v
    inv_n = 1.0 / n
    v[0] = x * inv_n
    v[1] = y * inv_n
    v[2] = z * inv_n
    return v

def max_index(v: tuple) -> int:
    """Returns the index of the component with the maximum absolute value [S1]."""
    x, y, z = abs(v[0]), abs(v[1]), abs(v[2])
    if x >= y and x >= z:
        return 0
    elif y >= z:
        return 1
    else:
        return 2

# Grid normalization iterates over active voxels, applies _vec_normalize,
# and stores results in a dictionary keyed by coordinate with background (0,0,0) [S3, unofficial].
```

### Parameters
- **Epsilon ($\epsilon$)**: Threshold for zero-length detection. The Voxel Engine implementation uses $e = 0.0000001d$ to snap near-zero components to exactly zero [S8, unofficial].
- **Vector Type**: Typically float32 or float64 [S1].

### Edge Cases and Pitfalls
- **Zero Vector**: Dividing by zero magnitude causes NaN or infinity; implementations check magnitude against epsilon before division [S3, S8, unofficial].
- **In-Place Modification**: Modifying the input vector directly can break algorithms expecting the original magnitude [S2, unofficial].
- **L-Infinity Degeneracy**: If the surface normal is perpendicular to the view direction, the L-infinity norm is 0; this case is ignored or assumed not to occur in valid rendering contexts [S6, unofficial].

## Subtopics

### Vector Normalization for Simplification
Preprocessing step applied to vector field data before mesh simplification to standardize magnitude and range [S5]. It finds the vector with the maximum length in the dataset, scales all vectors so that the maximum length becomes 1, and shifts the scaled vectors into the unit interval $[0, 1]$ using the affine transformation $0.5 \mathbf{v} + 0.5$ [S5].

### L-Infinity Vector Normalization
Scales projected eigenvectors using the L-infinity norm $\|v\|_\infty = \max(|v_x|, |v_y|)$ to ensure one component is exactly 1 or -1, preventing numerical instability and allowing storage in 8-bit textures [S6, unofficial]. Formula: $v_{\lambda_i}'' = v_{\lambda_i}' / \|v_{\lambda_i}'\|_\infty$ [S6, unofficial]. The scaled eigenvectors are mapped to range $[0,1]$ and stored in RGBA channels of an 8-bit texture [S6, unofficial]. If the surface normal is perpendicular to the view direction, the L-infinity norm is 0; this case is ignored/handled by not scaling or assuming it doesn't occur in valid rendering contexts [S6, unofficial].

### Direction Normalization for SH
Not given in the sources.

### Vector3D Primitive Normalization
In the Voxel Engine implementation, the constructor normalizes near-zero components by snapping components with absolute value less than $e = 0.0000001d$ to exactly zero [S8, unofficial]. Normalization scales the vector by $1/\text{length}$; if length is 0, it returns the vector unchanged [S8, unofficial]. It also supports projection onto a player's view plane using dot product $a \cdot b = a_x b_x + a_y b_y + a_z b_z$ and cross product $a \times b = (a_y b_z - a_z b_y, a_z b_x - a_x b_z, a_x b_y - a_y b_x)$ for 2D coordinate extraction [S8, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Not given in the sources.
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.

## Background
Vector normalization is a fundamental linear algebra operation widely used in computer graphics, physics simulation, and volume rendering [G]. It appears in various forms across libraries like OpenVDB [S1], Julia-based renderers [S3, unofficial], and custom volume rendering engines [S2, S8, unofficial]. Specific variants like L-infinity normalization are used in tensor field visualization to enable efficient texture storage [S6, unofficial].

## Sources
[S1] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
[S2] chloearluck/volume_rendering, https://github.com/chloearluck/volume_rendering, fetched 2026-10-24 (unofficial)
[S3] tobiasosborne/Lyr.jl, https://github.com/tobiasosborne/Lyr.jl, fetched 2026-10-26 (unofficial)
[S4] mingderwang/theme1, https://github.com/mingderwang/theme1, fetched 2026-10-27 (unofficial)
[S5] Segment-based tetrahedral meshing and rendering, https://doi.org/10.1145/1174429.1174507, fetched 2026-11-06
[S6] Image-Space Tensor Field Visualization Using a LIC-like Method, https://doi.org/10.1007/978-3-642-21608-4_11, fetched 2026-10-27 (unofficial)
[S7] ElenaViewSynthesis/4dgs, https://github.com/ElenaViewSynthesis/4dgs, fetched 2026-10-28 (unofficial)
[S8] edgorman/Voxel-Engine, https://github.com/edgorman/Voxel-Engine, fetched 2026-10-27 (unofficial)
