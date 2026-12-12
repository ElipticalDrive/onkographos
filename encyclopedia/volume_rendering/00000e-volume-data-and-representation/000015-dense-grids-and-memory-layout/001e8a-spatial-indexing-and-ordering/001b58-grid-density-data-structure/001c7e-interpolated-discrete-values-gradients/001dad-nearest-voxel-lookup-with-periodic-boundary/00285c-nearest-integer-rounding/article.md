# Nearest Integer Rounding

Also called: Round, Round to nearest integer

## Overview
Nearest Integer Rounding rounds a 3D vector to the nearest integer coordinates [S1]. It serves as the core quantization step in [Nearest Voxel Lookup with Periodic Boundary](1573-nearest-voxel-lookup-with-periodic-boundary.md), providing the integer coordinates required for grid access [G]. Unlike [Nearest Neighbor Interpolation](5891-nearest-neighbor-interpolation.md), this method strictly identifies the single nearest integer lattice point without weighted blending [G]. It differs from [Boundary-Safe Voxel Access](19620-boundary-safe-voxel-access.md) by not inherently handling clamping or out-of-bounds errors, relying instead on the parent context to manage boundary conditions [G].

## How it works
**Inputs:** A 3D vector `xyz` of type `Vec3<double>`, `Vec3<float>`, or `Vec3<RealT>` representing continuous coordinates [S1].
**Outputs:** A coordinate type `CoordT` (typically an integer type like `int32_t` or `int64_t`) representing the rounded integer indices $(i, j, k)$ [S1].

**Data Structures:**
The input is a vector of three floating-point components, and the output is a vector of three integer components [S1]. No auxiliary memory structures are required [G].

**Steps:**
1. Extract the $x$, $y$, and $z$ components from the input vector `xyz` [G].
2. For each component, compute the nearest integer using standard arithmetic rounding [S1].
3. Pack the three rounded integers into the output `CoordT` structure [G].

**Formulas:**
For each component $c \in \{x, y, z\}$:
$$ c_{out} = \text{round}(c_{in}) $$
Where $\text{round}(x)$ returns the nearest integer to $x$ [S1].

**Parameters:**
Not given in the sources.

**Edge Cases and Pitfalls:**
1. **Tie-breaking:** When the fractional part is exactly $0.5$, the rounding direction varies by language/runtime [G]. In C++ `std::round`, halfway cases are rounded away from zero [G]. In Python `round()`, they are rounded to the nearest even integer [G]. Implementers must ensure consistency with the rest of the pipeline [G].
2. **Precision:** For very large coordinates, floating-point precision loss may cause `round()` to behave unexpectedly if the input exceeds the precision limits of the floating-point type relative to the integer type [G].
3. **Negative Zero:** Rounding $-0.0$ results in $0$ (or $-0$ in some integer representations), which is functionally equivalent for indexing [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def round_vector(xyz):
    """
    Rounds a 3D vector to the nearest integer coordinates.
    
    Args:
        xyz: A tuple or list of three floats (x, y, z).
        
    Returns:
        A tuple of three integers (ix, iy, iz).
    """
    # Tie-breaking for exact 0.5 fractions varies by language/runtime [G]
    ix = int(math.floor(xyz[0] + 0.5))
    iy = int(math.floor(xyz[1] + 0.5))
    iz = int(math.floor(xyz[2] + 0.5))
    return (ix, iy, iz)
```

## Subtopics

### Ceil
Returns the ceiling of a floating-point value as an `int32_t` [S1]. It rounds up to the nearest integer greater than or equal to the input [G]. Useful when the next voxel in the positive direction is required [G].

### Fract
Returns the fractional part of a floating-point value [S1]. Often used in conjunction with `Floor` or `Round` to recover the offset from the integer grid point [G].

### Voxel Wall Anchor Snapping
A method to snap an intersection point on a voxel face to the center of that voxel's face (value 0.5) for collision or placement purposes [S2, unofficial]. It handles negative coordinates by subtracting 0.5, and non-negative coordinates by adding 0.5 [S2, unofficial].

**Steps:**
1. For each coordinate $c \in \{X, Y, Z\}$ of the intersection point [S2, unofficial]:
2. If $c \ge 0$: $c_{snapped} = \lfloor c \rfloor + 0.5$ [S2, unofficial]
3. If $c < 0$: $c_{snapped} = \lfloor c \rfloor - 0.5$ [S2, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def voxel_wall_anchor_snapping(point):
    """
    Snaps an intersection point to the center of a voxel face.
    
    Args:
        point: A tuple or list of three floats (x, y, z).
        
    Returns:
        A tuple of three floats representing the snapped coordinates.
    """
    x_decimal = int(point[0]) + 0.5 if point[0] >= 0 else int(point[0]) - 0.5
    y_decimal = int(point[1]) + 0.5 if point[1] >= 0 else int(point[1]) - 0.5
    z_decimal = int(point[2]) + 0.5 if point[2] >= 0 else int(point[2]) - 0.5
    return (x_decimal, y_decimal, z_decimal)
```
The source uses C-style casting `(int)`, which truncates toward zero [S2, unofficial].

## Operating characteristics
**Time Complexity:** $O(1)$ per component. The operation involves basic arithmetic and type conversion [G].
**Memory Complexity:** $O(1)$. No additional memory is allocated [G].
**Performance:** Not given in the sources.
**Strengths:** Simple, deterministic, and computationally inexpensive [G].
**Limitations:** Does not handle boundary conditions; requires external logic for clamping or wrapping [G]. Sensitive to floating-point precision issues for very large coordinates [G].

## Background
Originating from the OpenVDB library's math utilities [S1], this function is part of a broader set of geometric primitives used in volume data processing [G]. It is fundamental to grid-based volume rendering and simulation where continuous space must be discretized [G].

## Sources
[S1] OpenVDB: nanovdb::math Namespace Reference, https://openvdb.org/documentation/doxygen/namespacenanovdb_1_1math.html, fetched 2026-10-24
[S2] TerryLyons16/MonoGame_VoxelGameEngine, https://github.com/TerryLyons16/MonoGame_VoxelGameEngine, fetched 2026-10-27 (unofficial)
