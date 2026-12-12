# AABB Representation (Min/Max)
Also called: AABB Class, AABB Data Structure, AABox, Axis-Aligned Bounding Box data structure, Axis-Aligned Box, Cuboidal Canvas, Min/Max corners, Slab representation

## Overview
The AABB Representation (Min/Max) is a data structure that defines an axis-aligned bounding box using the minimum and maximum coordinate values along each of the three spatial axes [S2, unofficial]. It serves as the fundamental geometric primitive for spatial acceleration in ray tracing [S4, unofficial] and voxel-based procedural generation [S1], representing the box as the intersection of three orthogonal slabs [S2, unofficial]. It is preferred over point-plus-dimensions (centroid + size) representations because computing the bounding box enclosing two other boxes is trivial, requiring only component-wise min/max operations rather than extra arithmetic [S2, unofficial].

## How it works
**Inputs:** Two 3D points defining opposite corners of the box (typically lower-left-back and upper-right-front), or a center point and dimensions [G].
**Outputs:** A structured object containing the boundary coordinates [G].

**Data Structures:**
Sources describe several variations of the internal layout, all storing 6 scalar values (3 min, 3 max) [S1][S2, unofficial][S4, unofficial]:

1.  **Array-based (Slab) Layout:** Three arrays of two floats each. `x_minmax[2]` stores $x_{min}$ at index 0 and $x_{max}$ at index 1. Similarly for `y_minmax[2]` and `z_minmax[2]` [S2, unofficial].
2.  **Vector-based Layout:** Two 3D vectors, `lb` (lower bound) and `ub` (upper bound), each containing 3 floats [S4, unofficial].
3.  **Object-based Layout:** A `Pos` object for `topLeft` and a `Pos` object for `bottomRight`, often accompanied by metadata fields like `id` (string) and `material` (string) in procedural generation contexts [S1].

**Numbered Steps for Construction:**
1.  Initialize the structure with the minimum coordinates $(x_{min}, y_{min}, z_{min})$ and maximum coordinates $(x_{max}, y_{max}, z_{max})$ [G].
2.  If constructing from a center point $(c_x, c_y, c_z)$ and dimensions $(w, h, d)$, compute:
    $$ x_{min} = c_x - w/2, \quad x_{max} = c_x + w/2 $$
    $$ y_{min} = c_y - h/2, \quad y_{max} = c_y + h/2 $$
    $$ z_{min} = c_z - d/2, \quad z_{max} = c_z + d/2 $$ [G].
3.  If constructing from a sphere with center $C$ and radius $r$:
    $$ min = C - r, \quad max = C + r $$
    (Component-wise subtraction/addition) [G].
4.  If merging two AABBs ($A$ and $B$), compute the enclosing box:
    $$ min_{new} = \min(min_A, min_B) $$
    $$ max_{new} = \max(max_A, max_B) $$
    (Component-wise) [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class AABB:
    def __init__(self, min_coords, max_coords):
        """
        Initialize AABB with min and max vectors.
        min_coords: list/tuple of 3 floats [x_min, y_min, z_min]
        max_coords: list/tuple of 3 floats [x_max, y_max, z_max]
        """
        self.min = list(min_coords)
        self.max = list(max_coords)

    def enclosing(self, other):
        """
        Compute the smallest AABB that contains both this AABB and other.
        Returns a new AABB instance.
        """
        new_min = [
            min(self.min[0], other.min[0]),
            min(self.min[1], other.min[1]),
            min(self.min[2], other.min[2])
        ]
        new_max = [
            max(self.max[0], other.max[0]),
            max(self.max[1], other.max[1]),
            max(self.max[2], other.max[2])
        ]
        return AABB(new_min, new_max)

    @staticmethod
    def from_sphere(center, radius):
        """
        Create an AABB from a sphere definition.
        center: list/tuple of 3 floats
        radius: float
        """
        new_min = [center[i] - radius for i in range(3)]
        new_max = [center[i] + radius for i in range(3)]
        return AABB(new_min, new_max)
```

**Edge Cases and Pitfalls:**
*   **Translation of Connections:** In procedural generation systems where AABBs contain "Connection" objects (e.g., doors, corridors), spatial translation of the AABB does not automatically update the positions of these internal connections. Connections must be instantiated dynamically or manually updated when the AABB moves [S1].
*   **Degenerate Boxes:** If $min_i > max_i$ for any axis, the box is invalid. Implementations should ensure $min \le max$ upon construction or merging [G].

## Operating characteristics
*   **Memory:** 6 floats (24 bytes) for the core geometry [S2, unofficial][S4, unofficial]. Additional memory for metadata (ID, material) in procedural contexts [S1].
*   **Time Complexity:** Merging two AABBs is $O(1)$ [S2, unofficial].
*   **Strengths:** The representation is extremely fast to merge, simple to implement, and directly compatible with slab-based ray intersection algorithms [G].
*   **Limitations:** The structure does not store orientation and must remain axis-aligned. If rotation is required, the AABB must be recomputed or a different representation (e.g., OBB) used [G].
*   **When to use:** The representation is optimal when bounding boxes are frequently merged, split, or tested against rays in an axis-aligned coordinate system [G].
*   **When not to use:** The representation should be avoided when objects are rotated, as the AABB would become loose; use OBB or sphere instead [G].

## Background
The min/max representation is a standard technique in computer graphics, notably used in Peter Shirley's raytracing series [S2, unofficial]. It is widely adopted in voxel-based procedural generation (e.g., Minecraft-style games) to manage spatial hierarchies and room definitions [S1].

## Sources
[S1] Modular Procedural Generation for Voxel Maps, https://doi.org/10.1007/978-3-031-21671-8_6, fetched 2026-10-26
[S2] A Couple 3D AABB Tricks, https://gpfault.net/posts/aabb-tricks.html, fetched 2026-10-29 (unofficial)
[S3] GitHub - Alan-Leo-Wong/GPU-SVO, https://github.com/Alan-Leo-Wong/GPU-SVO, fetched 2026-10-29 (unofficial)
[S4] GitHub - yuehaowang/volume_renderer: CUDA-based interactive volume ..., https://github.com/yuehaowang/volume_renderer, fetched 2026-10-29 (unofficial)
