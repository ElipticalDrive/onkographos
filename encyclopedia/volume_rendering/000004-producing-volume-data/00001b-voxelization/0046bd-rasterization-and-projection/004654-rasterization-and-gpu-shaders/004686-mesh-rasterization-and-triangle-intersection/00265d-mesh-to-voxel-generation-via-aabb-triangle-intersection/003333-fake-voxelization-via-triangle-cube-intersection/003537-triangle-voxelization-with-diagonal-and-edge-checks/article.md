# Triangle Voxelization with Diagonal and Edge Checks

Also called: Line-Plane Collision Voxelization, Voxelization via Triangle-Voxel Intersection, numpy.stl Voxelization

## Overview
This method determines if a voxel is intersected by a triangle by checking if the voxel's diagonals cross the triangle's plane within the triangle bounds, and handling edge cases where the triangle lies entirely within or touches the voxel faces [S1, unofficial]. It is a specific implementation of [Fake Voxelization via Triangle-Cube Intersection](6951-fake-voxalization-via-triangle-cube-intersection.md) that produces a surface representation rather than a solid interior fill, avoiding complex Constructive Solid Geometry (CSG) operations [S1, unofficial]. It is distinguished from sibling methods by its reliance on line-plane intersection tests along voxel diagonals rather than rasterization or ray casting [S1, unofficial].

## How it works
**Inputs:** A triangle defined by vertices $p_0, p_1, p_2$ and a voxel grid [S1, unofficial].
**Outputs:** A set of voxel indices $(x, y, z)$ that intersect the triangle [S1, unofficial].

**Data Structures:**
*   **Triangle:** Defined by three 3D points. In GPU implementations, vertices may be packed as two 16-bit floats per component (half-floats) in `uint` arrays [S2, unofficial].
*   **Voxel Bounds:** Defined by integer coordinates $(x, y, z)$ and size $ext$ [S2, unofficial]. The voxel occupies the region $[x-0.5, x+0.5] \times [y-0.5, y+0.5] \times [z-0.5, z+0.5]$ relative to its center, or $[x, x+1] \times [y, y+1] \times [z, z+1]$ in integer grid space [S1, unofficial].

**Steps:**

1.  **Compute Bounding Box:** Calculate the minimum and maximum coordinates of the triangle vertices [S1, unofficial]. Determine the voxel grid indices to iterate over:
    $$
    \begin{aligned}
    minx &= \lfloor \min(p_{0x}, p_{1x}, p_{2x}) \rfloor \\
    maxx &= \lceil \max(p_{0x}, p_{1x}, p_{2x}) \rceil \\
    miny &= \lfloor \min(p_{0y}, p_{1y}, p_{2y}) \rfloor \\
    maxy &= \lceil \max(p_{0y}, p_{1y}, p_{2y}) \rceil \\
    minz &= \lfloor \min(p_{0z}, p_{1z}, p_{2z}) \rfloor \\
    maxz &= \lceil \max(p_{0z}, p_{1z}, p_{2z}) \rceil
    \end{aligned}
    $$
    Iterate $x$ from $minx$ to $maxx$, $y$ from $miny$ to $maxy$, and $z$ from $minz$ to $maxz$ [S1, unofficial].

2.  **Compute Triangle Plane:** Calculate the normal vector $n$ and a point on the plane $p_0$:
    $$
    n = (p_1 - p_0) \times (p_2 - p_0)
    $$
    [S1, unofficial]

3.  **Diagonal Intersection Test:** For each voxel $(x, y, z)$, test if any of the 4 main diagonals of the voxel cube intersect the triangle plane inside the triangle [S1, unofficial]. The diagonals connect opposite corners. The endpoints of the diagonals relative to the voxel center $(x, y, z)$ are combinations of $(\pm 0.5, \pm 0.5, \pm 0.5)$ [S1, unofficial]. Specifically, the four diagonals connect:
    *   $(x-0.5, y-0.5, z-0.5)$ to $(x+0.5, y+0.5, z+0.5)$ [S1, unofficial]
    *   $(x+0.5, y+0.5, z-0.5)$ to $(x-0.5, y-0.5, z+0.5)$ [S1, unofficial]
    *   $(x+0.5, y-0.5, z-0.5)$ to $(x-0.5, y+0.5, z+0.5)$ [S1, unofficial]
    *   $(x-0.5, y+0.5, z-0.5)$ to $(x+0.5, y-0.5, z+0.5)$ [S1, unofficial]
    
    For each diagonal, define a ray with direction $d$ and origin $r_{start}$ [S1, unofficial]. Perform a line-plane intersection [S1, unofficial]:
    $$
    ndotu = n \cdot d
    $$
    If $|ndotu| < \epsilon$ (where $\epsilon = 10^{-6}$), the ray is parallel to the plane; skip [S1, unofficial].
    Otherwise, calculate the intersection parameter $si$:
    $$
    w = r_{start} - p_0
    $$
    $$
    si = \frac{-n \cdot w}{ndotu}
    $$
    The intersection point $P_{si}$ is:
    $$
    P_{si} = r_{start} + si \cdot d
    $$
    Check if $P_{si}$ lies within the voxel bounds (distance from center $\le 0.5$ in all axes) and if $P_{si}$ lies inside the triangle [S1, unofficial].

4.  **Point-in-Triangle Test:** To check if $P_{si}$ is inside the triangle, verify that it is on the same side of each edge as the opposite vertex [S1, unofficial]. For edge $ab$ and point $p$, the side check is:
    $$
    SameSide(p_1, p_2, a, b) = ((b-a) \times (p_1-a)) \cdot ((b-a) \times (p_2-a)) \ge 0
    $$
    $P_{si}$ is inside if it passes this test for all three edges $(p_0, p_1)$, $(p_1, p_2)$, and $(p_2, p_0)$ [S1, unofficial].

5.  **Edge Case Handling:** If no diagonal intersects, check if the triangle is completely inside the voxel or touches its faces [S1, unofficial]. This occurs if the triangle origin $p_0$ is within the voxel bounds:
    $$
    x-0.5 \le p_{0x} \le x+0.5 \quad \text{and} \quad y-0.5 \le p_{0y} \le y+0.5 \quad \text{and} \quad z-0.5 \le p_{0z} \le z+0.5
    $$
    Additionally, check for intersections with the voxel faces by testing line-plane collisions against the planes $x=x_{face}$, $y=y_{face}$, and $z=z_{face}$ for the triangle edges [S1, unofficial].

**Parameters:** $\epsilon = 10^{-6}$ [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def point_in_triangle(p, tri):
    """Check if point p is inside triangle defined by vertices tri[0], tri[1], tri[2]."""
    def same_side(p1, p2, a, b):
        cp1 = np.cross(b - a, p1 - a)
        cp2 = np.cross(b - a, p2 - a)
        return np.dot(cp1, cp2) >= 0
    return (same_side(p, tri[0], tri[1], tri[2]) and
            same_side(p, tri[1], tri[2], tri[0]) and
            same_side(p, tri[2], tri[0], tri[1]))

def line_plane_collision(plane_normal, plane_point, ray_direction, ray_point, voxel_center, triangle, epsilon=1e-6):
    """Check if ray intersects plane inside voxel bounds and inside triangle."""
    ndotu = np.dot(plane_normal, ray_direction)
    if abs(ndotu) < epsilon:
        return False
    w = ray_point - plane_point
    si = -np.dot(plane_normal, w) / ndotu
    psi = w + si * ray_direction + plane_point
    if (abs(psi[0] - voxel_center[0]) <= 0.5 and
        abs(psi[1] - voxel_center[1]) <= 0.5 and
        abs(psi[2] - voxel_center[2]) <= 0.5):
        if point_in_triangle(psi, triangle):
            return True
    return False

def triangle_voxalize(triangle):
    """Voxelize a single triangle. Returns list of voxel indices (x, y, z)."""
    p0, p1, p2 = triangle
    tri = np.array(triangle)
    v0 = p1 - p0
    v3 = p2 - p0
    plane_normal = np.cross(v0, v3)

    trix = [p[0] for p in triangle]
    triy = [p[1] for p in triangle]
    triz = [p[2] for p in triangle]

    minx, maxx = int(np.floor(np.min(trix))), int(np.ceil(np.max(trix)))
    miny, maxy = int(np.floor(np.min(triy))), int(np.ceil(np.max(triy)))
    minz, maxz = int(np.floor(np.min(triz))), int(np.ceil(np.max(triz)))

    points = []
    for x in range(minx, maxx + 1):
        for y in range(miny, maxy + 1):
            for z in range(minz, maxz + 1):
                voxel_center = np.array([x, y, z])
                intersected = False

                # Check 4 diagonals
                diag_checks = [
                    (np.array([x-0.5, y-0.5, z-0.5]), np.array([1, 1, 1])),
                    (np.array([x+0.5, y+0.5, z-0.5]), np.array([-1, -1, 1])),
                    (np.array([x+0.5, y-0.5, z-0.5]), np.array([-1, 1, 1])),
                    (np.array([x-0.5, y+0.5, z-0.5]), np.array([1, -1, 1]))
                ]
                for start, direction in diag_checks:
                    if line_plane_collision(plane_normal, p0, direction, start, voxel_center, tri):
                        intersected = True
                        break

                if intersected:
                    points.append([x, y, z])
                    continue

                # Edge cases: Triangle inside voxel or touching faces
                if (x-0.5 <= p0[0] <= x+0.5 and
                    y-0.5 <= p0[1] <= y+0.5 and
                    z-0.5 <= p0[2] <= z+0.5):
                    points.append([x, y, z])
                    continue

                # Check intersections with voxel faces
                for xcube in [x-0.5, x+0.5]:
                    for edge in [(p0, p1), (p1, p2), (p2, p0)]:
                        dir_edge = edge[1] - edge[0]
                        if line_plane_collision(np.array([1,0,0]), np.array([xcube, y, z]), dir_edge, edge[0], voxel_center, tri):
                            intersected = True
                            break
                    if intersected: break
                if intersected:
                    points.append([x, y, z])
                    continue

                for ycube in [y-0.5, y+0.5]:
                    for edge in [(p0, p1), (p1, p2), (p2, p0)]:
                        dir_edge = edge[1] - edge[0]
                        if line_plane_collision(np.array([0,1,0]), np.array([x, ycube, z]), dir_edge, edge[0], voxel_center, tri):
                            intersected = True
                            break
                    if intersected: break
                if intersected:
                    points.append([x, y, z])
                    continue

                for zcube in [z-0.5, z+0.5]:
                    for edge in [(p0, p1), (p1, p2), (p2, p0)]:
                        dir_edge = edge[1] - edge[0]
                        if line_plane_collision(np.array([0,0,1]), np.array([x, y, zcube]), dir_edge, edge[0], voxel_center, tri):
                            intersected = True
                            break
                    if intersected: break
                if intersected:
                    points.append([x, y, z])
                    continue

    return points
```

## Subtopics

### [Hollow Voxel Rasterization](13746-hollow-voxel-rasterization.md)
Generates a voxel shell (hollow interior) from an arbitrary polyhedron rather than a solid volume. It inverts the containment test, marking a voxel if any mesh face lies inside its bounding box, capturing surface geometry without occupying internal voxels. Choose it for hollow shapes or meshes with fine structures at low resolutions. [Hollow Voxel Rasterization](13746-hollow-voxel-rasterization.md)

### [Parallel Chunk Voxelization with Early Quit](19433-parallel-chunk-voxelization-with-early-quit.md)
Distributes per-chunk voxelization across multiple threads using atomic counters and a channel to stream results, skipping empty chunks via early-quit checks. It builds on this method for the actual intersection logic within each chunk [G]. Choose it when parallelizing this method across a grid for performance [G]. [Parallel Chunk Voxelization with Early Quit](19433-parallel-chunk-voxelization-with-early-quit.md)

### Dachille and Kaufman Anti-aliased Triangle Voxelization
This variant voxelize a triangle by scanning a bounding box of the triangle in raster order [S3, book]. For each voxel in the bounding box, it evaluates a filter equation (linear function of distance from triangle) and stores the result [S3, book]. It updates voxels within the translucent surface (constant distance from triangle) with values corresponding to the distance to the triangle surface, using the max operator for storage [S3, book]. It is chosen when anti-aliasing and smooth distance fields are required, storing results in a volumetric texture map [S3, book].

## Operating characteristics
Not given in the sources.

## Background
The method originates from community implementations for voxelizing STL files in Python, specifically using `numpy.stl` [S1, unofficial]. It is based on line-plane collision detection and point-in-triangle tests [S1, unofficial]. The approach is described as "fake" voxelization because it only marks voxels intersected by the surface, rather than filling the interior [S1, unofficial].

## Sources
[S1] In Python, how do I voxelize a 3D mesh - Stack Overflow, https://stackoverflow.com/questions/11851342/in-python-how-do-i-voxelize-a-3d-mesh, fetched 2026-10-26 (unofficial)
[S2] Sandalmoth/voxel-cone-tracing, https://github.com/Sandalmoth/voxel-cone-tracing, fetched 2026-10-26 (unofficial)
[S3] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
