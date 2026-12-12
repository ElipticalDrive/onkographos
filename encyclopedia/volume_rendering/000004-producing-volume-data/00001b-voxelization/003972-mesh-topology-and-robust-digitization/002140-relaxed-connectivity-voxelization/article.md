# Relaxed Connectivity Voxelization

Also called: 26-connected voxelization of 1D input

## Overview
Relaxed Connectivity Voxelization is a method for voxelizing effectively one-dimensional input (primitives that are 1D, 2D, or 3D but lack volume separation in 3D space) to ensure topological connectivity in the resulting voxel grid [S1, unofficial]. It produces voxel sets that form either 6-connected or 26-connected paths, preventing gaps in flow simulation or fill operations [S1, unofficial]. It sets itself apart from its siblings by supporting input composed of 2D or 3D primitives rather than being restricted to 1D primitives like line segments, while using specific intersection targets to guarantee connectivity [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of geometric primitives (1D, 2D, or 3D) that are "effectively one-dimensional," meaning they cannot separate 3D space [S1, unofficial].
*   **Output:** A set of occupied voxels forming a 6-connected or 26-connected path corresponding to the input geometry [S1, unofficial].

**Data Structures:**
*   **Voxel Grid:** A 3D grid where each cell is a voxel $V$ [S1, unofficial].
*   **Intersection Target:** A geometric shape defined within each voxel $V$ that the input primitives must intersect to mark $V$ as occupied [S1, unofficial].

**Method Steps:**

1.  **Define the Intersection Target:**
    The method constructs a target shape within each voxel such that any continuous path from the input geometry entering the voxel and exiting to a neighbor must intersect this target [S1, unofficial].

    *   **For 6-Connected Voxelization:**
        The target is a continuous surface constructed for each of the 6 faces of the voxel, preventing curves from entering through one face and exiting through another without intersecting the surface [S1, unofficial].
        *   *Octahedral Realization:* Close each face with a pyramid meeting at the voxel center, corresponding to an octahedral tessellation of space where octahedron centers are at voxel face centers [S1, unofficial].
        *   *Cubical Realization:* Push the surfaces to the boundaries of the voxels, resulting in a two-dimensional target consisting of only the surface of the cube [S1, unofficial].

    *   **For 26-Connected Voxelization:**
        The target consists of three quadrilaterals that bisect the voxel along all three axes (X, Y, Z) [S1, unofficial].
        *   *Geometry:* These three planes intersect at the voxel center, subdividing the voxel space into 8 smaller cubes centered at the voxel corners [S1, unofficial].
        *   *Connectivity Guarantee:* If the input intersects the target in voxel $V$, parts of the intersection targets of the 26-neighbors of $V$ form a closed box with side length twice that of a single voxel [S1, unofficial]. Any continuous path from $V$ to voxels outside the immediate neighbors must intersect this enclosing box, and therefore intersect the target in $N_{26}(V)$ [S1, unofficial].

2.  **Intersect Input with Targets:**
    For each voxel $V$ in the grid, determine if the input primitives intersect the defined intersection target [S1, unofficial]. If the intersection is non-empty, mark voxel $V$ as occupied [S1, unofficial].

3.  **Verify Connectivity:**
    Connectivity is guaranteed by the geometric construction of the intersection targets, ensuring the set of occupied voxels forms a connected path (6-connected or 26-connected) corresponding to the continuous input geometry [S1, unofficial].

**Parameters:**
*   **Connectivity Type:** 6-connected or 26-connected [S1, unofficial].
*   **Voxel Resolution:** Not given in the sources. [S1, unofficial]

**Pitfalls and Edge Cases:**
*   **Voxel Count:** The resulting voxelization may contain almost as many voxels as a cover produced by intersecting the input against the entire 3D voxel, making it potentially inefficient [S1, unofficial].
*   **Thinness:** The result is not "thin" in the same sense as 2D crosshairs targets; stepping along a curve in the dominant direction may produce fewer voxels [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def relaxed_connectivity_voxelization(primitives, bounds, voxel_size, connectivity='26'):
    """
    Voxelizes effectively 1D input using relaxed connectivity.
    
    Args:
        primitives: List of line segments defined as ((x0,y0,z0), (x1,y1,z1)).
        bounds: Tuple (min_x, max_x, min_y, max_y, min_z, max_z).
        voxel_size: Side length of a single voxel.
        connectivity: '6' or '26'.
        
    Returns:
        Set of occupied voxel indices (i, j, k).
    """
    occupied = set()
    min_x, max_x, min_y, max_y, min_z, max_z = bounds
    start_i = int(min_x / voxel_size)
    end_i = int(max_x / voxel_size) + 1
    start_j = int(min_y / voxel_size)
    end_j = int(max_y / voxel_size) + 1
    start_k = int(min_z / voxel_size)
    end_k = int(max_z / voxel_size) + 1
    
    for i in range(start_i, end_i):
        for j in range(start_j, end_j):
            for k in range(start_k, end_k):
                center = ((i + 0.5) * voxel_size, (j + 0.5) * voxel_size, (k + 0.5) * voxel_size)
                target = build_target(center, voxel_size, connectivity)
                for p0, p1 in primitives:
                    if intersects_target(p0, p1, target):
                        occupied.add((i, j, k))
                        break
    return occupied

def build_target(center, size, connectivity):
    if connectivity == '6':
        return {'type': 'cube_surface', 'center': center, 'size': size}
    elif connectivity == '26':
        return {'type': 'bisecting_planes', 'center': center, 'size': size}
    raise ValueError("Unsupported connectivity type")

def intersects_target(p0, p1, target):
    if target['type'] == 'cube_surface':
        half = target['size'] / 2
        cx, cy, cz = target['center']
        for offset in [-half, half]:
            if prim_intersects_plane(p0, p1, (1, 0, 0), cx + offset): return True
            if prim_intersects_plane(p0, p1, (0, 1, 0), cy + offset): return True
            if prim_intersects_plane(p0, p1, (0, 0, 1), cz + offset): return True
        return False
    elif target['type'] == 'bisecting_planes':
        cx, cy, cz = target['center']
        if prim_intersects_plane(p0, p1, (1, 0, 0), cx): return True
        if prim_intersects_plane(p0, p1, (0, 1, 0), cy): return True
        if prim_intersects_plane(p0, p1, (0, 0, 1), cz): return True
        return False
    return False

def prim_intersects_plane(p0, p1, normal, d):
    # Standard geometric intersection test for a line segment against a plane n·p = d [G]
    # Returns True if the segment crosses the plane.
    denom = (p1[0]-p0[0])*normal[0] + (p1[1]-p0[1])*normal[1] + (p1[2]-p0[2])*normal[2]
    if abs(denom) < 1e-9: return False
    t = (d - (p0[0]*normal[0] + p0[1]*normal[1] + p0[2]*normal[2])) / denom
    return 0.0 <= t <= 1.0
```

## Subtopics

### [3D Discrete Topology Fundamentals](19505-3d-discrete-topology-fundamentals.md)
3D Discrete Topology provides the theoretical framework for defining topological properties, such as surface separation and connectivity, within a 3D discrete voxel grid. It solves the problem of "discrete disagreement," where standard continuous topology concepts fail in discrete space (e.g., 8-connected black curves can be penetrated by 8-connected white pixels without intersection). It sets itself apart from general graph theory by specifically addressing the geometric adjacency constraints of cubic voxels in 3D Euclidean space to ensure robust surface representation for volume rendering and ray tracing.

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Performance:** The method may produce a voxel count similar to a full 3D voxel cover, which can be inefficient [S1, unofficial].
*   **Strengths:** Works for input composed of 2D or 3D primitives that are effectively 1D, unlike existing algorithms restricted to 1D primitives [S1, unofficial]. Guarantees 6-connected or 26-connected paths. [S1, unofficial]
*   **Limitations:** May produce more voxels than necessary. The result is not "thin" in the 2D sense. [S1, unofficial]
*   **When to Use:** When flow simulation or fill operations require guaranteed connectivity in voxelized curves, and the input is effectively 1D but composed of complex primitives [S1, unofficial].
*   **When Not to Use:** When minimal voxel count is critical and the input is simple 1D primitives (other methods may be more efficient) [S1, unofficial].

## Background
The method is described in "A Topological Approach to Voxelization" by Laine et al. (2013) [S1, unofficial]. It builds on the concept of intersection targets to ensure topological correctness in voxelization, extending 2D concepts to 3D. [S1, unofficial] The work addresses the limitations of existing algorithms that are restricted to 1D primitives. [S1, unofficial]

## Sources
[S1] A Topological Approach to Voxelization, https://research.nvidia.com/sites/default/files/pubs/2013-06_A-Topological-Approach/laine2013egsr_paper.pdf, fetched 2026-10-29 (unofficial)
