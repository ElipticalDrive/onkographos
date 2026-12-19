# Crosshairs Intersection Target Method
## Overview
The Crosshairs Intersection Target Method constructs a mesh object centered at a candidate voxel's origin to serve as an intersection test primitive during the voxelization of 1D curves [S1]. This mesh consists of three orthogonal planar faces (quadrilaterals) extending along the X, Y, and Z axes, effectively forming a 3D crosshair [S1]. When a 1D curve intersects this mesh, the voxel is included in the output set [S1]. The specific geometry ensures that the resulting voxel set is 26-connected [S1].

## How it works
The method constructs a mesh object centered at a candidate voxel's origin [S1].

**Inputs and Outputs:**
*   **Input:** `voxel_point` (Vector3d): The center coordinates of the voxel being tested [S1]. `vSize` (Vector3d): The dimensions of the voxel (width, height, depth) [S1].
*   **Output:** `IntersectionTarget` (Mesh object): A mesh containing 12 vertices and 3 quadrangular faces (24 triangles) representing the crosshair arms [S1].

**Data Structures:**
The mesh is defined by an array of 12 vertices (`Point3d[12]`) and a list of 3 faces [S1]. Each face is a quadrilateral defined by 4 vertex indices [S1].

**Parameters:**
*   `voxel_point`: The center of the voxel [S1].
*   `vSize`: The voxel dimensions [S1]. Typical values: Not given in the sources. [G]

**Algorithm Steps:**
1.  **Initialize:** Create an empty `IntersectionTarget` mesh and a `Vertices` array of size 12 [S1].
2.  **Compute Half-Dimensions:**
    $$ u = \text{vSize}.X / 2 $$
    $$ v = \text{vSize}.Y / 2 $$
    $$ w = \text{vSize}.Z / 2 $$
    [S1]
3.  **Define Vertices:** Calculate the 12 vertices relative to `voxel_point` [S1]. The vertices define the corners of the three orthogonal rectangular arms [S1].
    *   **XY Arm (Z=0 plane):**
        *   $V_0 = \text{voxel\_point} + (u, v, 0)$ [S1]
        *   $V_1 = \text{voxel\_point} + (-u, v, 0)$ [S1]
        *   $V_2 = \text{voxel\_point} + (-u, -v, 0)$ [S1]
        *   $V_3 = \text{voxel\_point} + (u, -v, 0)$ [S1]
    *   **YZ Arm (X=0 plane):**
        *   $V_4 = \text{voxel\_point} + (0, v, w)$ [S1]
        *   $V_5 = \text{voxel\_point} + (0, -v, w)$ [S1]
        *   $V_6 = \text{voxel\_point} + (0, -v, -w)$ [S1]
        *   $V_7 = \text{voxel\_point} + (0, v, -w)$ [S1]
    *   **ZX Arm (Y=0 plane):**
        *   $V_8 = \text{voxel\_point} + (u, 0, w)$ [S1]
        *   $V_9 = \text{voxel\_point} + (-u, 0, w)$ [S1]
        *   $V_{10} = \text{voxel\_point} + (-u, 0, -w)$ [S1]
        *   $V_{11} = \text{voxel\_point} + (u, 0, -w)$ [S1]
4.  **Define Faces:** Add three quadrangular faces to the mesh, each corresponding to one arm of the crosshair [S1].
    *   Face 1 (XY): Vertices $[0, 1, 2, 3]$ [S1]
    *   Face 2 (YZ): Vertices $[4, 5, 6, 7]$ [S1]
    *   Face 3 (ZX): Vertices $[8, 9, 10, 11]$ [S1]
5.  **Finalize:** Add all vertices and faces to the `IntersectionTarget` mesh and return it [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3d:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other):
        return Vector3d(self.x + other.x, self.y + other.y, self.z + other.z)

class Mesh:
    def __init__(self):
        self.vertices = []
        self.faces = []

def create_crosshairs_intersection_target(voxel_point, vSize):
    """
    Creates a mesh intersection target for 1D voxelization ensuring 26-connectivity.
    """
    mesh = Mesh()
    vertices = [Vector3d() for _ in range(12)]
    
    # 1. Compute half-dimensions
    u = vSize.x / 2.0
    v = vSize.y / 2.0
    w = vSize.z / 2.0
    
    # 2. Create Vertices
    # XY Arm (Z=0)
    vertices[0] = voxel_point + Vector3d(u, v, 0)
    vertices[1] = voxel_point + Vector3d(-u, v, 0)
    vertices[2] = voxel_point + Vector3d(-u, -v, 0)
    vertices[3] = voxel_point + Vector3d(u, -v, 0)
    
    # YZ Arm (X=0)
    vertices[4] = voxel_point + Vector3d(0, v, w)
    vertices[5] = voxel_point + Vector3d(0, -v, w)
    vertices[6] = voxel_point + Vector3d(0, -v, -w)
    vertices[7] = voxel_point + Vector3d(0, v, -w)
    
    # ZX Arm (Y=0)
    vertices[8] = voxel_point + Vector3d(u, 0, w)
    vertices[9] = voxel_point + Vector3d(-u, 0, w)
    vertices[10] = voxel_point + Vector3d(-u, 0, -w)
    vertices[11] = voxel_point + Vector3d(u, 0, -w)
    
    # 3. Create Faces
    # Each face is a quadrilateral defined by 4 vertex indices
    faces = [
        [0, 1, 2, 3], # XY plane
        [4, 5, 6, 7], # YZ plane
        [8, 9, 10, 11] # ZX plane
    ]
    
    # 4. Add to Mesh
    mesh.vertices = vertices
    mesh.faces = faces
    
    return mesh
```

**Edge Cases and Pitfalls:**
*   **Degenerate Voxels:** If `vSize` contains zero or negative values, the half-dimensions become zero or negative, collapsing the mesh [G]. Implementers should clamp `vSize` components to a minimum positive epsilon [G].
*   **Intersection Precision:** The method relies on curve-mesh intersection using standard line-triangle intersection algorithms [S1].

## Subtopics

### [Alternating Diagonal Crosshairs](4789-alternating-diagonal-crosshairs.md)
The Alternating Diagonal Crosshairs method modifies the standard 4-separating crosshairs intersection target by pushing connecting segments to pixel corners, resulting in a single diagonal line segment per pixel. It produces a 4-separating, 8-connected voxelization that forms a continuous 4-connected structure $C(\Pi)$ using only voxels in $\Pi$. Unlike the standard crosshairs target, it simplifies the intersection target to a single diagonal, trading aesthetic regularity for topological guarantees and sparsity.

### [1D_26_intersectionTarget](23654-1d-26-intersectiontarget.md)
The 1D_26_intersectionTarget method generates a mesh intersection target for voxelizing 1D inputs to ensure 26-connectivity in the resulting voxel set. It differs from standard axis-aligned bounding box tests by explicitly defining planar faces that capture diagonal adjacency, and it is distinct from sibling methods like [Alternating Diagonal Crosshairs](4789-alternating-diagonal-crosshairs.md) by using a fixed orthogonal crosshair structure rather than alternating orientations.

### Randomized Crosshairs Voxelization
A variant of the 4-separating crosshairs target for 1D input in 2D where connections are made between random points on pixel edges to a random point within the pixel [S2, unofficial]. For each pixel, a random point is selected on the pixel edges, and another random point is selected within the pixel; these are connected to form the intersection target [S2, unofficial]. This produces a much less regular structure, but retains connectivity and separability properties [S2, unofficial]. It may improve the spectral properties of the resulting voxelization if that is of interest in a given application [S2, unofficial].

### Target Viewpoint
Checks whether a ray from a viewpoint can reach a target, potentially adjusting the transformation [S3, unofficial]. It returns true if the target is reachable/viewable, false otherwise [S3, unofficial]. Inputs include `rayo` (Origin of the ray, Eigen::Vector3f), `target` (Destination point to observe, Eigen::Vector3f), `down` (A vector pointing to the bottom of the camera, Eigen::Vector3f), and `transf` (Output transformation, Eigen::Affine3f&) [S3, unofficial].

## Operating characteristics
Time and memory complexity: Not given in the sources. [G]
Measured performance with hardware, resolution and scene: Not given in the sources. [G]
Scaling: Not given in the sources. [G]
Strengths and limitations: Not given in the sources. [G]
When to use it and when not: Not given in the sources. [G]

## Background
The method is described in the context of curve voxelization algorithms for geospatial applications [S1]. It is implemented using curve-mesh intersection algorithms, such as those in Rhinocommon, adapted for generic line-triangle intersection [S1]. Variants and related concepts appear in research on topological approaches to voxelization, which discusses 4-separating and 6-separating targets [S2, unofficial]. The "Target Viewpoint" variant appears in ROS-based next-best-view planning systems, repurposing the concept for visibility checks [S3, unofficial].

## Sources
[S1] Voxelization algorithms for geospatial applications, https://www.sciencedirect.com/science/article/pii/S2215016116000029, fetched 2026-10-29
[S2] PDF A Topological Approach to Voxelization - NVIDIA, https://research.nvidia.com/sites/default/files/pubs/2013-06_A-Topological-Approach/laine2013egsr_paper.pdf, fetched 2026-10-29 (unofficial)
[S3] RMonica/basic_next_best_view, https://github.com/RMonica/basic_next_best_view, fetched 2026-10-24 (unofficial)
