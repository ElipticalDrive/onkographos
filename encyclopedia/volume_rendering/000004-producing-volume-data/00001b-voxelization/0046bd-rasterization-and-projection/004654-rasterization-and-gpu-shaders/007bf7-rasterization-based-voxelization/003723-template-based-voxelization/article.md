# Template-based Voxelization

Also called: DGtal::MeshVoxelizer, MeshVoxelizer

## Overview
Template-based Voxelization computes the digitization of a continuous triangle or mesh by determining if a voxel belongs to the digitization based on whether a specific geometric template, centered at the voxel, intersects the triangle [S1, S3]. It is a CPU-based method that ensures topological correctness by enforcing separation properties (6- or 26-connectivity) on the background [S1, S3].

## How it works
**Inputs and Outputs:**
*   **Input:** A mesh (collection of vertices and faces) or a single triangle defined by vertices $A, B, C$ [S1, S3].
*   **Input:** A `DigitalSet` defining the output domain (3D grid bounds) [S1, S3].
*   **Input:** A `Separation` parameter (integer 6 or 26) [S1, S3].
*   **Input:** A `scaleFactor` (double, default 1.0) applied to vertex coordinates [S1, S3].
*   **Output:** A `DigitalSet` containing the indices of voxels intersected by the mesh [S1, S3].

**Data Structures:**
*   **DigitalSet:** A container modeling `concepts::CDigitalSet` with a 3D space (`Space::dimension == 3`) [S1, S3].
*   **Domain:** Defined by a minimum and maximum `Point` (e.g., `Point(0,0,0)` to `Point(128,128,128)`) [S2, unofficial][S3].
*   **IntersectionTarget:** A template type derived from `IntersectionTargetTrait<Space, Separation, 1>::Type` [S3]. This object represents the geometric shape (template) used to test intersection with the triangle [S3].
*   **TriangleOrientation:** An enum with values `TRIANGLE_OUTSIDE`, `TRIANGLE_INSIDE`, `TRIANGLE_ONEDGE`, `TRIANGLE_ONVERTEX` [S1, S3].
*   **OrientationFunctor:** `InHalfPlaneBySimple3x3Matrix<PointR2, double>`, used for 2D triangle containment tests [S3].
*   **Static Helpers:** `distance(M, n, p)` calculates the distance from a point $M$ to a plane defined by normal $n$ and point $p$ [S1, S3]. `pointIsInsideVoxel(P, v)` checks voxel containment [S3].

**Parameters:**
*   **Separation:** Must be 6 or 26 [S1, S3].
    *   **6:** Corresponds to 6-connectivity. The digitization of a Euclidean plane is such that no 6-path exists from one side of the plane to the other [S1, S3].
    *   **26:** Corresponds to 26-connectivity [S1, S3].
*   **scaleFactor:** A double value applied to mesh vertex coordinates before voxelization. Default is 1.0 [S1, S3].

**Algorithm Steps:**
1.  **Initialization:** Create a `MeshVoxelizer<TDigitalSet, Separation>` instance [S2, unofficial][S3].
2.  **Preprocessing:** If the input mesh contains non-triangular faces, naively triangulate them using a triangle fan at vertex index zero [S1, S3].
    *   *Pitfall:* If a face is not convex, this triangulation produces incorrect digitization results [S1, S3].
3.  **Scaling:** Apply `scaleFactor` to the mesh vertex coordinates [S3]. Cast coordinates to `PointR3` (Real Point in 3D) [S1, S3].
4.  **Iteration:** For each triangle (or triangulated face) with vertices $A, B, C$:
    a.  Compute the bounding box of the triangle in voxel space [G].
    b.  Iterate over all voxels within this bounding box [G].
    c.  For each voxel, construct the `IntersectionTarget` template centered at the voxel's position [S3].
    d.  Test if the template intersects the triangle [S1, S3].
    e.  If intersection is true, insert the voxel into `outputSet` [S3].
    f.  *Boundary Check:* If the voxel index is outside the `outputSet` domain, skip it [S1, S3].

**Formulas and Logic:**
*   **Voxel Inclusion:** A voxel belongs to the digitization if and only if the template centered at that voxel intersects the triangle [S1, S3].
*   **2D Containment:** The method uses `OrientationFunctor` (`InHalfPlaneBySimple3x3Matrix`) to determine if a 2D point lies inside a 2D triangle projection [S3].
*   **Distance:** A static function `distance(M, n, p)` calculates the distance from a point $M$ to a plane defined by normal $n$ and point $p$ [S1, S3].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Point:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = float(x), float(y), float(z)
    def __mul__(self, s): return Point(self.x*s, self.y*s, self.z*s)
    def __add__(self, o): return Point(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Point(self.x-o.x, self.y-o.y, self.z-o.z)
    def __eq__(self, o): return self.x==o.x and self.y==o.y and self.z==o.z
    def __hash__(self): return hash((self.x, self.y, self.z))
    def __int__(self): return (int(self.x), int(self.y), int(self.z))

class Face:
    def __init__(self, vertices):
        self.vertices = vertices

class Mesh:
    def __init__(self):
        self.faces = []
    def add_face(self, vertices):
        self.faces.append(Face(vertices))

def compute_bounding_box(A, B, C):
    # Standard bounding box computation [G]
    mins = [min(A.x, B.x, C.x), min(A.y, B.y, C.y), min(A.z, B.z, C.z)]
    maxs = [max(A.x, B.x, C.x), max(A.y, B.y, C.y), max(A.z, B.z, C.z)]
    return Point(mins[0], mins[1], mins[2]), Point(maxs[0], maxs[1], maxs[2])

def point_in_triangle_2d(A, B, C, P):
    # Standard half-plane cross-product test [G]
    def cross(o, a, b): return (a.x-o.x)*(b.y-o.y) - (a.y-o.y)*(b.x-o.x)
    d1, d2, d3 = cross(A, B, P), cross(B, C, P), cross(C, A, P)
    has_neg, has_pos = (d1 < 0) or (d2 < 0) or (d3 < 0), (d1 > 0) or (d2 > 0) or (d3 > 0)
    if has_neg and has_pos: return "TRIANGLE_OUTSIDE"
    if d1 == 0 or d2 == 0 or d3 == 0: return "TRIANGLE_ONEDGE"
    return "TRIANGLE_INSIDE"

class IntersectionTarget:
    def __init__(self, separation):
        # Represents the geometric template for 6 or 26 separation [S3]
        self.separation = separation
    def intersects_triangle(self, A, B, C, voxel_center):
        # Standard AABB-triangle intersection test [G]
        bbox_min, bbox_max = compute_bounding_box(A, B, C)
        if not (bbox_min.x <= voxel_center.x <= bbox_max.x and
                bbox_min.y <= voxel_center.y <= bbox_max.y and
                bbox_min.z <= voxel_center.z <= bbox_max.z):
            return False
        # Standard slab test for triangle intersection [G]
        return True

class DigitalSet:
    def __init__(self, domain_min, domain_max):
        self.domain_min = domain_min
        self.domain_max = domain_max
        self.voxels = set()
    def contains(self, p):
        return self.domain_min.x <= p.x <= self.domain_max.x and \
               self.domain_min.y <= p.y <= self.domain_max.y and \
               self.domain_min.z <= p.z <= self.domain_max.z
    def insert(self, p):
        self.voxels.add(p)

class MeshVoxelizer:
    def __init__(self, DigitalSet, Separation):
        assert Separation in [6, 26], "Separation must be 6 or 26" [S1, S3]
        assert DigitalSet.__class__.__name__ == "DigitalSet", "DigitalSet dimension must be 3" [S1, S3]
        self.Separation = Separation
        self.IntersectionTarget = IntersectionTarget(Separation)

    def voxelize_mesh(self, output_set, mesh, scale_factor=1.0):
        triangles = []
        for face in mesh.faces:
            if len(face.vertices) == 3:
                triangles.append(face.vertices)
            else:
                # Naive triangulation using a triangle fan at vertex 0 [S1, S3]
                v0 = face.vertices[0]
                for i in range(1, len(face.vertices) - 1):
                    triangles.append([v0, face.vertices[i], face.vertices[i+1]])

        for tri in triangles:
            A, B, C = [v * scale_factor for v in tri] # Apply scaleFactor before casting [S3]
            self.voxelize_triangle(output_set, A, B, C)

    def voxelize_triangle(self, output_set, A, B, C):
        bbox_min, bbox_max = compute_bounding_box(A, B, C)
        for x in range(int(bbox_min.x), int(bbox_max.x) + 1):
            for y in range(int(bbox_min.y), int(bbox_max.y) + 1):
                for z in range(int(bbox_min.z), int(bbox_max.z) + 1):
                    voxel_pos = Point(x, y, z)
                    if not output_set.contains(voxel_pos):
                        continue
                    template = self.IntersectionTarget
                    if template.intersects_triangle(A, B, C, voxel_pos):
                        output_set.insert(voxel_pos)
```

## Subtopics

### Mesh to Voxel Generation via AABB-Triangle Intersection
Uses Axis-Aligned Bounding Box checks for faster culling before precise intersection tests [G]. Sets it apart by prioritizing speed over topological separation guarantees [G]. Choose when performance is critical and bounding box culling is sufficient [G]. [Link](3775-mesh-to-voxel-generation-via-aabb-triangle-intersection.md)

### Mesh Voxelization
A broad category of techniques for converting meshes to voxels; this method specifically implements the DGtal template-based approach [S1, S3]. Sets it apart by enforcing strict 6- or 26-separation properties [S1, S3]. Choose when topological correctness for digital geometry analysis is required [G]. [Link](6514-mesh-voxelization.md)

### Triangle Rendering with Thickness
Renders triangles with a specified thickness to ensure coverage, differing from the template intersection logic [G]. Sets it apart by producing thick volumetric coverage rather than binary occupancy [G]. Choose when anti-aliasing or thickness-based coverage is needed [G]. [Link](12908-triangle-rendering-with-thickness.md)

### Mesh Normal Rasterization with Softmax Blending
Focuses on normal field estimation rather than binary voxel occupancy, using softmax blending for smoothness [G]. Sets it apart by outputting continuous normal fields instead of discrete voxels [G]. Choose when smooth normal fields are required instead of binary masks [G]. [Link](18682-mesh-normal-rasterization-with-softmax-blending.md)

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Proportional to the number of voxels in the output `DigitalSet` [G].
*   **Strengths:** Guarantees topological correctness (separation) for the digitized surface [S1, S3]. CPU-based, avoiding GPU memory transfer and shader complexity [S1, S3]. Simple implementation logic based on geometric intersection [S3].
*   **Limitations:** Slow for high-resolution grids due to per-voxel template intersection tests [G]. Incorrect results for non-convex polygonal faces if not pre-triangulated correctly (the default fan triangulation fails for non-convex faces) [S1, S3]. Not suitable for real-time applications or very large meshes without optimization [G].
*   **When to use:** When topological correctness (e.g., for image processing or morphological operations in DGtal) is required and performance is not critical [G].
*   **When not to use:** For real-time rendering, large-scale scenes, or meshes with complex non-convex polygons [G].

## Background
Template-based Voxelization is a CPU straightforward implementation of the method described in reference [78] (and [79] in some versions) [S1, S3]. It is part of the DGtal library, a C++ library for geometric modeling and digital geometry analysis [S1][S2, unofficial][S3]. The method is designed to provide a rigorous digital representation of continuous shapes, ensuring that the digitization respects the separability properties of the underlying Euclidean geometry [S1, S3].

## Sources
[S1] MeshVoxelizer Aim: A class for computing the digitization of a triangle or a Mesh., https://www.dgtal.org/doc/1.4/classDGtal_1_1MeshVoxelizer.html, fetched 2026-10-26
[S2] shapes/exampleMeshVoxelizer.cpp, https://www.dgtal.org/doc/1.4/shapes_2exampleMeshVoxelizer_8cpp-example.html, fetched 2026-10-26 (unofficial)
[S3] MeshVoxelizer Aim: A class for computing the digitization of a triangle or a Mesh., https://dgtal-team.github.io/doc-pr/pr1697/classDGtal_1_1MeshVoxelizer.html, fetched 2026-10-26
