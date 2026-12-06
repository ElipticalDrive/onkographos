# Arbitrary Direction Mesh Slicing


## Overview
Arbitrary Direction Mesh Slicing generates cross-sectional slices from a 3D surface mesh by intersecting mesh edges with a user-defined plane [S1]. It solves the problem of collecting unlimited cross-sections for machine learning training data in medical diagnosis by allowing arbitrary slice orientations [S1]. Unlike fixed-grid texture slicing, this method explicitly constructs a local coordinate system for the cutting plane by rotating the mesh, allowing for publication-quality plots of complex, misaligned structures [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D surface mesh $M(V, F)$, where $V$ is the matrix of Cartesian vertex coordinates and $F$ is the set of faces [S1]. The mesh is typically derived from CT or MRI segmentation (e.g., STL format) [S1].
*   **Output:** A set of slice segments (splines) defined by intersection points, and modified mesh faces if the mesh is being updated for visualization [S1].

**Data Structures:**
*   **Vertices:** $v_i = (v_{ix}, v_{iy}, v_{iz})$ [S1].
*   **Edges:** An edge $e_k$ connects two vertices $v_i$ and $v_{i+1}$ [S1].
*   **Faces:** Triangular faces defined by three vertices [S1].

**Steps:**
1.  **Coordinate Alignment:** Align and rotate the entire mesh $M$ according to the axis defined by the user [S1]. This transforms the arbitrary cutting direction into a principal axis of the local coordinate system.
2.  **Plane Definition:** Define the intersection plane $\alpha'$ in the rotated coordinate system as $y = s$, where $s$ is a numeric value acquired in real-time (e.g., from a user mouse roll position) [S1].
3.  **Edge Intersection:** For each edge $e_k(v_i, v_{i+1})$, calculate the intersection point $p(x, y, z)$ with the plane $\alpha'$ [S1].
4.  **Face Splitting:** For each face whose edges intersect the plane, divide the face into three new triangular faces based on the calculated intersection points [S1].
5.  **Slice Extraction:** Define the segment of the intersection spline as the new edge connecting two intersection points on a face; this segment represents the slice [S1].

**Formulas:**
The intersection point $p(x,y,z)$ of edge $e_k(v_i, v_{i+1})$ and plane $\alpha'$ is calculated by solving the linear interpolation equation [S1]:

$$
\frac{x - v_{ix}}{v_{ix+1} - v_{ix}} = \frac{y - v_{iy}}{v_{iy+1} - v_{iy}} = \frac{z - v_{iz}}{v_{iz+1} - v_{iz}} = s
$$

Where:
*   $v_i = (v_{ix}, v_{iy}, v_{iz})$ and $v_{i+1} = (v_{ix+1}, v_{iy+1}, v_{iz+1})$ are the endpoints of the edge [S1].
*   $s$ is the $y$-coordinate of the intersection plane $\alpha'$ [S1].
*   The resulting point $p$ lies on the plane $y=s$ [S1].

**Parameters:**
*   $s$: The position of the cutting plane along the rotated Y-axis. Typically controlled interactively by the user [S1].

**Edge Cases and Pitfalls:**
*   **Vertex on Plane:** If one vertex of a face lies exactly on the intersection plane, the face is not divided [S1].
*   **Precision:** The method relies on exact arithmetic for intersection; floating-point errors may cause gaps or overlaps in the slice spline if not handled [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def arbitrary_direction_mesh_slicing(mesh, rotation_matrix, s_value):
    """
    mesh: Object containing vertices V and faces F
    rotation_matrix: 3x3 matrix to align mesh with user-defined axis
    s_value: Float, the y-coordinate of the cutting plane in the rotated frame
    """
    # Step 1: Rotate mesh vertices to align with user-defined axis
    rotated_vertices = []
    for v in mesh.vertices:
        x, y, z = v
        # Standard matrix-vector multiplication for rotation
        rx = rotation_matrix[0][0]*x + rotation_matrix[0][1]*y + rotation_matrix[0][2]*z
        ry = rotation_matrix[1][0]*x + rotation_matrix[1][1]*y + rotation_matrix[1][2]*z
        rz = rotation_matrix[2][0]*x + rotation_matrix[2][1]*y + rotation_matrix[2][2]*z
        rotated_vertices.append((rx, ry, rz))

    # Step 2: Identify intersecting edges and calculate points
    intersection_points = {}
    intersecting_edges = []

    for edge in mesh.edges:
        v1 = rotated_vertices[edge.v1]
        v2 = rotated_vertices[edge.v2]

        # Handle exact plane membership per source [S1]
        if abs(v1[1] - s_value) < 1e-9 or abs(v2[1] - s_value) < 1e-9:
            continue # Vertex on plane: do not split face

        if (v1[1] - s_value) * (v2[1] - s_value) < 0:
            # Calculate intersection using linear interpolation
            t = (s_value - v1[1]) / (v2[1] - v1[1])
            x = v1[0] + t * (v2[0] - v1[0])
            y = s_value
            z = v1[2] + t * (v2[2] - v1[2])
            intersection_points[edge.id] = (x, y, z)
            intersecting_edges.append(edge)

    # Step 3: Process faces to generate slice segments and split faces
    slice_segments = []
    new_faces = []

    for face in mesh.faces:
        intersecting_edge_ids = [eid for eid in face.edge_ids if eid in intersection_points]

        if len(intersecting_edge_ids) == 2:
            p1 = intersection_points[intersecting_edge_ids[0]]
            p2 = intersection_points[intersecting_edge_ids[1]]
            slice_segments.append((p1, p2))
            new_faces.extend(split_face(face, p1, p2))
        else:
            new_faces.append(face)

    return slice_segments, new_faces

def split_face(face, p1, p2):
    """
    Splits a triangular face into three new triangles based on intersection points p1 and p2.
    Assumes intersections lie on edges (v0,v1) and (v1,v2).
    """
    v0, v1, v2 = face.vertices
    # The cut creates a smaller triangle (v1, p1, p2) and a quadrilateral (v0, p1, p2, v2).
    # The quadrilateral is split into two triangles to yield three total, matching source [S1].
    return [
        (v0, p1, p2),
        (p1, v1, p2),
        (p2, v2, v0)
    ]
```

## Subtopics

### [Arbitrarily-Aligned Plane Visualization](19526-arbitrarily-aligned-plane-visualization.md)
Extracts a 2D image from a 3D volumetric dataset by intersecting it with a user-defined plane not aligned with cardinal axes. It solves the problem of missing off-axis phenomena and explicitly constructs a local coordinate system for the cutting plane. Choose this when publication-quality plots of complex, misaligned structures are required.

## Operating characteristics
*   **Interaction:** Real-time plane positioning via user mouse roll [S1].
*   **Capacity:** Unlimited number of cross-sections for training data collection [S1].
*   **Strengths:** Handles arbitrary orientations; suitable for generating large training sets for machine learning in medical diagnosis [S1].
*   **Limitations:** Requires mesh preprocessing (rotation); degenerate cases (vertices on the plane) must be handled to avoid splitting errors [S1].
*   **When to use:** When visualizing complex anatomical structures in medical imaging or educational VR applications [S1].
*   **When not to use:** When fixed axial/coronal/sagittal views are sufficient, or when volumetric ray-casting is preferred over surface mesh slicing [S1].

## Background
The method was proposed in a framework for virtual reality visualization of complex volume images from CT and MRI data [S1]. It is designed to support medical diagnosis and educational applications by allowing students to interactively explore 3D models [S1]. The approach addresses the limitations of solid models generated from CT/MRI, which often have sharp faces and shapes that are not perceptually attractive in VR [S1].

## Sources
[S1] A New Technique of the Virtual Reality Visualization of Complex Volume Images from the Computer Tomography and Magnetic Resonance Imaging, https://link.springer.com/chapter/10.1007/978-3-030-87595-4_28, fetched 2026-10-28
