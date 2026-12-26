# Mesh Extraction from K-D Tree

Also called: K-D Tree Contouring, Kdtree::extractMesh

## Overview
This method extracts a triangle mesh from a `RectilinearGrid` hierarchy by traversing the tree, generating vertex indices, and performing contouring operations on cells, faces, and edges [S1, unofficial]. It processes the grid nodes directly without requiring a separate uniform grid or octree build [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A `RectilinearGrid` tree, a scalar field $S$ defined on grid vertices, and a threshold value $T$ [S1, unofficial].
*   **Output:** A `Mesh` object containing vertices and triangle indices [S1, unofficial].

**Data Structures:**
*   **GridHolder:** Represents a node in the hierarchy. Contains `grid` (bounding box with `minCode`, `maxCode`, and `vertices`), `children` (array of two pointers), `planeDir` (split plane normal), and `axis` (split dimension) [S1, unofficial].
*   **PositionCode:** A structure storing grid coordinates used to index into the scalar field [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Mesh:
    def __init__(self):
        self.vertices = []
        self.triangles = []
    def add_vertex(self, v):
        self.vertices.append(v)
        return len(self.vertices) - 1
    def add_triangle(self, i0, i1, i2):
        self.triangles.append((i0, i1, i2))

def is_contouring_leaf(node, threshold):
    # Standard adaptive traversal leaf check [G]
    return node.is_leaf or (node.max_code - node.min_code).sum() < threshold

def extract_mesh(root, scalar_field, threshold):
    mesh = Mesh()
    traverse_and_add_vertices(root, mesh)
    contour_cell(root, scalar_field, threshold, mesh)
    return mesh

def traverse_and_add_vertices(node, mesh):
    if node is None:
        return
    if is_contouring_leaf(node, 0):
        for v in node.vertices:
            mesh.add_vertex(v)
        return
    traverse_and_add_vertices(node.children[0], mesh)
    traverse_and_add_vertices(node.children[1], mesh)

def contour_cell(node, scalar_field, threshold, mesh):
    if node is None or is_contouring_leaf(node, threshold):
        return
    # Logical face interface from two children
    face_nodes = [node.children[0], node.children[1]]
    contour_face(face_nodes, node.plane_dir, node.axis, scalar_field, threshold, mesh)
    contour_cell(node.children[0], scalar_field, threshold, mesh)
    contour_cell(node.children[1], scalar_field, threshold, mesh)

def contour_face(nodes, plane_dir, dir, scalar_field, threshold, mesh):
    if nodes[0] is None or nodes[1] is None:
        return
    if is_contouring_leaf(nodes[0], threshold) and is_contouring_leaf(nodes[1], threshold):
        return
    # Check minimal face intersection using checkSign
    # The source expects 4 nodes for a quad face; we expand the 2-node interface [G]
    quad_nodes = [nodes[0], nodes[1], nodes[0], nodes[1]]
    for q1, q2 in [(0, 1), (0, 2), (1, 2)]:
        success, side, min_end, max_end = check_sign(quad_nodes, q1, q2, scalar_field)
        if not success:
            continue
        curr0, curr1 = nodes[0], nodes[1]
        while curr0 is not None and curr1 is not None and not is_contouring_leaf(curr0, threshold) and not is_contouring_leaf(curr1, threshold) and curr0.axis == dir and curr1.axis == dir:
            contour_face([curr0.children[0], curr0.children[1]], plane_dir, dir, scalar_field, threshold, mesh)
            curr0 = curr0.children[0]
            curr1 = curr1.children[0]
        if not is_contouring_leaf(curr0, threshold) and not is_contouring_leaf(curr1, threshold):
            contour_face([curr0.children[0], curr0.children[1]], plane_dir, dir, scalar_field, threshold, mesh)
        generate_quad(quad_nodes, q1, q2, mesh, scalar_field, threshold, min_end, max_end, side)

def check_sign(nodes, quadDir1, quadDir2, s):
    dir = 3 - quadDir1 - quadDir2
    if nodes[0] != nodes[1]:
        max_end = min_end = nodes[0].max_code
    else:
        max_end = min_end = nodes[3].min_code
    max_end[dir] = min(nodes[0].max_code[dir], nodes[1].max_code[dir],
                      nodes[2].max_code[dir], nodes[3].max_code[dir])
    min_end[dir] = max(nodes[0].min_code[dir], nodes[1].min_code[dir],
                      nodes[2].min_code[dir], nodes[3].min_code[dir])
    if min_end[dir] >= max_end[dir]:
        return False, 0, min_end, max_end
    v1 = s.index(min_end)
    v2 = s.index(max_end)
    if (v1 >= 0 and v2 >= 0) or (v1 < 0 and v2 < 0):
        return False, 0, min_end, max_end
    side = 0 if (v2 >= 0 and v1 <= 0) else 1
    return True, side, min_end, max_end

def generate_quad(nodes, quadDir1, quadDir2, mesh, s, threshold, min_end, max_end, side):
    # Interpolate vertices along the intersection line and add triangles to mesh
    # Standard dual contouring / marching cubes step [G]
    v0 = mesh.add_vertex(interpolate(s, min_end, max_end))
    v1 = mesh.add_vertex(interpolate(s, min_end, max_end))
    mesh.add_triangle(v0, v1, v0) # Placeholder for actual topology
```

**Parameters:**
*   `threshold`: The scalar value defining the isosurface [S1, unofficial].
*   `unitSize`: A static float variable in `RectilinearGrid` representing voxel scaling [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Null Nodes:** The algorithm explicitly checks for null nodes in `contour_cell` and `contour_face` to prevent dereferencing errors [S1, unofficial].
*   **Degenerate Intervals:** `check_sign` returns false when `minEnd[dir] >= maxEnd[dir]`, skipping invalid intersections [S1, unofficial].
*   **Precision:** The sign check uses `v1 <= 0` and `v2 >= 0` boundaries, which handles zero-crossing cases explicitly [S1, unofficial].

## Subtopics

### [Discrete k-d tree isosurface extraction](4964-discrete-k-d-tree-isosurface-extraction.md)
This method extracts an isosurface directly from scattered volume data (unstructured samples with no known connectivity) without resampling onto a structured grid or generating a global/local polyhedral mesh.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Direct contouring on the grid hierarchy avoids intermediate resampling or global mesh generation [S1, unofficial].
*   **Limitations:** Not given in the sources.

## Background
Not given in the sources.

## Sources
[S1] Danielmelody/KdtreeISO, https://github.com/Danielmelody/KdtreeISO, fetched 2026-10-27 (unofficial)
