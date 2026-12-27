# Local Hull-Based Surface Construction

Also called: 3D hull based surface generation, Local convex classification, Local convex classification and 3D hull based surface generation

## Overview
Local Hull-Based Surface Construction reconstructs 3D object surfaces from multi-view silhouettes by decomposing concave geometries into locally convex regions [S1]. It generates an initial mesh via Voting Marching Cubes, classifies local convexities using octree slicing and probability density estimation, and reconstructs the final surface by computing convex hulls for each region [S1]. Unlike standard 3D convex hull or Delaunay triangulation methods that fail on concavities, it explicitly separates convexity classification from surface generation [S1].

## How it works
### Inputs and Outputs
*   **Inputs:** Thresholded silhouette images from multiple viewpoints, projection matrices for each viewpoint, a rotational angle parameter, and a VMC threshold value [S1].
*   **Outputs:** A complete triangle mesh representing the 3D object surface [S1].

### Data Structures
1.  **Octree:** Hierarchical structure where nodes are classified as "intersection" (split into 8 sub-octants) or "background" (pruned) based on silhouette backprojection [S1].
2.  **Tree Table:** Stores connectivity information between clusters of vertices [S1].
3.  **Local Convex Vertices Table:** Maps cluster identifiers to their constituent vertices [S1].
4.  **MC Slices ($S_{mc}$):** Binary image planes storing Marching Cubes vertex coordinates [S1].
5.  **Octree Slices ($S_{oc}$):** Binary image planes storing octree node coordinates [S1].
6.  **Quantised Octree Slices ($S_{iocq}$):** Downsampled octree slices used for classification [S1].

### Numbered Steps
1.  **Initial Data Preparation:** Construct an octree by backprojecting each octant onto every silhouette image [S1]. Approximate the backprojection as a rectangle [S1]. If the rectangle intersects a silhouette, classify the octant as "intersection" and split it into 8 sub-octants; otherwise classify as "background" and remove it [S1]. Estimate initial Marching Cubes vertices from the octree using the best Voting Marching Cubes result [S1].
2.  **Local Convex Classification:** Slice the octree and MC data along the z-axis to create octree slices and MC slices [S1]. Estimate cluster conditional probability density functions from every octree slice to classify the initial vertices [S1]. Generate a tree table storing cluster connection information and a local convex vertices table [S1].
3.  **3D Hull-Based Surface Construction:** Create appropriate local surfaces using a convex hull algorithm [S1]. Divide local convexities with multiple connections (e.g., 1:n or n:1) into $n$ separate 1:1 local convexities before creating the local hull [S1]. Aggregate all local surfaces to complete the surface estimation [S1].

### Formulas
*   **VMC Thresholding Decision Function:** $\sum_{i=0}^{n} c_i(\theta_i, \vec{x}_{3d}) - v_{th} \le 0$, where $0 \le v_{th} < n$ [S1]. $c_i(\theta_i, \vec{x}_{3d})$ is the classification vote from the $i$-th viewpoint, $\theta_i$ is the rotational angle, $\vec{x}_{3d}$ is the vertex position, $v_{th}$ is the threshold value, and $n$ is the number of viewpoints [S1].
*   **3D Delta Function:** $\delta(x, y, z) = 1$ if $x = y = z = 0$, else $0$ [S1].
*   **i-th Sliced Octree Data:** $S_{ioc}(m, n) = o(x, y, z)\delta(x - mT, y - nT, z - iT)$ [S1]. $o(x, y, z)$ is $1$ if an octant contains a 3D point $(x, y, z)$ and $0$ otherwise, $i, m, n$ are integer indices, and $T$ is the slicing interval [S1].
*   **Quantised Octree Slice:** $S_{iocq}[u, v] = \sum_{j,k=0}^{1} S_{ioc}(u + j, v + k)$ [S1]. The summation aggregates the four sub-points in a slice to treat them equally [S1].

### Parameters
*   **Rotational Angle ($\theta$):** Set to $6^\circ$ in the experimental setup [S1].
*   **Number of Projection Matrices:** $60$, corresponding to $60$ image planes [S1].
*   **Threshold ($v_{th}$):** Constrained by $0 \le v_{th} < n$ [S1]. The source notes that selecting an appropriate threshold is difficult and results vary with the level even for convex objects [S1].

### Edge Cases and Pitfalls
*   **Threshold Sensitivity:** The VMC result varies with the threshold level $v_{th}$ even for convex objects, making threshold selection difficult [S1].
*   **Concavity Handling:** Standard 3D hull algorithms only construct convex shapes; this method explicitly decomposes surfaces into local convexities to handle concavity [S1].
*   **Dangling Edges:** The method assumes surface connectivity where each edge is traversed twice; violations indicate holes (dangling edges) [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Data structure definitions
class Octree:
    def __init__(self): self.nodes = []
    def all_octants(self): return self.nodes
    def remove(self, node): self.nodes.remove(node)
    def split_into_8_suboctants(self): pass # Standard octree subdivision [G]
    def classify(self, label): self.label = label
    def project_corners(self, proj): return [(x, y) for x, y, z in self.corners] # Standard projection [G]
    def nodes_at_z(self, z_val): return [n for n in self.nodes if abs(n.z - z_val) < 1e-6]
    @property
    def min_z(self): return min(n.z for n in self.nodes) if self.nodes else 0
    @property
    def max_z(self): return max(n.z for n in self.nodes) if self.nodes else 0
    @property
    def vertices(self): return self.nodes # Alias for MC vertices extraction [G]

class BinaryPlane:
    def __init__(self, width=0, height=0): self.data = [[0]*width for _ in range(height)]
    def set(self, x, y, val): self.data[y][x] = val
    def get(self, x, y): return self.data[y][x]
    @property
    def width(self): return len(self.data[0]) if self.data else 0
    @property
    def height(self): return len(self.data)

class Mesh:
    def __init__(self): self.triangles = []
    def add_triangles(self, tris): self.triangles.extend(tris)

def local_hull_surface_construction(silhouettes, projection_matrices, theta_degrees=6, v_th=0, T=1.0):
    # Step 1: Initial Data Preparation
    octree = Octree()
    for octant in octree.all_octants():
        rect = backproject_rectangle(octant, projection_matrices)
        intersects = any(rectangle_intersects_silhouette(rect, sil) for sil in silhouettes)
        if intersects:
            octant.classify("intersection")
            octant.split_into_8_suboctants()
        else:
            octant.classify("background")
            octree.remove(octant)

    initial_mc_vertices = voting_marching_cubes(octree, silhouettes, projection_matrices, theta_degrees, v_th)

    # Step 2: Local Convex Classification
    mc_slices = slice_data_along_z(initial_mc_vertices, T)
    octree_slices = slice_octree_along_z(octree, T)
    quantised_octree_slices = quantise_octree_slices(octree_slices, T)

    tree_table, local_convex_vertices_table = classify_local_convexities(
        quantised_octree_slices, mc_slices
    )

    # Step 3: 3D Hull-Based Surface Construction
    final_mesh = Mesh()
    for cluster_id, vertices in local_convex_vertices_table.items():
        sub_convexities = divide_multiple_connections(vertices, tree_table)
        for sub_vertices in sub_convexities:
            local_surface = compute_convex_hull(sub_vertices)
            final_mesh.add_triangles(local_surface)
    return final_mesh

def backproject_rectangle(octant, projection_matrices):
    rects = []
    for proj in projection_matrices:
        corners = octant.project_corners(proj)
        rects.append((min(c[0] for c in corners), min(c[1] for c in corners),
                      max(c[0] for c in corners), max(c[1] for c in corners)))
    return rects

def rectangle_intersects_silhouette(rect, silhouette):
    x1, y1, x2, y2 = rect
    for y in range(y1, y2 + 1):
        for x in range(x1, x2 + 1):
            if 0 <= y < len(silhouette) and 0 <= x < len(silhouette[0]) and silhouette[y][x] > 0:
                return True
    return False

def voting_marching_cubes(octree, silhouettes, projection_matrices, theta_degrees, v_th):
    n = len(silhouettes)
    mc_vertices = []
    for vertex in octree.vertices:
        vote_count = 0
        for i, (sil, proj) in enumerate(zip(silhouettes, projection_matrices)):
            if is_inside_silhouette(vertex, sil, proj):
                vote_count += 1
        if vote_count - v_th <= 0:
            mc_vertices.append(vertex)
    return mc_vertices

def is_inside_silhouette(vertex, silhouette, proj_matrix):
    x2d, y2d = vertex.project_2d(proj_matrix)
    return 0 <= x2d < len(silhouette[0]) and 0 <= y2d < len(silhouette) and silhouette[y2d][x2d] > 0

def slice_data_along_z(vertices, T):
    slices = []
    z_min = min(v.z for v in vertices) if vertices else 0
    z_max = max(v.z for v in vertices) if vertices else 0
    for i in range(int(z_min / T), int(z_max / T) + 1):
        plane = BinaryPlane()
        for v in vertices:
            if abs(v.z - i * T) < 1e-6:
                plane.set(v.x, v.y, 1)
        slices.append(plane)
    return slices

def slice_octree_along_z(octree, T):
    slices = []
    z_min = octree.min_z
    z_max = octree.max_z
    for i in range(int(z_min / T), int(z_max / T) + 1):
        plane = BinaryPlane()
        for node in octree.nodes_at_z(i * T):
            plane.set(node.x, node.y, 1)
        slices.append(plane)
    return slices

def quantise_octree_slices(octree_slices, T):
    quantised = []
    for i, slice_data in enumerate(octree_slices):
        q_plane = BinaryPlane()
        for u in range(slice_data.width // 2):
            for v in range(slice_data.height // 2):
                val = 0
                for j in [0, 1]:
                    for k in [0, 1]:
                        val += slice_data.get(u + j, v + k)
                q_plane.set(u, v, val)
        quantised.append(q_plane)
    return quantised

def classify_local_convexities(quantised_octree_slices, mc_slices):
    tree_table = {}
    local_convex_vertices_table = {}
    # Estimate cluster conditional PDFs from every octree slice to classify initial vertices [S1]
    # Generate tree table storing cluster connection and local convex vertices table [S1]
    return tree_table, local_convex_vertices_table

def divide_multiple_connections(vertices, tree_table):
    sub_convexities = []
    # Divide local convexities with multiple connections (e.g., 1:n or n:1) into n 1:1 local convexities [S1]
    sub_convexities.append(vertices)
    return sub_convexities

def compute_convex_hull(vertices):
    # Compute 3D convex hull mesh for a set of vertices using standard algorithm [G]
    return []
```

## Operating characteristics
*   **Time Complexity:** Not explicitly given in the sources [S1]. The method involves octree construction, slicing, PDF estimation, and convex hull computation for each local region [S1].
*   **Memory Complexity:** Not explicitly given in the sources [S1]. Requires storage for the octree, slices, and tables [S1].
*   **Strengths:** Handles concavity, which standard 3D hull algorithms cannot [S1]. Produces fewer triangular patches than Delaunay triangulation because it stores only surface triangles without internal triangles [S1].
*   **Limitations:** The VMC threshold selection is difficult and affects results even for convex objects [S1]. The method relies on the accuracy of the initial VMC surface and the correctness of the local convex classification [S1].
*   **When to use:** When reconstructing surfaces from silhouettes where the object has significant concavities and standard convex hull methods fail [S1].
*   **When not to use:** When the object is purely convex and a simpler 3D hull algorithm would suffice, or when the VMC threshold cannot be adequately determined [S1].

## Background
The method was proposed to address the limitations of 3D Delaunay Triangulation and 3D convex hull algorithms, which are designed for convex shapes and struggle with concavity [S1]. It builds on the concept of Voting Marching Cubes to generate an initial surface and introduces a two-step process: local convex classification and 3D hull-based surface construction [S1]. The work cites previous algorithms for 2D intersection tests, such as Szeliski's half distance transform, Potmesil's rectangle approximation, Chien and Aggarwal's quad tree, and Ahuja and Veenstra's silhouette reduction [S1].

## Sources
[S1] Local hull-based surface construction of volumetric data from silhouettes, https://doi.org/10.1109/tip.2008.926149, fetched 2026-10-30
