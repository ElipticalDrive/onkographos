# Manifold Dual Contouring

Also called: DC with topology-preserving vertex clustering, MDC, Manifold DC, PDF Manifold Dual Contouring, adaptive contouring with topology constraint

## Overview
Manifold Dual Contouring (MDC) is an isosurface extraction method that extends Dual Contouring to guarantee the generated mesh is a closed 2-manifold even under adaptive simplification [S1, S2]. It solves the topological inconsistencies (non-manifold vertices and edges) inherent in standard Dual Contouring on adaptive octree grids by introducing an octree-based topology-preserving vertex-clustering algorithm [S1, S4]. Unlike its siblings, it allows multiple contour components within a single octree cell and places no limit on the number of intersections per cell edge, enabling more aggressive simplification of complex or thin geometry [S1][S7, unofficial]. It builds on [QEF-based vertex placement](23090-qef-based-vertex-placement.md) by integrating a specific Euler characteristic constraint into the clustering process to enforce manifoldness [S1].

## How it works
MDC operates on an implicit scalar field (typically a Signed Distance Function, SDF) sampled on an octree grid [S5, S1]. It generates a mesh by placing one or more vertices inside each grid cell intersecting the isosurface, where vertex positions are determined by minimizing a Quadratic Error Function (QEF) [S1, S5]. The key distinction from standard Dual Contouring is the use of a vertex tree and a topology constraint during clustering to ensure the final surface is a 2-manifold [S1].

### Inputs and Outputs
- **Input**: An octree structure representing a scalar field $\psi: \mathbb{R}^3 \rightarrow \mathbb{R}$. The field must be continuous enough to allow gradient estimation (e.g., SDF); it is not applicable to discrete occupancy fields [S5].
- **Output**: A triangle mesh representing the zero-level set $\psi(p) = 0$. The mesh is guaranteed to be a closed 2-manifold preserving the genus of the original surface [S1].

### Data Structures
The algorithm relies on an octree where each node contains:
- `Type`: Node type (Leaf or Internal) [S6, unofficial].
- `corners`: An 8-bit integer encoding the sign of the scalar field at the 8 corners of the cell (0 for negative, 1 for positive) [S6, unofficial].
- `vertices`: An array of `MdcVertex` objects associated with this cell [S6, unofficial].
- `children`: An array of 8 child nodes (for internal nodes) [S6, unofficial].

Each `MdcVertex` contains:
- `pos`: The 3D position of the vertex [S6, unofficial].
- `normal`: The unit normal vector at the vertex [S6, unofficial].
- `qef`: The Quadratic Error Function data (matrix and vector) used to compute position [S6, unofficial].
- `euler`: The Euler characteristic contribution of the vertex's local surface patch [S6, unofficial].
- `eis`: An array counting edge intersections associated with the vertex [S6, unofficial].
- `parent`: Pointer to the parent vertex in the clustering hierarchy (null if root) [S6, unofficial].
- `collapsible`: A boolean flag indicating if the vertex can be removed during simplification [S6, unofficial].
- `surface_index`: An identifier for the surface component the vertex belongs to [S6, unofficial].
- `face_prop2`: A boolean flag related to face property checks (see [S6, unofficial]) [S6, unofficial].

### Steps

1. **Sampling 1D Points**: For every edge in the grid where the scalar field changes sign, compute the intersection point $p_e$ assuming linearity [S5].
   $$ p_e = \frac{\psi(p_{out}) p_{out} - \psi(p_{in}) p_{in}}{\psi(p_{out}) - \psi(p_{in})} $$
   where $p_{in}$ and $p_{out}$ are the grid vertices at the edge endpoints [S5].

2. **Partitioning and 3D Point Identification**: Within each zero-crossing cell, partition the 1D points based on adjacency to form faces (following Dual Marching Cubes patterns) [S5]. Each partition corresponds to a potential sharp feature or surface patch [S5].

3. **Vertex Clustering (Vertex Tree Construction)**:
   - Recursively traverse the octree. For leaf nodes, identify 1D points and group them into clusters based on connectivity [S6, unofficial].
   - For internal nodes, cluster vertices from children. Vertices from children are collected and grouped by `surface_index` [S6, unofficial].
   - **Face Clustering**: If processing a face between two nodes, recursively process sub-faces and sub-edges to collect vertices [S6, unofficial].
   - **Edge Clustering**: If processing an edge between four nodes, recursively process sub-edges to collect vertices [S6, unofficial].
   - **Merging**: Stray vertices (those not assigned to a surface component) are assigned to the highest existing index or a new one [S6, unofficial].

4. **Topology Constraint and Collapsibility Check**:
   A vertex $v$ is marked as collapsible if:
   - The associated QEF error is below a user-specified threshold [S1][S7, unofficial].
   - The edge count $e(S_v)$ and Euler characteristic $\chi(S_v)$ of the surface patch $S_v$ associated with $v$ satisfy specific conditions [S1].
   
   The Euler characteristic of the combined surface $S_v$ within cell $C_v$ is calculated as:
   $$ \chi(S_v) = \sum_k \chi(S_{v_k}) - \frac{\sum_k e(S_{v_k})}{4} $$
   where $S_{v_k}$ are the components from child cells, and $e(S_{v_k})$ is the number of intersections along internal edges [S1].
   
   For a disk-like surface patch, $\chi(S_v)$ must equal 1 [S7, unofficial]. The algorithm checks if collapsing a vertex would violate the manifold property (e.g., by creating a hole or changing the genus) [S1].

5. **QEF Minimization**:
   For each cluster of vertices that are not collapsed, construct a QEF using the Hermite data (intersection points and normals) from the edges associated with the cluster [S1].
   - The normal $n$ for a vertex is computed as the average of the normals of the 1D points in its partition, normalized [S6, unofficial].
   - The normal at a 1D point is estimated using the gradient of the scalar field:
     $$ n = \frac{1}{2H} [\psi(x+H,y,z)-\psi(x-H,y,z), \psi(x,y+H,z)-\psi(x,y-H,z), \psi(x,y,z+H)-\psi(x,y,z-H)]^T $$
     where $H=1$ [S6, unofficial].
   - Solve the QEF to find the optimal vertex position $v_c$ using the method described in [QEF-based vertex placement](23090-qef-based-vertex-placement.md) [S1].

6. **Index Processing and Triangle Generation**:
   - Traverse the octree to generate triangle indices [S1].
   - For each edge in the grid containing a sign change, identify the four adjacent cells [S1].
   - Select the appropriate vertex from each cell (following parent pointers to the root of the cluster) [S6, unofficial].
   - Construct a quadrilateral from these four vertices and split it into two triangles [S5].
   - The topology of the triangles is determined by the sign changes at the cell corners and the selected vertices [S1].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def manifold_dual_contouring(octree, error_threshold):
    """
    octree: Root node of the octree representing the scalar field.
    error_threshold: Maximum allowable QEF error for vertex collapse [S1][S7, unofficial].
    Returns: List of MeshVertex objects and triangle indices.
    """
    collected_vertices = []
    
    def cluster_cell(node):
        if node is None: return
        if node.Type == Node_Leaf:
            # Sample 1D points on zero-crossing edges [S5][S6, unofficial]
            intersections = []
            for edge_idx in node.zero_crossing_edges:
                p1, p2 = node.edge_endpoints(edge_idx)
                d1, d2 = node.field(p1), node.field(p2)
                p_e = p1 + (-d1) / (d2 - d1) * (p2 - p1)
                n = node.field.gradient(p_e)
                intersections.append((p_e, n))
            # Create initial vertices for partitions [S5][S6, unofficial]
            node.vertices = create_initial_vertices(intersections)
        else:
            # Recursively process children [S6, unofficial]
            for child in node.children:
                cluster_cell(child)
            # Collect stray vertices from children [S6, unofficial]
            collected = collect_stray_vertices(node)
            node.vertices = cluster_collected_vertices(collected, error_threshold)
        return node

    def cluster_collected_vertices(collected, threshold):
        new_vertices = []
        for surface_idx in get_unique_surface_indices(collected):
            group = [v for v in collected if v.surface_index == surface_idx]
            # Check Euler characteristic constraint [S1]
            chi = sum(v.euler for v in group) - sum(v.eis_count for v in group) / 4.0
            if chi != 1.0:  # Disk-like requirement [S7, unofficial]
                continue  # Cannot collapse to single vertex
            # Check QEF error threshold [S1][S7, unofficial]
            qef_data = merge_qefs(group)
            error = qef_data.solve_error()
            if error > threshold:
                continue
            # Solve QEF for position [S1][S6, unofficial]
            pos = qef_data.solve()
            # Compute normal as average of partition normals, normalized [S6, unofficial]
            normal = normalize(sum(v.normal for v in group) / len(group))
            new_v = MdcVertex(pos=pos, normal=normal, qef=qef_data, euler=chi, collapsible=True)
            for v in group: v.parent = new_v
            new_vertices.append(new_v)
        return new_vertices

    def collect_stray_vertices(node):
        stray = []
        for child in node.children:
            if child is None: continue
            for v in child.vertices:
                if v.surface_index == -1:
                    stray.append(v)
        return stray

    # Execute traversal
    cluster_cell(octree)
    
    # Generate indices by traversing edges and assembling quads/triangles [S1][S5]
    indices = generate_triangle_indices(octree)
    return octree.vertices, indices

def create_initial_vertices(intersections):
    """Creates one vertex per partition of intersections based on adjacency [S5]."""
    partitions = group_by_adjacency(intersections)
    vertices = []
    for part in partitions:
        qef = build_qef(part)
        pos = qef.solve()
        normal = normalize(sum(n for _, n in part))
        vertices.append(MdcVertex(pos=pos, normal=normal, qef=qef, surface_index=-1))
    return vertices

def build_qef(points_normals):
    """Builds QEF matrix M and rhs b from Hermite data [G]."""
    M = [[0.0]*3 for _ in range(3)]
    b = [0.0, 0.0, 0.0]
    for p, n in points_normals:
        for i in range(3):
            for j in range(3):
                M[i][j] += n[i] * n[j]
            dot_np = sum(n[k]*p[k] for k in range(3))
            b[i] += dot_np * n[i]
    return QEFData(M, b)

class QEFData:
    def __init__(self, M, b):
        self.M = M
        self.b = b
    def solve_error(self):
        v = self.solve()
        return sum((sum(self.M[i][j]*v[j] for j in range(3)) - self.b[i])**2 for i in range(3))
    def solve(self):
        # Solve Mv = b using Gaussian elimination [G]
        aug = [self.M[i][:] + [self.b[i]] for i in range(3)]
        for i in range(3):
            pivot_idx = i + max(range(i, 3), key=lambda k: abs(aug[k][i]))
            aug[i], aug[pivot_idx] = aug[pivot_idx], aug[i]
            pivot = aug[i][i]
            if abs(pivot) < 1e-12:
                return [0.0, 0.0, 0.0]
            for j in range(i, 4): aug[i][j] /= pivot
            for k in range(3):
                if k != i:
                    factor = aug[k][i]
                    for j in range(i, 4): aug[k][j] -= factor * aug[i][j]
        return [aug[i][3] for i in range(3)]
```

### Parameters
- **QEF Error Threshold**: A user-specified value determining the maximum allowable error for a vertex to be considered collapsible. Lower values preserve more detail; higher values allow more simplification [S1][S7, unofficial].
- **EnforceManifold**: A boolean flag (default true) controlling whether the topology constraint is applied [S6, unofficial].

### Edge Cases and Pitfalls
- **Intersecting Polygons**: Although the mesh is topologically manifold, it may still contain geometrically intersecting polygons, especially when multiple vertices are placed in a cell or due to Hermite data positioning [S1][S7, unofficial].
- **Sharp Features**: MDC may fail to reproduce sharp features properly if the cell requires a single vertex for manifoldness but geometrically requires more than one [S8, unofficial].
- **Occupancy Fields**: MDC is not applicable to discrete occupancy fields because it assumes linearity and uses gradients as normals, which are incompatible with discrete values [S5].
- **Singular QEF**: If normals are collinear, the QEF matrix is singular. Regularization (e.g., adding $\epsilon I$) or SVD truncation is required [G].

## Subtopics

### [Manifold Dual Contouring - Index Processing and Triangle Generation](3699-manifold-dual-contouring-index-processing-and-triangle-gener.md)
This method processes the vertices associated with the eight corners of an octree cell to generate triangle indices for the resulting mesh. It resolves connectivity by selecting the most appropriate vertex from a hierarchy of clustered vertices (parent pointers) and determines triangle topology based on the sign changes of the implicit function at the cell corners. It differs from its siblings, Edge Contouring and Face Contouring, by handling the specific logic of vertex selection and local triangle assembly within a single cell context, relying on the recursive traversal of those siblings to coordinate across adaptive boundaries.

### [Connectivity Generation via Recursive Traversal](7454-connectivity-generation-via-recursive-traversal.md)
This algorithm extracts the topological connectivity of a surface represented by an octree by enumerating the minimal edges intersected by the surface. It establishes a one-to-one relationship between surface patches and these minimal edges, serving as the connectivity generation phase for Manifold Dual Contouring. Unlike methods that rely on global optimization, it uses local recursive traversal to identify where surface patches should be formed, enabling the subsequent placement of dual nodes.

### Manifold Dual Contouring - Face Clustering
If nodes[0] or nodes[1] is null, return. If nodes[0].Type != Node_Leaf or nodes[1].Type != Node_Leaf: loop i from 0 to 3. Create face_nodes array size 2. Loop j from 0 to 1: if nodes[j] is null, continue. If nodes[j].Type != Node_Internal, face_nodes[j] = nodes[j]. Else, face_nodes[j] = nodes[j].children[Utilities.TFaceProcFaceMask[direction][i][j]]. Call ClusterFace(face_nodes, Utilities.TFaceProcFaceMask[direction][i][2], intHolder, collected_vertices). Define orders array: {{0,0,1,1}, {0,1,0,1}}. Loop i from 0 to 3. Create edge_nodes array size 4. Loop j from 0 to 3: get node index from nodes[orders[Utilities.TFaceProcEdgeMask[direction][i][0]][j]]. If null, continue. If node.Type != Node_Internal, edge_nodes[j] = node. Else, edge_nodes[j] = node.children[Utilities.TFaceProcEdgeMask[direction][i][1+j]]. Call ClusterEdge(edge_nodes, Utilities.TFaceProcEdgeMask[direction][i][5], intHolder, collected_vertices) [S6, unofficial].

### Subdivision for Manifoldness
A post-subdivision step to handle non-manifold edges and vertices created by Dual Contouring [S9]. If non-manifold configuration is detected, apply a subdivision step to the involved cells [S9]. If subdivision is forbidden due to maximum octree depth, resolve non-manifoldness by duplicating vertices that are non-manifold or incident to a non-manifold edge [S9]. Alternatively, Manifold Dual Contouring [SJW07] could be used instead of Dual Contouring [S9].

### Zhang and Qian Dual Contouring
A modification of the octree-based dual contouring method to construct surface and volumetric meshes for complicated domains, guaranteeing correct topology by categorizing cells into topology groups and introducing additional minimizer points [S2]. Generate one base mesh using the original DC method. Consider all octree leaf cells and categorize them into 31 topology groups. Compute the values of face and body saddle points based on a trilinear representation inside the cells to discriminate between the topology groups. Modify the base mesh and introduce more minimizer points within the same cell. Update mesh connectivities using the minimizer points to preserve the correct topology. Apply Laplacian smoothing to improve mesh quality. For tetrahedral meshes, apply a combination of edge-contraction, smoothing, and optimization [S2].

## Operating characteristics
- **Time Complexity**: The extra computation time for enforcing the manifold criterion is negligible compared to QEF operations when using the fast recursive algorithm [S7, unofficial]. The method runs approximately an order of magnitude faster than Attali's method on iso-surfaces of similar complexity at the same grid resolution [S1][S7, unofficial].
- **Memory Complexity**: Requires storage for the octree, vertex tree, and QEF data for each vertex. The vertex tree allows efficient simplification without rebuilding [S1][S7, unofficial].
- **Measured Performance**: On a 3-GHz Pentium with 2 GB RAM, clustering a 476,184-polygon model takes 5.58 sec without the manifold criterion and 5.76 sec with it; polygon generation takes 1.12 sec, yielding 78 simplified polygons [S7, unofficial]. Clustering an 878,368-polygon model takes 10.89 sec without the criterion and 10.99 sec with it; polygon generation takes 2.01 sec, yielding 30,002 simplified polygons [S1].
- **Strengths**: Guarantees manifoldness under adaptive simplification; preserves sharp features; allows multiple vertices per cell; no restriction on intersections per edge; efficient off-line simplification [S1][S7, unofficial].
- **Limitations**: May produce intersecting polygons; not suitable for occupancy fields; may fail to reproduce sharp features if manifold constraint forces vertex merging [S1, S5][S8, unofficial].
- **When to Use**: Real-time navigation of complex volumes where adaptive simplification is needed; applications requiring guaranteed manifoldness for downstream processing (e.g., simulation, 3D printing) [S7, unofficial].
- **When Not to Use**: When working with discrete occupancy fields; when geometric intersection-free output is strictly required without post-processing [S5][S7, unofficial].

## Background
Manifold Dual Contouring was proposed by Scott Schaefer, Tao Ju, and Joe Warren, published in IEEE TVCG in 2007 [S1]. It extends the original Dual Contouring method by Ju et al. [3] to address the non-manifold issues that arise in adaptive settings [S1, S4]. The method was the first to develop a manifold-preserving criterion for octree-based vertex-clustering methods [S1]. It builds on the Hermite Dual Marching Cubes approach by Nielson [26] and incorporates QEF minimization for vertex placement [S1]. Subsequent work has explored variants such as Zhang and Qian's topology group categorization [S2] and post-subdivision techniques for handling non-manifoldness [S9].

## Sources
[S1] Manifold Dual Contouring, https://doi.org/10.1109/tvcg.2007.1012, fetched 2026-10-26
[S2] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S3] Isosurface, https://en.wikipedia.org/wiki/Isosurface, fetched 2026-10-26
[S4] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S5] Occupancy-Based Dual Contouring, https://arxiv.org/abs/2409.13418v1, fetched 2026-10-26
[S6] proton2/Manifold-dual-contouring-Java, https://github.com/proton2/Manifold-dual-contouring-Java, fetched 2026-10-26 (unofficial)
[S7] PDF Manifold Dual Contouring, https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf, fetched 2026-10-27 (unofficial)
[S8] A simple adversarial model for dual contouring, https://www.mattkeeter.com/blog/2023-04-23-adversarial/, fetched 2026-10-28 (unofficial)
[S9] Feature-Preserving Offset Mesh Generation from Topology-Adapted Octrees, https://doi.org/10.1111/cgf.14906, fetched 2026-10-26
