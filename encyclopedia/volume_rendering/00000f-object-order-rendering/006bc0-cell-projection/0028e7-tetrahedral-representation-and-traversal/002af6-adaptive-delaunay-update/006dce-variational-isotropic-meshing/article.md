# Variational Isotropic Meshing

Also called: CVT for Implicit Surfaces, Delaunay refinement with CVT optimization

## Overview
Variational Isotropic Meshing is a two-phase method to compute high-quality meshes from an implicit surface $S$ (a 2-manifold) in a domain $\Omega \subset \mathbb{R}^3$ [S1]. Phase 1 builds an initial homeomorphic mesh via Delaunay refinement [S1]. Phase 2 optimizes the mesh via relaxation to improve sample distribution and approximation quality [S1]. It sets itself apart from standard Delaunay refinement by incorporating a variational relaxation phase that optimizes vertex positions via Centroidal Voronoi Tessellation (CVT) principles and Quadric Error Metrics (QEM), ensuring uniform normal variation and improved shape approximation [S1].

## How it works
The method operates in two distinct phases: an initial **Delaunay Refinement** phase to establish a homeomorphic mesh satisfying geometric and topological constraints, followed by a **Relaxation** phase to optimize vertex distribution and approximation quality [S1].

### Inputs and Outputs
*   **Input**: An implicit surface $S$ defined by a function $f: \Omega \to \mathbb{R}$, where $S = \{x \in \Omega \mid f(x) = 0\}$ [S1]. The function $f$ must allow evaluation of $f(x)$ and its gradient $\nabla f(x)$ for any $x \in \Omega$ [S1]. The domain $\Omega$ is a finite box [S1].
*   **Output**: A triangular mesh $M$ that is homeomorphic to $S$, locally Delaunay, and optimized for isotropic sampling and geometric approximation [S1].

### Data Structures
*   **Mesh $M$**: A set of vertices $V$, edges $E$, and triangles $T$ [G].
*   **Voronoi Diagram $VorP|S$**: The restriction of the 3D Voronoi diagram of the vertex set $P$ to the surface $S$ [S1].
*   **Priority Queue**: A max-heap storing triangles $t \in T$ with associated priority values $P_t$, used in Geometrical Refinement [S1].
*   **Vertex Attributes**: Each vertex $p$ stores its position, estimated normal $n_p$, and incident facets [G].

### Parameters
*   $\lambda$: User-defined coefficient for the face distance bound, $0 < \lambda < 1$ [S1]. Experimental values include 0.2, 0.1, 0.05, 0.025, and 0.01 [S1].
*   $d$: The shortest edge length of the bounding box of the domain $\Omega$ [S1].
*   $L$: The bound for the face distance condition, $L = \lambda \cdot d$ [S1].
*   $\gamma$: Gradation parameter for curvature-adaptive sampling. $\gamma = 0$ for uniform sampling; $\gamma > 0$ for curvature-adaptive sampling [S1].
*   $\epsilon$: Small offset to handle perfectly flat regions. Typical value: $10^{-50}$ [S1].

### Phase 1: Delaunay Refinement
This phase builds an initial mesh that is homeomorphic to $S$ and approximates its geometry [S1]. It ensures two conditions are met for all facets $\sigma$ in the current mesh restricted to the surface, $DelP|S$ [S1].

#### 1. Face Distance Condition
For any facet $\sigma \in DelP|S$, calculate the face distance $DF(\sigma)$ [S1].
$$ DF(\sigma) = \| c_\sigma - q_{max} \| $$
where $c_\sigma$ is the circumcenter of $\sigma$, and $q_{max}$ is the furthest intersection point between the dual Voronoi edge $V_\sigma^*$ and the implicit surface $S$ [S1].

If $DF(\sigma) \ge L$, the condition is violated [S1]. The algorithm inserts the intersection point $q$ (between the dual of $\sigma$ and the surface) into $VorP|S$ and updates the triangulation [S1].

#### 2. Topological Disk Condition
For every vertex $p$, let $N_p$ be the set of facets incident to $p$ [S1]. The mesh must satisfy the topological disk condition: all facets in $N_p$ must form a topological disk around $p$ [S1].

If this condition is not fulfilled, find the facet $\sigma \in N_p$ that maximizes $DF(\sigma)$ [S1]. Insert the corresponding intersection $q$ (between the dual of $\sigma$ and the surface) into $VorP|S$ and update the triangulation [S1].

#### 3. Geometrical Refinement (Vertex Insertion)
If the mesh does not have enough vertices to meet user requirements, new vertices are added using a priority queue based on curvature [S1].

**Priority Calculation**:
For each triangle $t$ with vertices $p_1, p_2, p_3$, calculate the priority $P_t$:
$$ P_t = \frac{|t| \cdot (9 - \| n_1 + n_2 + n_3 \|^2)}{\gamma + \epsilon} $$
where:
*   $|t|$ is the area of triangle $t$ [S1].
*   $n_k$ is the estimated normal at vertex $p_k$, computed as $n_k = -\frac{\nabla f(p_k)}{\|\nabla f(p_k)\|}$ [S1].
*   $\gamma$ and $\epsilon$ are the gradation and offset parameters [S1].

**Refinement Loop**:
1.  Pop the triangle $t$ with the highest priority $P_t$ from the queue [S1].
2.  Calculate the circumcenter $c_t$ of $t$ [S1].
    *   **Pitfall Handling (Obtuse Triangles)**: If $t$ contains an obtuse angle, $c_t$ lies outside $t$. Constrain $c_t$ to lie within the boundary of $t$ to maintain consistency between neighboring Voronoi cells [S1].
3.  Add a new vertex $q_t$ at the constrained circumcenter [S1].
4.  Split $t$ into three new triangles using the original vertices and $q_t$ [S1].
5.  Update the triangulation locally via edge flips to restore the local Delaunay property [S1].
    *   **Edge Flip Condition**: An edge $e$ shared by triangles $t_1$ and $t_2$ is flipped if the sum of the angles opposite to $e$ is greater than $\pi$ ($\alpha + \beta > \pi$) [S1].
6.  Calculate priorities for the three new triangles and push them into the queue [S1].
7.  Repeat until the desired number of vertices is reached [S1].

### Phase 2: Relaxation
This phase optimizes the mesh by moving vertices to improve isotropic sampling and approximation quality [S1]. It iterates until convergence or a fixed number of iterations [S1].

#### 1. Isotropic Sampling (CVT Relaxation)
For each vertex $p_i$, compute its geodesic Voronoi cell $V_i$ approximated by piecewise linear cells [S1]. The cell boundary consists of midpoints of edges incident to $p_i$ and circumcenters of adjacent triangles [S1].
*   **Pitfall Handling**: If an adjacent triangle is obtuse, its circumcenter is constrained to the triangle boundary. This may result in fewer than $2n$ triangles in the Voronoi cell approximation for a vertex with $n$ neighbors [S1].

Compute the weighted barycenter $\bar{p}_i$ of the Voronoi cell $V_i$:
$$ \bar{p}_i = \frac{\sum_{t \in V_i} \chi_t \cdot c_t \cdot A_t}{\sum_{t \in V_i} \chi_t \cdot A_t} $$
where $c_t$ is the circumcenter, $A_t$ is the area, and $\chi_t$ is a weight associated with triangle $t$ in the Voronoi cell [S1].

**Weight Calculation**:
For a triangle $t$ adjacent to vertex $p$, the weight $\chi$ is:
$$ \chi = \frac{9 - \| n_p + n_1 + n_2 \|^2}{\gamma + \epsilon} $$
where:
*   $n_p$ is the estimated normal at $p$ ($n_p = -\frac{\nabla f(p)}{\|\nabla f(p)\|}$) [S1].
*   $n_1, n_2$ are the estimated normals at the barycenters of the two triangles sharing the edge opposite to $p$ in the Voronoi cell approximation, projected onto the surface using Newton's method [S1].

**Vertex Update**:
Move vertex $p_i$ to the barycenter $\bar{p}_i$, constrained to the local tangent plane at $p_i$:
$$ p_i^{t+1} = p_i^t - \langle p_i^t - \bar{p}_i^t, n_i^t \rangle \cdot n_i^t $$
where $n_i^t$ is the normal at $p_i$ at iteration $t$ [S1].

#### 2. Approximation Quality Enhancement (QEM Relocation)
After isotropic sampling, vertices are relocated to minimize the Quadric Error Metric (QEM) to improve geometric approximation [S1]. This step moves vertices in the normal direction to better fit the implicit surface [S1].

Minimize the functional:
$$ E_i = \int_{x \in V_i} \chi(x) \cdot \| x - p_i \|^2 dx $$
where $V_i$ is the geodesic Voronoi cell approximated by piecewise linear cells, and $\chi(x)$ is a weight [S1].

#### 3. Triangulation Update
After vertex relocation, check for non-local Delaunay edges in the mesh [S1]. Flip any edge $e$ where the sum of opposite angles $\alpha + \beta > \pi$ [S1]. This maintains the local Delaunay property required for the next iteration's Voronoi cell computation [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Vec3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z
    def __add__(self, other): return Vec3(self.x+other.x, self.y+other.y, self.z+other.z)
    def __sub__(self, other): return Vec3(self.x-other.x, self.y-other.y, self.z-other.z)
    def __mul__(self, s): return Vec3(self.x*s, self.y*s, self.z*s)
    def __rmul__(self, s): return self.__mul__(s)
    def dot(self, other): return self.x*other.x + self.y*other.y + self.z*other.z
    def norm(self): return math.sqrt(self.dot(self))
    def normalize(self): return self / self.norm()

def triangle_area(v0, v1, v2):
    return 0.5 * (Vec3(v1.x-v0.x, v1.y-v0.y, v1.z-v0.z).cross(Vec3(v2.x-v0.x, v2.y-v0.y, v2.z-v0.z))).norm()

def compute_circumcenter(v0, v1, v2):
    # Standard circumcenter formula for 3D triangle
    A, B, C = v0, v1, v2
    D = 2.0 * (A.x*(B.y-C.y) + B.x*(C.y-A.y) + C.x*(A.y-B.y))
    if abs(D) < 1e-12: return (A+B+C)/3.0 # Degenerate case
    Ux = ((A.dot(A))*(B.y-C.y) + (B.dot(B))*(C.y-A.y) + (C.dot(C))*(A.y-B.y)) / D
    Uy = ((A.dot(A))*(C.x-B.x) + (B.dot(B))*(A.x-C.x) + (C.dot(C))*(B.x-A.x)) / D
    Uz = ((A.dot(A))*(B.z-C.z) + (B.dot(B))*(C.z-A.z) + (C.dot(C))*(A.z-B.z)) / D
    return Vec3(Ux, Uy, Uz)

def is_obtuse(v0, v1, v2):
    # Check if any angle > 90 degrees via dot products
    e0, e1, e2 = v1-v0, v2-v1, v0-v2
    return (e0.dot(e2) < 0) or (e1.dot(e0) < 0) or (e2.dot(e1) < 0)

def constrain_to_boundary(c, v0, v1, v2):
    # Simple projection of circumcenter onto triangle boundary if outside
    # For implementation: project c onto the closest edge or vertex
    # Standard computational geometry step [G]
    return c # Placeholder for exact projection logic; sources do not specify algorithm

def find_surface_intersections(dual_edge, f):
    # Find intersection points between dual Voronoi edge and implicit surface S
    # Sources do not specify the root-finding algorithm [G]
    return []

def project_normal_to_surface(grad_val, f):
    # Project gradient direction onto tangent plane via Newton's method
    # Sources do not specify the exact iteration steps [G]
    return grad_val.normalize()

def variational_isotropic_meshing(f, grad_f, domain_box, lambda_param, gamma, epsilon, target_vertex_count, max_iterations=50):
    """
    f: function returning scalar value at point x
    grad_f: function returning gradient vector at point x
    domain_box: bounding box of domain Omega
    lambda_param: coefficient for face distance bound L
    gamma: gradation parameter
    epsilon: small offset
    target_vertex_count: desired number of vertices
    max_iterations: fixed number of relaxation iterations
    """
    # Initialize mesh with a coarse homeomorphic triangulation [G]
    mesh = initialize_coarse_mesh(f, domain_box)
    
    # Phase 1: Delaunay Refinement
    while True:
        refined = False
        # Check Face Distance Condition
        for facet in mesh.facets:
            circumcenter = compute_circumcenter(*facet.vertices)
            dual_edge = compute_dual_voronoi_edge(facet)
            intersections = find_surface_intersections(dual_edge, f)
            if not intersections:
                continue
            q_max = max(intersections, key=lambda q: (circumcenter-q).norm())
            df = (circumcenter - q_max).norm()
            
            if df >= lambda_param * min_edge_length(domain_box):
                insert_vertex(mesh, q_max)
                refined = True
                break # Restart loop to maintain consistency
        
        # Check Topological Disk Condition
        if not refined:
            for vertex in mesh.vertices:
                if not is_topological_disk(vertex.neighbors):
                    incident_facets = vertex.incident_facets
                    max_df_facet = max(incident_facets, key=lambda fac: compute_df(fac))
                    dual_edge = compute_dual_voronoi_edge(max_df_facet)
                    intersections = find_surface_intersections(dual_edge, f)
                    if intersections:
                        q = intersections[0]
                        insert_vertex(mesh, q)
                        refined = True
                        break
        
        if not refined:
            break

    # Geometrical Refinement if vertex count is insufficient
    if len(mesh.vertices) < target_vertex_count:
        priority_queue = PriorityQueue()
        for triangle in mesh.triangles:
            priority = compute_priority(triangle, f, gamma, epsilon)
            priority_queue.push(triangle, priority)
        
        while len(mesh.vertices) < target_vertex_count and not priority_queue.empty():
            t, _ = priority_queue.pop()
            circumcenter = compute_circumcenter(*t.vertices)
            
            # Handle obtuse triangles
            if is_obtuse(*t.vertices):
                circumcenter = constrain_to_boundary(circumcenter, *t.vertices)
            
            new_vertex = insert_vertex(mesh, circumcenter)
            split_triangle(mesh, t, new_vertex)
            
            # Update local Delaunay via edge flips
            update_delaunay_local(mesh, t.neighbors)
            
            # Add new triangles to queue
            for new_t in t.new_triangles:
                priority = compute_priority(new_t, f, gamma, epsilon)
                priority_queue.push(new_t, priority)

    # Phase 2: Relaxation
    for iteration in range(max_iterations):
        # Step 1: Isotropic Sampling (CVT)
        for vertex in mesh.vertices:
            voronoi_cell = compute_geodesic_voronoi_cell(vertex, mesh)
            barycenter = compute_weighted_barycenter(voronoi_cell, f, gamma, epsilon)
            
            # Constrain to tangent plane
            normal = -grad_f(vertex.pos) / grad_f(vertex.pos).norm()
            vertex.pos = vertex.pos - (vertex.pos - barycenter).dot(normal) * normal
            
        # Step 2: QEM Relocation
        for vertex in mesh.vertices:
            # Move vertex along normal to minimize distance to surface
            # Using Newton's method or similar root finding for f(x)=0 [G]
            vertex.pos = project_to_surface_qem(vertex, f, grad_f)
            
        # Step 3: Triangulation Update
        for edge in mesh.edges:
            if is_non_local_delaunay(edge, mesh):
                flip_edge(mesh, edge)
                
        # Check convergence (e.g., max displacement < threshold)
        if check_convergence(mesh):
            break

    return mesh

def compute_priority(triangle, f, gamma, epsilon):
    area = triangle_area(*triangle.vertices)
    normals = [-grad_f(v.pos) / grad_f(v.pos).norm() for v in triangle.vertices]
    sum_normals = normals[0] + normals[1] + normals[2]
    numerator = area * (9.0 - sum_normals.dot(sum_normals))
    denominator = gamma + epsilon
    return numerator / denominator

def compute_weighted_barycenter(voronoi_cell, f, gamma, epsilon):
    weighted_sum = Vec3(0, 0, 0)
    weight_sum = 0.0
    p = voronoi_cell.center_vertex
    n_p = -grad_f(p.pos) / grad_f(p.pos).norm()
    
    for triangle in voronoi_cell.triangles:
        # Normals at adjacent triangle barycenters projected on surface
        bary1 = triangle.barycenter
        n1 = project_normal_to_surface(grad_f(bary1), f)
        # Identify the second adjacent triangle sharing the edge opposite to p
        # Simplified: use the other neighbor in the Voronoi cell approximation [G]
        bary2 = triangle.other_neighbor_barycenter(p)
        n2 = project_normal_to_surface(grad_f(bary2), f)
        
        chi = (9.0 - (n_p + n1 + n2).dot(n_p + n1 + n2)) / (gamma + epsilon)
        weighted_sum += chi * triangle.circumcenter * triangle.area
        weight_sum += chi * triangle.area
        
    return weighted_sum / weight_sum
```

## Operating characteristics
*   **Time Complexity**: The Delaunay refinement phase is computationally expensive due to the need to maintain a 3D Delaunay triangulation and compute surface intersections for dual Voronoi edges [S1]. The relaxation phase involves iterative vertex moves and local triangulation updates, with complexity proportional to the number of vertices and iterations [S1].
*   **Memory Complexity**: Linear in the number of vertices and triangles, storing the mesh, Voronoi cells, and priority queue [G].
*   **Strengths**: Produces high-quality, isotropic meshes with excellent geometric approximation [S1]. The variational approach ensures uniform normal variation and handles complex implicit surfaces well [S1].
*   **Limitations**: Computationally intensive, especially the initial refinement phase [S1]. Requires efficient computation of surface intersections and gradient evaluations [S1].
*   **When to use**: When high-quality meshing of implicit surfaces is required, and computational resources allow for iterative optimization [S1].
*   **When not to use**: For real-time applications requiring immediate mesh generation, or when the implicit function is expensive to evaluate [G].

## Background
The method originates from the paper "Variational implicit surface meshing" [S1]. It builds on the concept of Delaunay refinement for implicit surfaces and incorporates Centroidal Voronoi Tessellation (CVT) and Quadric Error Metrics (QEM) to optimize the resulting mesh [S1]. The method addresses the limitations of standard refinement by ensuring both topological correctness and geometric optimality [S1].

## Sources
[S1] Variational implicit surface meshing, https://doi.org/10.1016/j.cag.2009.03.016, fetched 2026-10-27
