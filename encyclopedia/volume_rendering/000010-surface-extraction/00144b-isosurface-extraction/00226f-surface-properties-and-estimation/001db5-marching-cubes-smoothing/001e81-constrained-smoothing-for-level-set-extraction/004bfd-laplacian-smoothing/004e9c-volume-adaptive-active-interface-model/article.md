# Volume-Adaptive Active Interface Model

Also called: Active Contour Model for Volume Fractions, Adaptive Laplacian Smoothing with Volume Constraints

## Overview
The Volume-Adaptive Active Interface Model is a mesh smoothing technique that reconstructs piecewise linear material interfaces from volume fraction data by iteratively balancing internal Laplacian smoothing forces with external volume-adaptive forces [S1, unofficial]. It solves the problem of accurately representing multi-material junctions and complex topologies in volume-of-fluid (VOF) or embedded boundary simulations, where traditional methods like Piecewise Linear Interface Calculation (PLIC) fail due to manifold binary segmentation constraints [S1, unofficial]. Unlike its parent [Laplacian Smoothing](3736-laplacian-smoothing.md), which only reduces noise, this method adaptively pushes the interface to match known material volumes, preventing the shrinkage artifact inherent in pure Laplacian smoothing [S1, unofficial].

## How it works
The method operates on a control point mesh defining the interface within a background grid of volume fraction data [S1, unofficial]. It iteratively updates control point positions to minimize the discrepancy between reconstructed and known material volumes while maintaining surface smoothness [S1, unofficial].

### Inputs and Outputs
- **Inputs**:
  - A set of control points $P = \{p_i\}$ defining the piecewise linear interface (edges in 2D, triangles in 3D) [S1, unofficial].
  - Volume fraction data for $M$ materials in a background grid [S1, unofficial].
  - Parameters: $\alpha$ (internal force weight), $\beta$ (external force weight), $\sigma$ (subdivision threshold) [S1, unofficial].
- **Outputs**:
  - Updated control point positions $P'$ representing the reconstructed interface [S1, unofficial].
  - Updated reconstruction error $\epsilon$ for each material in each cell [S1, unofficial].

### Data Structures
- **Control Point**: Stores 3D position $p_i$ [G].
- **Neighbor List**: For each $p_i$, a list of indices of neighboring control points (1-ring) [G].
- **Face Material Marking**: Each face $f$ in the mesh is marked with the material ID $A$ it bounds or separates [S1, unofficial]. In multi-material junctions, faces surrounding $p_i$ may be associated with different materials [S1, unofficial].
- **Volume Error**: $\epsilon(c, A)$, the signed difference between the known volume fraction of material $A$ in cell $c$ and the reconstructed volume [S1, unofficial].

### Algorithm Steps
1. **Compute Internal Force**: For each control point $p_i$, calculate the average position $d$ of its neighbors in the 1-ring. The internal force is:
   $$ F_{int} = d - p_i $$
   This force acts to smooth the surface [S1, unofficial].

2. **Compute External Force**: For each material $A$ present in the neighborhood of $p_i$:
   - Identify the set of faces $R_A$ surrounding $p_i$ that are marked with material $A$ [S1, unofficial].
   - Calculate the sum of normals $\sum_{f \in R_A} \perp_A(f)$, where $\perp_A(f)$ is the normal of face $f$ oriented into material $A$ [S1, unofficial].
   - Compute the external force for material $A$:
     $$ F_{ext}(A) = \epsilon(c, A) \sum_{f \in R_A} \perp_A(f) $$
     If $\epsilon(c, A) > 0$, material $A$ has too much volume, and the force pushes the interface to reduce it. If $\epsilon(c, A) < 0$, the force pushes to increase it [S1, unofficial].

3. **Select Material**: To handle multi-material junctions stochastically, select a single material $\xi$ randomly from the materials present in the neighborhood of $p_i$ [S1, unofficial].

4. **Compute Total Force**: Combine the internal and selected external forces:
   $$ F = \alpha F_{int} + \beta F_{ext}(\xi) $$
   where $\alpha$ and $\beta$ are weighting parameters [S1, unofficial].

5. **Update Position**: Move the control point:
   $$ p'_i = p_i + F $$

6. **Update Volume Error**: Incrementally update $\epsilon$ by calculating the oriented volume swept by the 1-ring of $p_i$ as it moves to $p'_i$ [S1, unofficial].
   - In 2D, line segments sweep to triangles [S1, unofficial].
   - In 3D, triangles sweep to tetrahedra [S1, unofficial].
   - Clip these swept volumes against the local mesh cells [S1, unofficial].
   - Use the oriented volume of the clipped swept regions to update $\epsilon$ for the relevant materials and cells [S1, unofficial].

7. **Subdivision**: If any face size exceeds the threshold $\sigma$ (max line segment length in 2D, max triangle area in 3D), subdivide the face to maintain resolution [S1, unofficial].

8. **Convergence**: Decrease $\alpha$ and $\beta$ monotonically (e.g., proportional to the change in error) until convergence [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def volume_adaptive_active_interface_model(control_points, volume_fractions, alpha, beta, sigma, max_iterations):
    """
    Reconstructs piecewise linear material interfaces from volume fraction data.
    """
    # Initialize reconstruction error epsilon for each cell and material
    epsilon = compute_initial_volume_errors(control_points, volume_fractions)
    
    for iteration in range(max_iterations):
        # Decrease weights monotonically based on error change
        alpha, beta = adjust_weights(alpha, beta, epsilon)
        
        for p_i in control_points:
            # 1. Compute Internal Force
            neighbors = get_neighbors(p_i)
            if not neighbors:
                continue
            d = average_position(neighbors)
            F_int = subtract_vectors(d, p_i.position)
            
            # 2. Identify materials in neighborhood
            materials_in_neighborhood = get_materials_around(p_i, volume_fractions)
            if not materials_in_neighborhood:
                continue
                
            # 3. Select one material randomly
            xi = random.choice(materials_in_neighborhood)
            
            # 4. Compute External Force for selected material
            R_xi = get_faces_around(p_i, material=xi)
            sum_normals = zero_vector()
            for f in R_xi:
                sum_normals = add_vectors(sum_normals, face_normal(f, material=xi))
            epsilon_c_xi = epsilon[p_i.cell_id][xi]
            F_ext = scale_vector(sum_normals, epsilon_c_xi)
            
            # 5. Compute Total Force
            F = add_vectors(scale_vector(F_int, alpha), scale_vector(F_ext, beta))
            
            # 6. Update Position
            old_pos = p_i.position
            p_i.position = add_vectors(p_i.position, F)
            
            # 7. Update Volume Error Incrementally
            swept_volumes = compute_swept_volumes(p_i, old_pos, p_i.position, control_points)
            update_epsilon(epsilon, swept_volumes, p_i.cell_id)
            
        # 8. Subdivision
        subdivide_faces(control_points, sigma)
        
        if is_converged(epsilon, alpha, beta):
            break
            
    return control_points

def compute_initial_volume_errors(control_points, volume_fractions):
    """
    Computes the initial signed error between known and reconstructed volumes.
    [G] Implementation detail: Iterate over all cells, compute volume of material regions
    defined by the initial mesh, and subtract from known volume fractions.
    """
    epsilon = {}
    for cell in volume_fractions.cells:
        epsilon[cell.id] = {}
        for material in volume_fractions.materials:
            known_vol = volume_fractions[cell.id][material]
            reconstructed_vol = compute_reconstructed_volume(cell, control_points, material)
            epsilon[cell.id][material] = known_vol - reconstructed_vol
    return epsilon

def adjust_weights(alpha, beta, epsilon):
    """
    [G] Monotonically decrease alpha and beta proportional to the change in error magnitude.
    """
    error_magnitude = sum(abs(v) for cell_eps in epsilon.values() for v in cell_eps.values())
    decay_factor = 1.0 / (1.0 + error_magnitude)
    return alpha * decay_factor, beta * decay_factor

def get_neighbors(p_i):
    """Returns list of control point indices connected to p_i in the 1-ring."""
    return p_i.neighbors

def average_position(neighbors):
    """Returns arithmetic mean of positions in neighbor list."""
    if not neighbors:
        return zero_vector()
    total = zero_vector()
    for idx in neighbors:
        total = add_vectors(total, idx.position)
    return scale_vector(total, 1.0 / len(neighbors))

def get_materials_around(p_i, volume_fractions):
    """Returns set of material IDs present in cells adjacent to p_i's 1-ring."""
    materials = set()
    for idx in get_neighbors(p_i):
        for mat in volume_fractions.cells[idx.cell_id].materials:
            materials.add(mat)
    return materials

def get_faces_around(p_i, material):
    """Returns list of faces in the 1-ring marked with the given material."""
    faces = []
    for idx in get_neighbors(p_i):
        for f in idx.faces:
            if f.material_mark == material:
                faces.append(f)
    return faces

def face_normal(face, material):
    """Returns unit normal vector of face oriented into the specified material."""
    # [G] Standard cross product of two edge vectors, normalized.
    # Orientation is flipped if dot product with material centroid direction is negative.
    v1 = subtract_vectors(face.vertex2.position, face.vertex1.position)
    v2 = subtract_vectors(face.vertex3.position, face.vertex1.position)
    n = cross_vectors(v1, v2)
    n = scale_vector(n, 1.0 / magnitude(n))
    # Ensure orientation points into material
    if dot_product(n, subtract_vectors(face.centroid, material_centroid(material))) < 0:
        n = scale_vector(n, -1.0)
    return n

def compute_swept_volumes(p_i, old_pos, new_pos, mesh):
    """
    Computes the oriented volume swept by the 1-ring of p_i moving to new_pos.
    [G] In 2D, sweep edges to triangles. In 3D, sweep triangles to tetrahedra.
    Return a map of (cell_id, material) -> oriented_volume.
    """
    swept = {}
    neighbors = get_neighbors(p_i)
    if mesh.dimension == 2:
        for edge in get_edges_around(p_i, neighbors):
            triangle = sweep_edge_to_triangle(edge, old_pos, new_pos)
            clip_and_accumulate(swept, triangle)
    else:
        for face in get_faces_around(p_i, None): # All faces in 1-ring
            tet = sweep_face_to_tetrahedron(face, old_pos, new_pos)
            clip_and_accumulate(swept, tet)
    return swept

def get_edges_around(p_i, neighbors):
    """Returns list of edge objects connecting p_i to its neighbors."""
    edges = []
    for idx in neighbors:
        edges.append(p_i.find_edge_to(idx))
    return edges

def sweep_edge_to_triangle(edge, old_pos, new_pos):
    """Creates a triangle from an edge swept along a displacement vector."""
    v1 = add_vectors(edge.v1.position, subtract_vectors(new_pos, old_pos))
    v2 = add_vectors(edge.v2.position, subtract_vectors(new_pos, old_pos))
    return Triangle(edge.v1.position, edge.v2.position, v1) # Simplified sweep geometry

def sweep_face_to_tetrahedron(face, old_pos, new_pos):
    """Creates a tetrahedron from a face swept along a displacement vector."""
    v1 = add_vectors(face.v1.position, subtract_vectors(new_pos, old_pos))
    v2 = add_vectors(face.v2.position, subtract_vectors(new_pos, old_pos))
    v3 = add_vectors(face.v3.position, subtract_vectors(new_pos, old_pos))
    return Tetrahedron(face.v1.position, face.v2.position, face.v3.position, v1) # Simplified sweep geometry

def clip_and_accumulate(swept, swept_geom):
    """
    Clips swept geometry against local mesh cells and accumulates oriented volume.
    [G] For each cell intersecting swept_geom, compute intersection volume.
    Add to swept[cell_id][material] based on material orientation.
    """
    for cell in intersecting_cells(swept_geom):
        vol = oriented_volume_of_intersection(swept_geom, cell)
        material = get_material_for_intersection(swept_geom, cell)
        if material is not None:
            if cell.id not in swept:
                swept[cell.id] = {}
            if material not in swept[cell.id]:
                swept[cell.id][material] = 0.0
            swept[cell.id][material] += vol

def intersecting_cells(swept_geom):
    """Returns list of cells whose bounding boxes intersect swept_geom."""
    return [c for c in volume_fractions.cells if bounding_box_intersects(c.bbox, swept_geom.bbox)]

def oriented_volume_of_intersection(swept_geom, cell):
    """Computes the signed volume of intersection between swept geometry and a cell."""
    # [G] Standard Sutherland-Hodgman or BSP clipping to compute intersection polyhedron volume
    intersection = clip_polyhedron(swept_geom, cell.bbox)
    return compute_polyhedron_volume(intersection)

def get_material_for_intersection(swept_geom, cell):
    """Determines which material the swept volume primarily affects in the cell."""
    # [G] Based on face material markings in the 1-ring that generated the sweep
    return swept_geom.associated_material

def update_epsilon(epsilon, swept_volumes, cell_id):
    """Adds oriented volume to epsilon[cell_id][material]."""
    if cell_id in swept_volumes:
        for mat, vol in swept_volumes[cell_id].items():
            epsilon[cell_id][mat] -= vol # Subtract swept volume from error

def subdivide_faces(control_points, sigma):
    """Splits faces exceeding sigma (length in 2D, area in 3D) by inserting midpoints."""
    for p_i in control_points:
        for f in p_i.faces:
            size = f.length if control_points.dimension == 2 else f.area
            if size > sigma:
                mid = scale_vector(add_vectors(f.v1.position, f.v2.position), 0.5)
                # [G] Insert new control point and redistribute topology
                insert_control_point(mid, f)

def is_converged(epsilon, alpha, beta):
    """Returns true if max change in epsilon or alpha/beta falls below threshold."""
    max_error = max(abs(v) for cell_eps in epsilon.values() for v in cell_eps.values())
    return max_error < 1e-4 or alpha < 1e-5 or beta < 1e-5

def zero_vector(): return [0.0, 0.0, 0.0]
def add_vectors(a, b): return [a[i]+b[i] for i in range(3)]
def subtract_vectors(a, b): return [a[i]-b[i] for i in range(3)]
def scale_vector(v, s): return [v[i]*s for i in range(3)]
def cross_vectors(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def dot_product(a, b): return sum(a[i]*b[i] for i in range(3))
def magnitude(v): return sum(x*x for x in v)**0.5
```

### Parameters
- **$\alpha$**: Weighting of the internal force. Typically set proportional to $\beta$ and monotonically decreased relative to the change in error until convergence [S1, unofficial].
- **$\beta$**: Weighting of the external force. Decreased monotonically alongside $\alpha$ [S1, unofficial].
- **$\sigma$**: Threshold parameter controlling maximum surface face size (max line segment length in 2D, max triangle area in 3D). Large values disable subdivision [S1, unofficial].

### Edge Cases and Pitfalls
- **Shrinkage**: Laplacian smoothing tends to shrink curves. This is counter-balanced by the external force, which adaptively pushes the interface to match volume fractions rather than just increasing volume [S1, unofficial].
- **Multi-material Junctions**: The stochastic selection of a single material $\xi$ per iteration handles complex junctions where multiple volumetric forces would otherwise conflict [S1, unofficial].
- **Precision**: Incremental volume updates are used for speed, but clipping swept volumes against local mesh cells is required for accuracy [S1, unofficial].

## Subtopics

### [Discrete Multi-Material Interface Reconstruction](14152-discrete-multi-material-interface-reconstruction.md)
Discrete Multi-Material Interface Reconstruction (MIR) is a method to reconstruct piecewise linear material interfaces from volume fraction data by discretizing cells into subcells, labeling them with material IDs, and optimizing the labeling to minimize interface energy while preserving volume fractions. It improves upon the [Volume-Adaptive Active Interface Model](13766-volume-adaptive-active-interface-model.md) by producing interfaces that are continuous across cell boundaries and suitable for visualization, whereas the parent model and alternatives like Piecewise Linear Interface Calculation (PLIC) are discontinuous across cell boundaries. Unlike PLIC, which is ambiguous for three or more materials due to the ordering of its binary segmentations, MIR explicitly handles $n$-material problems through a discrete labeling optimization.

## Operating characteristics
- **Time Complexity**: Not given in the sources. The incremental update of volume errors is noted as much faster than recomputing the entire volume each update [S1, unofficial].
- **Memory Complexity**: Not given in the sources. [S1, unofficial]
- **Measured Performance**:
  - On the 2D 'A' letter dataset (202 cells, 17.5% mixed), the method achieved an average mixed cell error of 0.3924% [S1, unofficial].
  - On the 2D 4-material junction dataset (7 cells, 42.86% mixed), the method achieved an average mixed cell error of 0.0043% [S1, unofficial].
  - On the SF Bay bathymetry dataset (2582x10 grid, 6.13% mixed), the method achieved 0.7640% error per mixed cell, compared to 43.8410% for Meredith's method [S1, unofficial].
  - On the Swirler dataset (128^3 grid, lower 64^3 octant), the rule-based marching method generated topology for 71% of mixed cells, while the discrete boundary method handled the swirler blades and central screen [S1, unofficial].
- **Strengths**: Handles multi-material junctions and complex topologies better than PLIC; captures volume accuracy and smoothness better than Meredith's method; captures fine details like swirler blades [S1, unofficial].
- **Limitations**: Stochastic selection handles multi-material junctions; requires careful tuning of $\alpha$ and $\beta$; subdivision may be needed for large faces [S1, unofficial].
- **When to use**: When accurate volume preservation and smooth interfaces are required for multi-material VOF or embedded boundary simulations, especially in the presence of complex junctions [S1, unofficial].
- **When not to use**: Not given in the sources. [S1, unofficial]

## Background
The Volume-Adaptive Active Interface Model was developed as part of research into scientific visualization techniques for volume fraction data and function fields [S1, unofficial]. It builds on the concept of active contour models (snakes) and Laplacian smoothing, adapting them to the specific constraints of volume fraction data in computational fluid dynamics (CFD) and embedded boundary methods [S1, unofficial]. The method was compared against PLIC, Meredith's method, and rule-based marching methods on various synthetic and real-world datasets, including VOF simulations of rising bubbles and low-swirl burners [S1, unofficial].

## Sources
[S1] Scientific visualization techniques for volume fraction data and function fields, https://escholarship.org/uc/item/41x9x1gm, fetched 2026-10-27 (unofficial)
