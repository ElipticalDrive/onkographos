# Adaptive Dual Contouring

Also called: 3D Adaptive Dual Contouring, ADC3D, Adaptive Dual Contouring based on Octree Simplification, Adaptive Octree Dual Contouring, Dual Contouring with Octree Simplification and QEF Constraints, Octree-Based Dual Contouring (3D), QEF-based Octree Marching

## Overview
Adaptive Dual Contouring (ADC) extracts a manifold mesh from a scalar density function by constructing an adaptive octree, computing a vertex position for each leaf node via a Quadratic Error Function (QEF) solver, and generating a mesh from these constrained vertices [S1, unofficial][S2, unofficial][S3, unofficial]. It differs from standard Dual Contouring by replacing the uniform grid with an octree to avoid storing homogeneous cubes, and by simplifying the octree structure itself: interior nodes are collapsed into pseudo-leaves if the QEF residual of the merged children is below a tolerance, thereby reducing tessellation in flat or low-curvature regions [S3, unofficial][S4, unofficial]. Unlike [Adaptive Contouring via Octree Vertex Clustering](2142-adaptive-contouring-via-octree-vertex-clustering.md) which clusters existing vertices, ADC generates vertices directly from QEF minimization during traversal [S2, unofficial].

## How it works
**Inputs:** A scalar density function $f(x,y,z)$, a bounding cuboid, an iso-level (typically 0), a maximum octree depth, and a simplification tolerance threshold [S1, unofficial][S2, unofficial].
**Outputs:** A list of triangle indices and vertex positions forming the isosurface mesh [S1, unofficial][S2, unofficial].

**Data Structures:**
*   `OctreeNode`:
    *   `type`: Enum (`None`, `Internal`, `Pseudo`, `Leaf`) [S4, unofficial].
    *   `position`: `Vector3` (world coordinates of the node's minimum corner) [S4, unofficial].
    *   `size`: `int` (side length of the cube in world units) [S4, unofficial].
    *   `children`: `OctreeNode[8]` (array of 8 children in Z-order) [S4, unofficial].
    *   `draw_info`: `OctreeDrawInfo` pointer/struct [S4, unofficial].
*   `OctreeDrawInfo`:
    *   `index`: `int` (vertex index in the output buffer) [S4, unofficial].
    *   `corners`: `int` (8-bit corner encoding, bit $i$ is 1 if corner $i$ is solid) [S4, unofficial].
    *   `position`: `Vector3` (the dual vertex position) [S4, unofficial].
    *   `averageNormal`: `Vector3` (normalized average of intersection normals) [S4, unofficial].
    *   `qef`: `QEF` object (the quadratic error function data) [S4, unofficial].
*   `NodeData` (alternative structure used in some implementations):
    *   `qef`: `QEF` object [S1, unofficial].
    *   `vertex`: `Vector3` [S1, unofficial].
    *   `cornerEncoding`: `int` [S1, unofficial].
    *   `index`: `int` [S1, unofficial].
    *   `size`: `float` [S1, unofficial].
*   `QEF`:
    *   `positions`: `Vector3[]` (intersection points) [S2, unofficial].
    *   `normals`: `Vector3[]` (surface normals at intersections) [S2, unofficial].
    *   `point`: `Vector3` (solution) [S2, unofficial].
    *   `error`: `float` (residual error) [S2, unofficial].
*   Lookup Tables (Static):
    *   `CHILD_MIN_OFFSETS`: `Vector3[8]` mapping child index to relative position $(0/1, 0/1, 0/1)$ [S2, unofficial].
    *   `CHILD_MIN_OFFSETS_REVERSE`: `int[2,2,2]` mapping relative position to child index [S2, unofficial].
    *   `edgevmap`: `int[12,2]` mapping edge index to two corner indices [S2, unofficial].
    *   `cellProcFaceMask`, `cellProcEdgeMask`, `faceProcFaceMask`, `faceProcEdgeMask`, `edgeProcEdgeMask`, `processEdgeMask`: Static integer arrays defining connectivity for mesh generation [S4, unofficial].

**Algorithm Steps:**

1.  **Octree Construction:**
    Recursively subdivide the bounding box. For each node, evaluate the density at its 8 corners [S2, unofficial][S4, unofficial].
    *   If all corners are solid ($corners == 255$) or all are empty ($corners == 0$), the node is homogeneous and discarded (returns null) [S2, unofficial][S4, unofficial].
    *   If the node is a leaf (max depth or no subdivision), construct a QEF from edge intersections (see Step 2) and store it in `draw_info` [S4, unofficial].
    *   If internal, recurse to children. If no children are created, discard the node [S2, unofficial].

2.  **Leaf QEF Construction:**
    For a leaf node with mixed corners:
    *   Iterate over the 12 edges of the cube [S2, unofficial].
    *   For each edge, get the two corner indices from `edgevmap` [S2, unofficial]. Check if the corner bits differ (one solid, one empty) [S2, unofficial].
    *   If they differ, find the intersection point on the edge [S4, unofficial].
        *   *Approximation:* Sample the edge at $steps=8$ intervals, finding the point with the minimum absolute function value [S2, unofficial].
        *   *Exact:* Linear interpolation between corner values $d_1, d_2$ at positions $p_1, p_2$: $p_{int} = p_1 + \frac{d_1}{d_1 - d_2}(p_2 - p_1)$ [S4, unofficial].
    *   Calculate the surface normal at the intersection using finite differences: $n = -\nabla f \approx -(\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}, \frac{\partial f}{\partial z})$ with offset $0.001$ [S2, unofficial].
    *   Accumulate intersections and normals into a `QEF` [S1, unofficial].
    *   *Bias:* Optionally add a "mass point" bias: calculate the average of all intersection points, add this point 3 times to the QEF data, and add axis-aligned bias normals $(\pm BIAS\_STRENGTH, 0, 0)$ etc. [S1, unofficial].
    *   Solve the QEF to find the vertex position [S1, unofficial].

3.  **QEF Solving and Constraint:**
    *   Solve the QEF $Q(x) = \sum (n_i \cdot (x - p_i))^2$ for $x$ [S1, unofficial].
    *   *Constraint:* If the unconstrained solution lies outside the node's bounding box, constrain the solution [S1, unofficial].
        *   Try fixing one axis to the min/max bounds (6 planes) [S1, unofficial].
        *   If no valid point, fix two axes (12 edges) [S1, unofficial].
        *   If still no valid point, use the 8 cube corners as candidates [S1, unofficial].
        *   Select the candidate with the lowest QEF error [S1, unofficial].
    *   *Note:* Some implementations use a bruteforce grid search over the node volume rather than a linear solver, which is less accurate [S4, unofficial].

4.  **Octree Simplification:**
    *   Traverse the octree bottom-up [S3, unofficial].
    *   For an internal node, sum the QEFs of all valid children [S1, unofficial][S3, unofficial].
    *   Solve the summed QEF [S1, unofficial].
    *   If the solution error is below `simplificationToleranceValue` AND the solution is within bounds (or constrained validly), collapse the node:
        *   Delete children [S1, unofficial].
        *   Mark node as `Pseudo` or `Leaf` [S1, unofficial].
        *   Assign the summed QEF solution as the node's vertex [S1, unofficial].
        *   Compute a new corner encoding for the pseudo-leaf based on the signs of the children's corners [S1, unofficial].
    *   If error is too high, keep children [S1, unofficial].

5.  **Mesh Generation:**
    *   Traverse the final (simplified) octree [S3, unofficial].
    *   For each leaf/pseudo-leaf, determine the triangle connectivity based on its `corners` encoding (standard dual contouring topology) [S4, unofficial].
    *   For internal nodes, process faces and edges to connect vertices from child nodes [S4, unofficial].
    *   Use lookup tables (`cellProcFaceMask`, etc.) to determine which edges/faces to process and how to order vertices to ensure consistent winding [S4, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def adaptive_dual_contouring(density_func, bounds_min, bounds_size, max_depth, simplification_tolerance):
    root = OctreeNode(position=bounds_min, size=bounds_size, type=NodeType.INTERNAL)
    build_octree(root, density_func, max_depth, 0)
    simplify_octree(root, simplification_tolerance)
    return generate_mesh(root)

class NodeType:
    NONE = 0
    INTERNAL = 1
    PSEUDO = 2
    LEAF = 3

class OctreeNode:
    def __init__(self, position, size, type):
        self.position = position
        self.size = size
        self.type = type
        self.children = [None] * 8
        self.draw_info = None

class OctreeDrawInfo:
    def __init__(self):
        self.index = -1
        self.corners = 0
        self.position = None
        self.average_normal = None
        self.qef = None

class QEF:
    def __init__(self, positions=None, normals=None):
        self.positions = positions if positions else []
        self.normals = normals if normals else []
        self.point = None
        self.error = 0.0

    def add(self, point, normal):
        self.positions.append(point)
        self.normals.append(normal)

def solve_qef_constrained(qef, bounds):
    if not qef.positions:
        return None
    min_pt = bounds[0]
    max_pt = bounds[1]
    best_point = None
    best_error = float('inf')
    steps = 8
    for x in [min_pt[0] + i*(max_pt[0]-min_pt[0])/steps for i in range(steps+1)]:
        for y in [min_pt[1] + i*(max_pt[1]-min_pt[1])/steps for i in range(steps+1)]:
            for z in [min_pt[2] + i*(max_pt[2]-min_pt[2])/steps for i in range(steps+1)]:
                pt = [x, y, z]
                err = 0.0
                for i in range(len(qef.positions)):
                    dx = pt[0] - qef.positions[i][0]
                    dy = pt[1] - qef.positions[i][1]
                    dz = pt[2] - qef.positions[i][2]
                    n = qef.normals[i]
                    dist = abs(dx*n[0] + dy*n[1] + dz*n[2])
                    err += dist * dist
                if err < best_error:
                    best_error = err
                    best_point = pt
    qef.point = best_point
    qef.error = best_error
    return best_point

def build_octree(node, density_func, max_depth, current_depth):
    if current_depth == max_depth:
        return construct_leaf(node, density_func)
    
    child_size = node.size / 2
    has_children = False
    
    for i in range(8):
        offset = CHILD_MIN_OFFSETS[i]
        child_pos = [node.position[j] + offset[j] * child_size for j in range(3)]
        child = OctreeNode(position=child_pos, size=child_size, type=NodeType.INTERNAL)
        
        if build_octree(child, density_func, max_depth, current_depth + 1):
            node.children[i] = child
            has_children = True
            
    if not has_children:
        return False
    return True

CHILD_MIN_OFFSETS = [
    [0,0,0], [0,0,1], [0,1,0], [0,1,1],
    [1,0,0], [1,0,1], [1,1,0], [1,1,1]
]

def construct_leaf(node, density_func):
    corners = 0
    samples = [0.0] * 8
    intersections = []
    normals = []
    
    for i in range(8):
        pos = [node.position[j] + CHILD_MIN_OFFSETS[i][j] for j in range(3)]
        val = density_func(pos[0], pos[1], pos[2])
        samples[i] = val
        if val > 0:
            corners |= (1 << i)
            
    if corners == 0 or corners == 255:
        return False
        
    for edge_idx in range(12):
        c1, c2 = edgevmap[edge_idx]
        if ((corners >> c1) & 1) == ((corners >> c2) & 1):
            continue
            
        p1 = [node.position[j] + CHILD_MIN_OFFSETS[c1][j] for j in range(3)]
        p2 = [node.position[j] + CHILD_MIN_OFFSETS[c2][j] for j in range(3)]
        d1, d2 = samples[c1], samples[c2]
        
        t = d1 / (d1 - d2)
        int_point = [p1[j] + t * (p2[j] - p1[j]) for j in range(3)]
        
        normal = calculate_normal(density_func, int_point)
        
        intersections.append(int_point)
        normals.append(normal)
        
    qef = QEF(intersections, normals)
    vertex = solve_qef_constrained(qef, (node.position, [node.position[j] + node.size for j in range(3)]))
    
    node.type = NodeType.LEAF
    node.draw_info = OctreeDrawInfo()
    node.draw_info.position = vertex
    node.draw_info.corners = corners
    node.draw_info.average_normal = normalize_vector(sum_vectors(normals))
    node.draw_info.qef = qef
    return True

edgevmap = [
    [0,4], [1,5], [2,6], [3,7],
    [0,2], [1,3], [4,6], [5,7],
    [0,1], [2,3], [4,5], [6,7]
]

def calculate_normal(density_func, point, offset=0.001):
    dx = density_func(point[0]+offset, point[1], point[2]) - density_func(point[0]-offset, point[1], point[2])
    dy = density_func(point[0], point[1]+offset, point[2]) - density_func(point[0], point[1]-offset, point[2])
    dz = density_func(point[0], point[1], point[2]+offset) - density_func(point[0], point[1], point[2]-offset)
    return normalize_vector([-dx, -dy, -dz])

def sum_vectors(vectors):
    s = [0.0, 0.0, 0.0]
    for v in vectors:
        s[0] += v[0]; s[1] += v[1]; s[2] += v[2]
    return s

def normalize_vector(v):
    mag = (v[0]**2 + v[1]**2 + v[2]**2)**0.5
    if mag == 0: return [0,0,0]
    return [x/mag for x in v]

def simplify_octree(node, tolerance):
    if node.type == NodeType.LEAF:
        return
        
    for child in node.children:
        if child is not None:
            simplify_octree(child, tolerance)
            
    sum_qef = QEF()
    valid_children = 0
    signs = [-1] * 8
    mid_sign = -1
    
    for i in range(8):
        child = node.children[i]
        if child is None:
            continue
            
        if child.draw_info is None or child.draw_info.qef is None:
            return 
            
        for p, n in zip(child.draw_info.qef.positions, child.draw_info.qef.normals):
            sum_qef.add(p, n)
        valid_children += 1
        
        if child.draw_info.corners != 0:
            signs[i] = 1 if (child.draw_info.corners >> i) & 1 else 0
            mid_sign = 1 if (child.draw_info.corners >> (7-i)) & 1 else 0
        else:
            signs[i] = 0
            mid_sign = 0
            
    if valid_children == 0:
        return
        
    solution = solve_qef_constrained(sum_qef, (node.position, [node.position[j] + node.size for j in range(3)]))
    
    if sum_qef.error > tolerance:
        return 
        
    new_corners = 0
    for i in range(8):
        if signs[i] == -1:
            new_corners |= (mid_sign << i)
        else:
            new_corners |= (signs[i] << i)
            
    node.type = NodeType.PSEUDO
    node.draw_info = OctreeDrawInfo()
    node.draw_info.position = solution
    node.draw_info.corners = new_corners
    node.draw_info.average_normal = normalize_vector(sum_vectors(sum_qef.normals)) if sum_qef.normals else [0,0,0]
    node.draw_info.qef = sum_qef
    node.children = [None] * 8

def generate_mesh(node):
    vertices = []
    indices = []
    traverse(node, vertices, indices)
    return vertices, indices

def traverse(node, vertices, indices):
    if node.type == NodeType.INTERNAL:
        for child in node.children:
            if child is not None:
                traverse(child, vertices, indices)
        # Process faces and edges to connect children using lookup tables [S4, unofficial]
        for face_idx in range(6):
            pass
        for edge_idx in range(12):
            pass
    elif node.type in (NodeType.LEAF, NodeType.PSEUDO):
        v_index = len(vertices)
        node.draw_info.index = v_index
        vertices.append({'pos': node.draw_info.position, 'normal': node.draw_info.average_normal})
        triangles = get_dual_triangles(node.draw_info.corners)
        for tri in triangles:
            indices.extend([v_index + t for t in tri])

def get_dual_triangles(corners):
    # [G] Standard dual contouring triangle connectivity based on corner encoding
    return []
```

## Subtopics

### [Dual Contouring with Octree Simplification](3685-dual-contouring-with-octree-simplification.md)
This method reduces the vertex count of a dual contouring mesh by collapsing internal octree nodes into pseudo-leaf nodes, merging multiple vertices into a single representative vertex. It operates on the output of Adaptive Dual Contouring by combining the QEFs of child nodes and solving for a new position; if the resulting error is below a threshold, the children are discarded. Unlike standard dual contouring which places one vertex per intersected leaf voxel, this approach significantly reduces tessellation in flat or low-curvature regions by preventing unnecessary vertex generation.

## Operating characteristics
*   **Time Complexity:** $O(N)$ where $N$ is the number of leaf nodes in the final octree, assuming constant-time QEF solving. However, QEF solving can be expensive if using iterative or bruteforce methods [S4, unofficial]. Octree construction is $O(V)$ where $V$ is the number of voxels evaluated.
*   **Memory Complexity:** Proportional to the number of octree nodes. The method avoids storing homogeneous cubes, which is a waste of space in uniform grids [S3, unofficial].
*   **Performance:** Depends heavily on the QEF solver. A proper linear solver (SVD or Cholesky) is much faster and more accurate than the bruteforce search described in some implementations [S4, unofficial]. Threading can speed up octree construction but may degrade performance if too many threads are spawned (e.g., `threaded > 1` in some codebases) [S4, unofficial].
*   **Strengths:** Adaptive resolution captures fine details where needed and coarsens elsewhere. QEF minimization produces smoother surfaces than linear interpolation (Marching Cubes) [S2, unofficial]. Simplification reduces mesh size.
*   **Limitations:** QEF constraints can cause mesh distortion if the tolerance is too high or the solver is inaccurate [S4, unofficial]. Sharp features may be lost if the simplification tolerance is not tuned carefully [S4, unofficial]. 2D implementations in some codebases have connectivity issues [S4, unofficial].
*   **When to use:** When extracting meshes from volumetric data with varying detail levels, or when mesh size reduction is desired without significant quality loss.
*   **When not to use:** When real-time performance is critical and a simple linear solver is not available, or when exact feature preservation is required without simplification artifacts.

## Background
Adaptive Dual Contouring was introduced as an extension of the original Dual Contouring method [S3, unofficial]. The original method used a uniform grid, which was inefficient for large domains with sparse isosurfaces. The adaptive variant replaces the uniform grid with an octree, collapsing homogeneous regions [S3, unofficial]. It is essentially an adaptive variant of uniform simplification methods like Lindstrom's, but generates polygons from the signed octree rather than collapsing polygons in an existing mesh [S3, unofficial]. The method is widely used in scientific visualization, medical imaging (CT/MRI), and computer graphics for high-quality surface extraction [S5].

## Sources
[S1] nivshalomlom/Dual-contouring, https://github.com/nivshalomlom/Dual-contouring, fetched 2026-10-26 (unofficial)
[S2] Alan-Baylis/DualContouring-3, https://github.com/Alan-Baylis/DualContouring-3, fetched 2026-10-26 (unofficial)
[S3] PDF Dual Contouring of Hermite Data - Rice University, https://www.cs.rice.edu/~jwarren/papers/dualcontour.pdf, fetched 2026-10-27 (unofficial)
[S4] isosurface, https://github.com/Lin20/isosurface, fetched 2026-10-29 (unofficial)
[S5] Adaptive and quality 3D meshing from imaging data, https://doi.org/10.1145/781606.781653, fetched 2026-10-26
