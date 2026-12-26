# Dual Contouring with Octree Simplification

Also called: Dual Contouring (Octree-based), Octree DC, Simplified Octree Dual Contouring, Octree Simplification via QEF Merging, Octree Simplification for Dual Contouring, Octree simplification using Quadratic Error Functions (QEFs), QEF-based octree simplification

## Overview
This method reduces the vertex count of a dual contouring mesh by collapsing internal octree nodes into pseudo-leaf nodes, thereby merging multiple vertices into a single representative vertex [S1][S2][S3, unofficial][S4, unofficial][S6, unofficial]. It operates on the output of [Adaptive Dual Contouring](3664-adaptive-dual-contouring.md) by combining the Quadratic Error Functions (QEFs) of child nodes and solving for a new position; if the resulting error is below a threshold, the children are discarded [S1][S2][S3, unofficial][S4, unofficial][S6, unofficial]. Unlike standard dual contouring which places one vertex per intersected leaf voxel, this approach significantly reduces tessellation in flat or low-curvature regions by preventing unnecessary vertex generation [S2][S4, unofficial].

## How it works
**Inputs:** An adaptive octree where leaf nodes contain QEF data (intersection points and normals) [S1].
**Outputs:** A simplified octree where internal nodes may be replaced by pseudo-leaf nodes, and a mesh generated from the remaining leaf/pseudo-leaf nodes [S3, unofficial][S4, unofficial][S6, unofficial].

### Data Structures

**QEF Representation**
To optimize storage and computation, the QEF is stored as 10 floats representing the expanded form $E[x] = x^T A^T A x - 2x^T A^T b + b^T b$ [S1]:
*   `ata[6]`: Symmetric upper triangular entries of $A^T A$ (3x3 matrix).
*   `atb[3]`: Entries of the vector $A^T b$.
*   `btb`: Scalar value $b^T b$.

**OctreeNode**
*   `type`: Enum (`Node_Internal`, `Node_Leaf`, `Node_Psuedo`, `Node_None`) [S4, unofficial].
*   `min`: Vector3, world-space minimum corner of the cell [S4, unofficial].
*   `size`: int, side length of the cell [S4, unofficial].
*   `children`: Array of 8 `OctreeNode` pointers [S4, unofficial].
*   `drawInfo`: Pointer to `OctreeDrawInfo` [S4, unofficial].

**OctreeDrawInfo** (attached to Leaf and Pseudo-Leaf nodes) [S4, unofficial]:
*   `index`: int, vertex buffer index [S4, unofficial].
*   `corners`: int, 8-bit bitmask of material signs (0=AIR, 1=SOLID) for the 8 corners [S4, unofficial].
*   `position`: Vector3, the vertex position [S4, unofficial].
*   `averageNormal`: Vector3, normalized average surface normal [S4, unofficial].
*   `qef`: QEF data (10 floats) [S4, unofficial].

**Lookup Tables**
*   `CHILD_MIN_OFFSETS[8]`: Vector3 offsets for children relative to parent min. Indices 0-7 correspond to binary coordinates (0,0,0) to (1,1,1) [S3, unofficial][S4, unofficial][S7, unofficial].
*   `edgevmap[12][2]`: Maps edge index (0-11) to the two corner indices it connects [S3, unofficial][S4, unofficial][S7, unofficial].
    *   X-axis (0-3): {0,4}, {1,5}, {2,6}, {3,7} [S3, unofficial][S4, unofficial][S7, unofficial]
    *   Y-axis (4-7): {0,2}, {1,3}, {4,6}, {5,7} [S3, unofficial][S4, unofficial][S7, unofficial]
    *   Z-axis (8-11): {0,1}, {2,3}, {4,5}, {6,7} [S3, unofficial][S4, unofficial][S7, unofficial]

### Algorithm Steps

1.  **Leaf QEF Construction**: For each leaf node (size 1), iterate the 12 edges [S4, unofficial][S7, unofficial]. For each edge, check if the material signs of the two endpoints differ [S4, unofficial][S7, unofficial]. If so, compute the zero-crossing position $p$ and surface normal $n$ [S7, unofficial]. Add the constraint $(p, n)$ to the leaf's QEF [S4, unofficial][S7, unofficial].
2.  **Leaf QEF Solve**: Solve the leaf's QEF to find the vertex position [S7, unofficial]. If the position is outside the cell bounds, fallback to the QEF mass point (centroid) [S4, unofficial][S7, unofficial]. Store the position, normalized average normal, and QEF data in `drawInfo` [S4, unofficial][S7, unofficial]. Set node type to `Node_Leaf` [S4, unofficial][S7, unofficial].
3.  **Recursive Simplification**: Call `SimplifyOctree` on the root node with a `threshold` [S3, unofficial][S4, unofficial][S7, unofficial].
    *   If the node is not `Node_Internal`, return it [S3, unofficial][S7, unofficial].
    *   Recursively call `SimplifyOctree` on all 8 children [S3, unofficial][S4, unofficial].
    *   Check collapsibility: If any child is `Node_Internal`, the parent cannot be collapsed; return the node unchanged [S3, unofficial][S7, unofficial].
    *   Aggregate QEFs: Initialize a `QefSolver` [S3, unofficial][S4, unofficial][S7, unofficial]. For each non-null child that is `Node_Leaf` or `Node_Psuedo`, add its QEF data to the solver [S3, unofficial][S4, unofficial][S7, unofficial].
    *   Aggregate Normals: Sum the `averageNormal` of all valid children and normalize the result [S3, unofficial][S4, unofficial][S7, unofficial].
    *   Solve Combined QEF: Solve the aggregated QEF to get a candidate position and error [S3, unofficial][S4, unofficial].
    *   Boundary Check: If the solved position is outside the current node's bounding box, replace it with the QEF mass point [S3, unofficial][S4, unofficial].
    *   Threshold Check: If the QEF error exceeds the `threshold`, return the node unchanged (do not collapse) [S2][S4, unofficial][S7, unofficial].
    *   Collapse: Create a new `OctreeDrawInfo` [S3, unofficial][S4, unofficial][S7, unofficial]. Set `position` to the solved position [S3, unofficial][S4, unofficial][S7, unofficial]. Set `corners` by copying from valid children; if a child is missing (null), use the "midsign" from the first valid child's corner bit 7-i [S3, unofficial][S7, unofficial]. Set `averageNormal` to the aggregated normal [S3, unofficial][S4, unofficial][S7, unofficial]. Set `qef` to the combined QEF [S3, unofficial][S4, unofficial][S7, unofficial]. Destroy all children [S3, unofficial][S4, unofficial][S7, unofficial]. Set node type to `Node_Psuedo` [S3, unofficial][S4, unofficial][S7, unofficial].
4.  **Mesh Generation**: Traverse the simplified octree [S8, unofficial]. For each `Node_Leaf` or `Node_Psuedo`, add a vertex to the buffer with position and normal [S7, unofficial]. Traverse faces and edges to generate indices based on sign changes and node sizes [S4, unofficial][S7, unofficial].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
class Vector3:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z
    def __add__(self, o): return Vector3(self.x+o.x, self.y+o.y, self.z+o.z)
    def __sub__(self, o): return Vector3(self.x-o.x, self.y-o.y, self.z-o.z)
    def __mul__(self, s): return Vector3(self.x*s, self.y*s, self.z*s)
    def length(self): return (self.x**2 + self.y**2 + self.z**2)**0.5
    def normalize(self):
        l = self.length()
        return Vector3(self.x/l, self.y/l, self.z/l) if l > 1e-9 else Vector3(0,1,0)

class QefSolver:
    def __init__(self):
        self.ata = [0.0]*6
        self.atb = [0.0]*3
        self.btb = 0.0
        self.mass_point = Vector3(0,0,0)
        self.point_count = 0
    def add(self, p, n):
        pn = n.x*p.x + n.y*p.y + n.z*p.z
        self.ata[0] += n.x*n.x; self.ata[1] += n.x*n.y; self.ata[2] += n.x*n.z
        self.ata[3] += n.y*n.y; self.ata[4] += n.y*n.z; self.ata[5] += n.z*n.z
        self.atb[0] += n.x*pn; self.atb[1] += n.y*pn; self.atb[2] += n.z*pn
        self.btb += pn*pn
        self.mass_point += p
        self.point_count += 1
    def add_qef(self, other):
        for i in range(6): self.ata[i] += other.ata[i]
        for i in range(3): self.atb[i] += other.atb[i]
        self.btb += other.btb
        self.mass_point += other.mass_point
        self.point_count += other.point_count
    def solve(self, threshold, sweeps):
        # Solves A^T A x = A^T b via Gaussian elimination for 3x3 symmetric system
        a, b, c = self.ata[0], self.ata[1], self.ata[2]
        d, e, f = self.ata[3], self.ata[4], self.ata[5]
        rhs = list(self.atb) # Copy to avoid modifying original
        # Forward elimination
        if abs(a) < 1e-12: a = 1e-12
        f1, f2, f3 = b/a, c/a, rhs[0]/a
        d -= f1*b; e -= f1*c; rhs[1] -= f1*rhs[0]
        if abs(e) < 1e-12: e = 1e-12
        g = f2/e; rhs[2] -= g*rhs[1]
        # Back substitution
        x2 = rhs[2]/e; x1 = (rhs[1] - e*x2)/a; x0 = (rhs[0] - c*x2 - b*x1)/a
        pos = Vector3(x0, x1, x2)
        # Compute residual E[x] = x^T A^T A x - 2x^T A^T b + b^T b
        err = (a*x0*x0 + 2*b*x0*x1 + 2*c*x0*x2 + d*x1*x1 + 2*e*x1*x2 + f*x2*x2) - 2*(self.atb[0]*x0 + self.atb[1]*x1 + self.atb[2]*x2) + self.btb
        return pos, max(0.0, err)
    def get_mass_point(self):
        if self.point_count > 0:
            return Vector3(self.mass_point.x/self.point_count, self.mass_point.y/self.point_count, self.mass_point.z/self.point_count)
        return Vector3(0,0,0)
    def get_data(self):
        return (self.ata, self.atb, self.btb)

class NodeType:
    Internal = 0; Leaf = 1; Pseudo = 2; None = 3

class OctreeDrawInfo:
    def __init__(self):
        self.index = -1; self.corners = 0; self.position = Vector3()
        self.average_normal = Vector3(); self.qef = None

class OctreeNode:
    def __init__(self, min_pos, size, ntype):
        self.min = min_pos; self.size = size; self.type = ntype
        self.children = [None]*8; self.draw_info = None

def simplify_octree(node, threshold, qef_error_thresh=1e-6, qef_sweeps=4):
    if node is None: return None
    if node.type != NodeType.Internal: return node
    for i in range(8): node.children[i] = simplify_octree(node.children[i], threshold, qef_error_thresh, qef_sweeps)
    is_collapsible = True
    for i in range(8):
        if node.children[i] is not None and node.children[i].type == NodeType.Internal:
            is_collapsible = False; break
    if not is_collapsible: return node
    qef_solver = QefSolver(); aggregated_normal = Vector3(0,0,0); signs = [-1]*8; midsign = 0; first_valid = True
    for i in range(8):
        child = node.children[i]
        if child is None: continue
        qef_solver.add_qef(child.draw_info.qef)
        if child.type in (NodeType.Leaf, NodeType.Pseudo): aggregated_normal += child.draw_info.average_normal
        if first_valid: midsign = (child.draw_info.corners >> (7 - i)) & 1; first_valid = False
        signs[i] = (child.draw_info.corners >> i) & 1
    qef_position, qef_error = qef_solver.solve(qef_error_thresh, qef_sweeps)
    if qef_position.x < node.min.x or qef_position.x > node.min.x + node.size or \
       qef_position.y < node.min.y or qef_position.y > node.min.y + node.size or \
       qef_position.z < node.min.z or qef_position.z > node.min.z + node.size:
        qef_position = qef_solver.get_mass_point()
    if qef_error > threshold: return node
    new_draw_info = OctreeDrawInfo(); new_draw_info.position = qef_position; new_draw_info.qef = qef_solver.get_data()
    for i in range(8):
        corner_sign = midsign if signs[i] == -1 else signs[i]
        new_draw_info.corners |= (corner_sign << i)
    new_draw_info.average_normal = aggregated_normal.normalize()
    node.draw_info = new_draw_info; node.type = NodeType.Pseudo
    for i in range(8): node.children[i] = None
    return node
```

### Parameters
*   `threshold`: Float. The QEF residual error threshold. Nodes with error below this are collapsed [S1][S6, unofficial]. Lower values preserve detail; higher values simplify more [S6, unofficial].
*   `QEF_ERROR`: Float. Convergence threshold for the QEF solver [S4, unofficial]. Typical value: $10^{-6}$ [S3, unofficial][S4, unofficial].
*   `QEF_SWEEPS`: Int. Number of sweeps for the QEF solver (e.g., Gauss-Seidel or Jacobi) [S4, unofficial]. Typical value: 4 [S3, unofficial][S4, unofficial].
*   `H`: Float. Step size for finite difference normal calculation [S4, unofficial]. Value: 0.001 [S4, unofficial].
*   `steps`: Int. Number of iterations for zero crossing approximation [S4, unofficial]. Value: 8 [S4, unofficial].

### Edge Cases and Pitfalls
*   **Boundary Violation**: The solved QEF position may fall outside the current octree cell's bounding box. The implementation must fallback to the QEF mass point (centroid of constraints) [S4, unofficial].
*   **Internal Children**: If any child of an internal node is still `Node_Internal` (not yet simplified), the parent cannot be collapsed [S3, unofficial][S7, unofficial].
*   **Missing Children**: If a child is null (empty space), its corner signs are unknown. The simplification logic uses a "midsign" derived from valid children to fill these gaps [S3, unofficial][S7, unofficial].
*   **Zero Intersections**: If a leaf cell has no edge intersections, the minimizer defaults to the cell center to prevent degenerate geometry [S5, unofficial].

## Subtopics

### [Simplification with Topology Safety](23330-simplification-with-topology-safety.md)
Guarantees topological connectivity by introducing explicit safety tests based on sign/index configurations before allowing a collapse, preventing distinct parts of the contour from merging.

## Operating characteristics
*   **Time Complexity**: The simplification is a bottom-up traversal [S2][S8, unofficial]. Merging QEFs via Givens rotations (for stability) takes approximately 150 arithmetic operations, which is slower than simple float addition but provides improved stability [S8, unofficial].
*   **Memory Complexity**: Storing the QEF as 10 floats (symmetric matrix and vectors) is more compact than storing full matrices A and b [S1].
*   **Performance**: On a $256^3$ unit grid temple model with error 0.014, the QR representation (used for stable merging) produced 36K polygons compared to 78K with the standard representation [S8, unofficial].
*   **Strengths**: Significantly reduces vertex count by preventing unnecessary tessellation in flat regions [S2]. Preserves sharp features via QEF optimization [S4, unofficial].
*   **Limitations**: The simplification process is costly [S2]. Standard dual contouring can produce self-intersecting triangles; this method relies on the underlying manifold construction (e.g., HashMap deduplication) to ensure manifold output [S5, unofficial].

## Background
Dual Contouring was introduced by Tao Ju et al. [S8, unofficial][S1]. The octree simplification using QEFs is a geometry simplification scheme introduced as part of the standard dual contouring algorithm [S1]. It differs from Lindstrom's method by generating polygons from the signed octree rather than collapsing polygons in an existing mesh [S8, unofficial]. It is implemented in repositories such as Tao Ju's `tao-ju-dual-contouring` [S5, unofficial] and used for high-quality surface reconstruction from signed distance fields [S5, unofficial].

## Sources
[S1] Evaluation of Manifold Dual Contouring Algorithms Based on K-d Tree and Octree Data Structures, https://doi.org/10.31449/inf.v48i3.5420, fetched 2026-10-26
[S2] Volumetric Terrain Rendering with WebGL, https://doi.org/10.2352/issn.2470-1173.2018.06.mobmu-136, fetched 2026-10-26
[S3] nickgildea/DualContouringSample, https://github.com/nickgildea/DualContouringSample, fetched 2026-10-26 (unofficial)
[S4] tuckbone/DualContouringCSharp, https://github.com/tuckbone/DualContouringCSharp, fetched 2026-10-26 (unofficial)
[S5] jbayardo/tao-ju-dual-contouring, https://github.com/jbayardo/tao-ju-dual-contouring, fetched 2026-10-26 (unofficial)
[S6] ChessQian/DualContouring, https://github.com/ChessQian/DualContouring, fetched 2026-10-26 (unofficial)
[S7] proton2/Manifold-dual-contouring-Java, https://github.com/proton2/Manifold-dual-contouring-Java, fetched 2026-10-26 (unofficial)
[S8] Dual Contouring, https://web.archive.org/web/20060906091758id_/http://www.cs.wustl.edu/%7Etaoju/research/dualContour.pdf, fetched 2026-10-29 (unofficial)
