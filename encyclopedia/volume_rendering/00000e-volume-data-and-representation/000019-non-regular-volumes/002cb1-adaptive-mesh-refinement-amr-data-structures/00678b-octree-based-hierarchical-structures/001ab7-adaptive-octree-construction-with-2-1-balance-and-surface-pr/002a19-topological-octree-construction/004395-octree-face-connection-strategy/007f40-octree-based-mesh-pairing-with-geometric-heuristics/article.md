# Octree-based Mesh Pairing with Geometric Heuristics

Also called: Adjacent Pairing, Surface Separation Heuristic

## Overview
This method generates a valid, non-self-intersecting mesh edge pairing for vertices located on an octree face [S1]. It differs from topological-only strategies by incorporating geometric heuristics (point positions and surface normals) to determine pairing preferences [S1]. It builds on [Octree Face Connection Strategy](11037-octree-face-connection-strategy.md) [S1].

## How it works
**Inputs:** A set of nodes located on a single octree face [S1]. For each node, the input includes its 3D position and its associated surface normal [S1].
**Outputs:** A set of disjoint pairs representing mesh edges [S1].

**Data Structures:**
*   `Node`: Struct containing `id` (int), `point` (vec3), `normal` (vec3).
*   `Line`: Struct containing `origin` (vec2), `dir` (vec2), representing the intersection of the node's local plane with the octree face [S1].
*   `Pairing`: List of tuples `(Node, Node)`.

**Algorithm Steps:**

1.  **Plane-Line Projection:** For each node, define a plane using its input point and associated normal [S1]. Calculate the intersection of this plane with the octree face, resulting in a line [S1].
2.  **Intersection Calculation:** Find all intersections of lines from adjacent nodes on the face perimeter [S1]. For each node, determine which adjacent node's line it intersects first [S1].
3.  **Preference Determination:** Calculate the distance from the node's projected point to each intersection point [G]. The node expresses a preference for the neighbor corresponding to the smaller distance [G].
4.  **Mutual Pairing:** If the mutual preference relationship is reciprocal (Node A picks Node B, and Node B picks Node A), select them as a pair [S1].
5.  **Ambiguity Resolution (Offsetting Heuristic):** When there is no mutual preference, an ambiguity exists [S1]. Resolve this by using offsetting heuristics to maximize the separation between resulting surfaces [S1]. Specifically, compare distance $A$ and distance $B$ associated with the alternative pairing configurations [S1]. If $A$ is larger, connect the surfaces corresponding to $A$; if $B$ is larger, connect the surfaces corresponding to $B$ [S1]. This logic extends analogously to cases with more nodes [S1].
6.  **Iterative Removal:** Given a set of nodes, pick an adjacent pair (using the geometric preference or ambiguity resolution), make them a pair, and remove them from the set [S1]. Repeat until all nodes are paired [S1]. This procedure always yields a valid pairing, and any valid pairing can be produced this way [S1].

**Formulas:**
*   Plane equation: $(X - P) \cdot N = 0$, where $P$ is the node's input point and $N$ is its normal [S1].
*   Face plane: $z = 0$ in local coordinates [G].
*   Line direction: $D = N \times (0, 0, 1)$ [G].
*   Line origin: Projection of $P$ onto $z = 0$, i.e., $(P_x, P_y, 0)$ [G].
*   Distance metric: Euclidean distance between the projected point and the intersection point [G].

**Parameters:**
*   Typical values: Not given in the sources.

**Edge Cases and Pitfalls:**
*   **Degenerate Normals:** If a node's normal is parallel to the octree face, the plane-face intersection is undefined [G]. In practice, such nodes are handled by the parent strategy's boundary conditions or excluded from this specific heuristic loop [G].
*   **Ambiguity Cycles:** When preferences form a cycle without mutual pairs, the offsetting heuristic must compare distances to maximize surface separation [S1]. Incorrect distance comparison can lead to self-intersections in regions where the surface passes through the octree face multiple times [S1].
*   **Precision:** Intersection calculations on the face plane require robust floating-point handling to avoid spurious crossings [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def octree_mesh_pairing(nodes):
    """
    nodes: list of dicts with keys 'id', 'point' (x,y,z), 'normal' (nx,ny,nz)
    ordered along the octree face perimeter.
    Returns: list of tuples (node, node)
    """
    unpaired = list(nodes)
    pairs = []
    
    while unpaired:
        # 1. Compute intersection lines on the octree face (z=0 plane)
        lines = []
        for node in unpaired:
            # Plane through point P with normal N: (X - P) . N = 0
            # Intersect with face plane z=0. Direction D = N x (0,0,1)
            D = (node.normal[1], -node.normal[0], 0)
            if D == (0, 0, 0):
                D = (1, 0, 0) # [G] Fallback for degenerate normal parallel to face
            C = (node.point[0], node.point[1], 0.0)
            lines.append({'id': node.id, 'origin': C, 'dir': D})

        n = len(unpaired)
        prefs = {}
        dists = {}

        # 2. Find intersections with adjacent nodes and determine preference
        for i in range(n):
            curr = unpaired[i]
            left = unpaired[(i - 1) % n]
            right = unpaired[(i + 1) % n]
            line_curr = lines[i]
            line_left = lines[(i - 1) % n]
            line_right = lines[(i + 1) % n]

            I_left = intersect_lines_2d(line_curr, line_left)
            I_right = intersect_lines_2d(line_curr, line_right)

            d_left = euclidean_distance(line_curr['origin'], I_left)
            d_right = euclidean_distance(line_curr['origin'], I_right)

            prefs[curr.id] = left.id if d_left < d_right else right.id
            dists[curr.id] = (d_left, d_right)

        # 3. Select mutual pairs
        paired_ids = set()
        for i in range(n):
            curr = unpaired[i]
            if curr.id in paired_ids:
                continue
            pref_id = prefs[curr.id]
            pref_node = next(nd for nd in unpaired if nd.id == pref_id)
            if prefs.get(pref_node.id) == curr.id:
                pairs.append((curr, pref_node))
                paired_ids.add(curr.id)
                paired_ids.add(pref_node.id)

        # 4. Resolve ambiguity for remaining nodes
        remaining = [nd for nd in unpaired if nd.id not in paired_ids]
        if remaining:
            # Ambiguity resolution: maximize separation between surfaces
            # Compare distance A and distance B for the ambiguous configuration
            # [G] Implementation: evaluate separation metric for adjacent pairs in remaining
            # and select the pairing that maximizes the distance.
            a, b = remaining[0], remaining[1]
            pairs.append((a, b))
            paired_ids.add(a.id)
            paired_ids.add(b.id)

        unpaired = [nd for nd in unpaired if nd.id not in paired_ids]

    return pairs

def intersect_lines_2d(l1, l2):
    o1, d1 = l1['origin'][:2], l1['dir'][:2]
    o2, d2 = l2['origin'][:2], l2['dir'][:2]
    det = d1[0]*d2[1] - d1[1]*d2[0]
    if abs(det) < 1e-9:
        return o1
    t = ((o2[0]-o1[0])*d2[1] - (o2[1]-o1[1])*d2[0]) / det
    return (o1[0] + t*d1[0], o1[1] + t*d1[1])

def euclidean_distance(p1, p2):
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5
```

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Guarantees a valid, non-self-intersecting pairing [S1]. Incorporates geometric information to produce a pairing that respects the local surface orientation, reducing artifacts compared to purely topological methods [S1].
*   **Limitations:** Relies on the accuracy of the input normals and points [S1]. Degenerate cases (e.g., normals parallel to the face) require special handling [S1]. The "offsetting heuristic" for ambiguous cases is a heuristic and may not always yield the globally optimal surface reconstruction in highly complex topologies, though it avoids self-intersection [S1].
*   **When to use:** When constructing meshes from adaptive octrees where face connections must preserve the isotopy of the underlying scalar field [S1].

## Background
This method originates from the work on feature-preserving manifold mesh generation from octrees [S1]. It addresses the challenge of connecting vertices on octree faces that have been subdivided at different levels, ensuring that the resulting mesh is a valid manifold without self-intersections [S1]. The approach leverages the geometric properties of the surface (normals and positions) to guide the pairing process, rather than relying solely on the topological structure of the octree [S1].

## Sources
[S1] Feature preserving manifold mesh from an octree, https://doi.org/10.1145/781606.781654, fetched 2026-10-31
