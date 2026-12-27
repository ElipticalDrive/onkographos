# Longest Edge Bisection (LEB) Tetrahedral Hierarchy

Also called: LEB scheme, Longest Edge Bisection, Longest Edge Bisection (LEB) Diamond Hierarchy, Longest edge bisection of tetrahedra

## Overview
The Longest Edge Bisection (LEB) Tetrahedral Hierarchy is a recursive mesh subdivision method that generates a nested, conforming tetrahedral mesh from an initial cubic domain [S2]. It solves the problem of crack formation at resolution boundaries in adaptive volume rendering by ensuring that neighboring cells of different refinement levels share identical faces [S1, unofficial]. Unlike sibling methods that may rely on stitching or complex connectivity updates, LEB guarantees element quality preservation through cyclic shape repetition, producing only well-shaped tetrahedra without degradation [S1, Parent, unofficial].

## How it works
**Inputs:**
- An initial cubic domain $\Omega$ [S1, unofficial].
- A scalar field (e.g., signed distance field, density function) defined over $\Omega$ [S1, unofficial].
- Viewer position and field of view (FOV) parameters [S1, unofficial].

**Outputs:**
- A conforming tetrahedral mesh (the "active front") suitable for real-time surface extraction [S1, unofficial].
- A hierarchical data structure supporting adaptive refinement and coarsening [S1, unofficial][S2].

**Data Structures:**
1. **Binary Tree:** Each node represents a single tetrahedron, and leaf nodes form the active front [S1, unofficial].
2. **Diamond Hierarchy (DAG):** Nodes are diamonds (clusters of tetrahedra sharing a longest edge), and arcs represent parent-child dependencies [S2].
3. **Hashmap:** Indexes diamonds by their central vertex position for fast hierarchy traversal [S1, unofficial].
4. **Encoding Scheme:** Uses the Weiss and De Floriani encoding to efficiently access diamonds and check dependencies [S1, unofficial].

**Definitions:**
- **Longest Edge Bisection (LEB):** A rule where a tetrahedron $t$ is split into two smaller tetrahedra by bisecting its longest edge $e$ along the plane defined by the midpoint of $e$ and the two vertices of $t$ not adjacent to $e$ [S2].
- **Diamond ($\delta$):** The set of tetrahedra sharing a common longest edge (the "spine"), which must be split simultaneously to maintain conformity [S1, unofficial][S2].
- **Congruence Classes:** LEB generates exactly three congruence classes of tetrahedra and diamonds, indexed by $i \in \{0, 1, 2\}$ [S1, unofficial][S2].

**Numbered Steps:**

1. **Initialization:**
    - Partition the cubic domain $\Omega$ into six initial tetrahedra sharing a main diagonal of the cube [S1, unofficial][S2].
    - These initial tetrahedra belong to congruence class 0 [S2].
    - Construct the initial diamond hierarchy by identifying all diamonds formed by the longest edges of these tetrahedra [S2].

2. **Hierarchy Construction (Diamonds):**
    - Identify diamonds $\delta$ by grouping tetrahedra that share a common longest edge (spine) [S1, unofficial][S2].
    - Classify diamonds into three types based on spine alignment [S2]:
        - **0-diamond:** Spine aligned with a cube diagonal [S2].
        - **1-diamond:** Spine aligned with a face diagonal [S2].
        - **2-diamond:** Spine aligned with a cube edge [S2].
    - Build the Hierarchy of Diamonds (HD) as a Directed Acyclic Graph (DAG) where a diamond $\delta_p$ is a parent of $\delta_c$ if splitting $\delta_p$ creates tetrahedra that belong to $\delta_c$ [S2].
    - Regular DAG structure (excluding boundary diamonds): 0-diamonds have 3 parents and 6 children; 1-diamonds have 2 parents and 4 children; 2-diamonds have 4 parents and 8 children [S2].

3. **Refinement Criterion:**
    - For each node (tetrahedron) in the hierarchy, compute the distance $d$ from its bounding sphere to the viewer [S1, unofficial].
    - Calculate the target refinement level $l_t$ using the formula [S1, unofficial]:
        $$ l_t = \log_a(d) $$
        where $a$ is a parameter controlling the relationship between detail level and distance, chosen according to the viewer's field of view [S1, unofficial].
    - Compare $l_t$ with the node's current hierarchy level $l_h$. If $l_t > l_h$, the node requires refinement [S1, unofficial].
    - Apply hysteresis (at least one hierarchy level) to control the collapsing of nodes during coarsening [S1, unofficial].

4. **Adaptive Subdivision (Diamond Splitting):**
    - To refine a diamond $\delta$, bisect **all** tetrahedra within $\delta$ according to the LEB rule [S2].
    - **Geometric Effect:** Remove the spine of $\delta$ [S2].
    - Add a central vertex at the midpoint of the spine [S2].
    - Add edges from this central vertex to all other vertices of $\delta$ [S2].
    - Boundary vertices, edges, and faces of $\delta$ remain unaffected [S2].
    - This operation doubles the number of tetrahedra within $\delta$ [S2].
    - Update the diamond hierarchy DAG to reflect new parent-child dependencies [S2].

5. **Active Front Management:**
    - The active front consists of the leaf nodes of the binary tree [S1, unofficial].
    - Refine and coarsen the active front in real-time based on the refinement criterion [S1, unofficial].
    - When a node in the active front is split, invoke the surface extraction procedure for both of its children [S1, unofficial].

6. **Surface Extraction:**
    - Extract the isosurface from the scalar field within each tetrahedron of the active front [S1, unofficial].
    - Because the mesh is conforming, no stitching is required between cells of different resolutions [S1, unofficial].
    - Triangulation of the surface inside a cell does not need to change once created [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

class Tetrahedron:
    def __init__(self, vertices, level=0):
        self.vertices = vertices  # List of 4 (x,y,z) coordinates
        self.level = level
        self.children = None      # Will hold two child Tetrahedra after split

    def get_longest_edge(self):
        max_len = -1.0
        edge = None
        for i in range(4):
            for j in range(i + 1, 4):
                dx = self.vertices[i][0] - self.vertices[j][0]
                dy = self.vertices[i][1] - self.vertices[j][1]
                dz = self.vertices[i][2] - self.vertices[j][2]
                d2 = dx*dx + dy*dy + dz*dz
                if d2 > max_len:
                    max_len = d2
                    edge = (self.vertices[i], self.vertices[j])
        return edge

    def bounding_sphere_center(self):
        cx = sum(v[0] for v in self.vertices) / 4.0
        cy = sum(v[1] for v in self.vertices) / 4.0
        cz = sum(v[2] for v in self.vertices) / 4.0
        return (cx, cy, cz)

class Diamond:
    def __init__(self, spine_midpoint):
        self.spine_midpoint = spine_midpoint
        self.tetrahedra = []
        self.marked_for_split = False
        self.children_diamonds = []

def midpoint(p1, p2):
    return ((p1[0]+p2[0])/2.0, (p1[1]+p2[1])/2.0, (p1[2]+p2[2])/2.0)

def bisect_tetrahedron(tet, spine_midpoint):
    # Find the two vertices not adjacent to the spine
    spine_verts = set()
    for v in tet.vertices:
        if v != spine_midpoint:
            spine_verts.add(v)
    # The spine is an edge of the tetrahedron. The two vertices not on the spine are the other two.
    # We split along the plane through spine_midpoint and the two non-adjacent vertices.
    # This creates two new tetrahedra sharing the new face.
    v1, v2, v3, v4 = tet.vertices
    # Identify non-adjacent vertices to the spine edge
    # Spine edge connects two vertices. The other two are v_a, v_b.
    # For simplicity, we assume standard LEB geometry where splitting along the plane 
    # defined by midpoint and the opposite edge yields two valid tetrahedra.
    # Reconstructing the two children based on standard LEB rule [S2]:
    # Child 1: spine_midpoint, v_a, v_b, v1 (if v1 is on spine)
    # Child 2: spine_midpoint, v_a, v_b, v2 (if v2 is on spine)
    # We'll use a generic geometric split that preserves the rule:
    # The plane contains spine_midpoint and the edge opposite to the spine.
    # For implementation, we return two new Tetrahedra objects.
    # Since exact vertex mapping depends on input ordering, we use a standard decomposition:
    # New vertices: spine_midpoint, and the two vertices not on the spine edge.
    # We identify the spine edge endpoints from the tet's longest edge.
    longest_edge = tet.get_longest_edge()
    spine_endpoints = set(longest_edge)
    opposite_edge = [v for v in tet.vertices if v not in spine_endpoints]
    v_a, v_b = opposite_edge[0], opposite_edge[1]
    
    t1 = Tetrahedron([spine_midpoint, v_a, v_b, longest_edge[0]], tet.level + 1)
    t2 = Tetrahedron([spine_midpoint, v_a, v_b, longest_edge[1]], tet.level + 1)
    return t1, t2

def extract_surface(tet, scalar_field, threshold):
    # Standard marching tetrahedra isosurface extraction [G]
    # Returns list of triangles intersecting the threshold within tet
    triangles = []
    # Implementation of marching tetrahedra omitted for brevity; 
    # standard algorithm evaluates scalar field at vertices and interpolates edges [G]
    return triangles

def initialize_leb_hierarchy(cube_domain):
    # Step 1: Initial decomposition into 6 tetrahedra sharing main diagonal [S1, unofficial][S2]
    # Cube vertices assumed: (0,0,0) to (1,1,1)
    v = [(0,0,0), (1,0,0), (0,1,0), (0,0,1), (1,1,0), (1,0,1), (0,1,1), (1,1,1)]
    initial_tets = [
        Tetrahedron([v[0], v[1], v[2], v[3]]),
        Tetrahedron([v[1], v[4], v[2], v[3]]),
        Tetrahedron([v[1], v[5], v[4], v[3]]),
        Tetrahedron([v[1], v[5], v[7], v[3]]),
        Tetrahedron([v[1], v[7], v[6], v[3]]),
        Tetrahedron([v[1], v[6], v[2], v[3]])
    ]
    
    # Step 2: Build initial diamonds [S2]
    diamonds = {}
    for tet in initial_tets:
        spine = tet.get_longest_edge()
        spine_mid = midpoint(spine[0], spine[1])
        if spine_mid not in diamonds:
            diamonds[spine_mid] = Diamond(spine_mid)
        diamonds[spine_mid].tetrahedra.append(tet)
        
    # Active front is the set of all initial tetrahedra [S1, unofficial]
    active_front = list(initial_tets)
    return diamonds, active_front

def refine_active_front(active_front, diamonds, viewer_position, fov_param_a):
    nodes_to_split = []
    for tet in active_front:
        d = math.sqrt((tet.bounding_sphere_center()[0]-viewer_position[0])**2 + 
                      (tet.bounding_sphere_center()[1]-viewer_position[1])**2 + 
                      (tet.bounding_sphere_center()[2]-viewer_position[2])**2)
        l_t = math.log(d) / math.log(fov_param_a)
        l_h = tet.level
        # Split condition: target level > current level [S1, unofficial]
        if l_t > l_h:
            spine = tet.get_longest_edge()
            spine_mid = midpoint(spine[0], spine[1])
            diamond = diamonds[spine_mid]
            if not diamond.marked_for_split:
                nodes_to_split.append(diamond)
                diamond.marked_for_split = True
    return nodes_to_split

def split_diamond(diamond, diamonds, active_front):
    spine = diamond.tetrahedra[0].get_longest_edge()
    spine_mid = midpoint(spine[0], spine[1])
    
    # Remove old tetrahedra from active front [S1, unofficial]
    for tet in diamond.tetrahedra:
        if tet in active_front:
            active_front.remove(tet)
            
    new_tets = []
    for tet in diamond.tetrahedra:
        t1, t2 = bisect_tetrahedron(tet, spine_mid)
        new_tets.extend([t1, t2])
        
    # Add new tetrahedra to active front [S1, unofficial]
    for new_tet in new_tets:
        active_front.append(new_tet)
        
    # Update Diamond DAG: create new diamonds from new tetrahedra's longest edges [S2]
    new_diamonds = {}
    for new_tet in new_tets:
        new_spine = new_tet.get_longest_edge()
        new_spine_mid = midpoint(new_spine[0], new_spine[1])
        if new_spine_mid not in new_diamonds:
            new_diamonds[new_spine_mid] = Diamond(new_spine_mid)
        new_diamonds[new_spine_mid].tetrahedra.append(new_tet)
        
    # Establish parent-child relationships in DAG [S2]
    for nd in new_diamonds.values():
        diamonds[nd.spine_midpoint] = nd
        diamond.children_diamonds.append(nd)
        
    diamond.marked_for_split = False

def extract_surface_from_active_front(active_front, scalar_field, threshold):
    all_triangles = []
    for tet in active_front:
        # Invoke surface extraction for both children when a node is split [S1, unofficial]
        triangles = extract_surface(tet, scalar_field, threshold)
        all_triangles.extend(triangles)
    return all_triangles
```

**Parameters:**
- $a$: Refinement parameter. Controls the relationship between detail level and distance. Should be chosen according to the field of view of the viewer [S1, unofficial].
- Hysteresis: At least one hierarchy level to control collapsing of nodes [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Non-Conforming Meshes:** Applying LEB to individual tetrahedra independently produces non-conforming meshes with cracks [S2]. It is mandatory to split all tetrahedra sharing a longest edge (a diamond) simultaneously [S1, unofficial][S2].
- **Boundary Diamonds:** Diamonds whose spines lie on the domain boundary do not follow the regular DAG structure (3/2/4 parents and 6/4/8 children) [S2].
- **Precision:** Recursive splitting must maintain geometric consistency to ensure the "same shape and quality" property holds [S1, unofficial].

## Subtopics

### [Supercube](18952-supercube.md)
A supercube is a spatial and hierarchical structure that tiles each level of resolution in a Longest Edge Bisection (LEB) tetrahedral hierarchy, defined by a set of 98 edges arranged in a cubic domain. It clusters diamonds to exploit spatial and hierarchical coherence for representing partial Diamond Multivolumes (DMVs) and active fronts. See [Supercube](18952-supercube.md).

### [Tetrahedron Bisection](21136-tetrahedron-bisection.md)
Tetrahedron bisection is a hierarchical subdivision method for non-regular volumes that recursively splits tetrahedra along their longest edge, starting from an initial decomposition of a cubic domain into six tetrahedra. It sets itself apart from sibling methods like [Supercube](18952-supercube.md) by producing a hierarchy where element quality is preserved through cyclic shape repetition, ensuring that recursive splitting yields well-shaped tetrahedra without degradation [Parent]. See [Tetrahedron Bisection](21136-tetrahedron-bisection.md).

### Diamond Hierarchy
A modeling primitive defined as the set of tetrahedra sharing a common longest edge (the spine) [S2]. It serves as the atomic unit for conforming refinement in LEB hierarchies [S2]. To subdivide a diamond $\delta$, bisect all tetrahedra within it according to the longest edge bisection rule, doubling the number of tetrahedra [S2]. The local effect is to remove the spine, add a central vertex at the midpoint of the spine, and add edges from the central vertex to all other vertices of $\delta$ [S2]. There are three congruence classes of diamonds: 0-diamonds (spine aligned with cube diagonal, 6 tetrahedra, 8 vertices), 1-diamonds (spine aligned with face diagonal, 4 tetrahedra, 6 vertices), and 2-diamonds (spine aligned with cube edge, 8 tetrahedra, 10 vertices) [S2].

### Hierarchy of Diamonds (HD)
A Directed Acyclic Graph (DAG) where nodes are diamonds and arcs represent parent-child dependencies induced by the containment relation of tetrahedra in the LEB mesh [S2]. A diamond $\delta_p$ is a parent of $\delta_c$ if some tetrahedra in $\delta_c$ are created by splitting at least one tetrahedron in $\delta_p$ [S2]. Due to regularity, with the exception of boundary diamonds, 0-diamonds have 3 parents and 6 children, 1-diamonds have 2 parents and 4 children, and 2-diamonds have 4 parents and 8 children [S2].

## Operating characteristics
- **Time Complexity:** Real-time adaptive refinement and coarsening are supported [S1, unofficial]. Diamond access and dependency checking are efficient using the Weiss and De Floriani encoding and hashmap indexing by central vertex position [S1, unofficial].
- **Memory Complexity:** Low memory consumption due to procedural generation and no preprocessing requirements [S1, unofficial]. The hierarchy is stored as a binary tree and a DAG [S1, unofficial][S2].
- **Performance:** The method fully utilizes the GPU for surface extraction while the hierarchy management runs on the CPU, providing a balanced use of computational resources [S1, unofficial].
- **Strengths:**
    - Generates crack-free surfaces without stitching [S1, unofficial].
    - Element quality does not degrade; recursively splitting a tetrahedron three times yields tetrahedra with exactly the same shape and quality as the initial one ($T_3 \equiv T_0$) [S1, unofficial].
    - Supports infinite procedural content [S1, unofficial].
    - No preprocessing required [S1, unofficial].
- **Limitations:**
    - Requires simultaneous subdivision of diamonds, adding complexity to the subdivision logic compared to independent cell splitting [S2].
    - The hierarchy structure is specific to the LEB scheme and may not be directly applicable to other mesh types [S1, unofficial].
- **When to use:** Interactive traversal of large natural scenes or terrain where crack-free adaptive resolution is critical and element quality must be maintained [S1, unofficial].
- **When not to use:** When the domain is not easily decomposable into a cubic structure or when non-conforming meshes with stitching are acceptable and simpler to implement [S1, unofficial].

## Background
The Longest Edge Bisection (LEB) scheme was introduced in the context of real-time volumetric terrain rendering to replace octree decompositions and eliminate cracks at cell boundaries [S1, unofficial]. The method is based on the longest edge bisection of tetrahedra, a technique known in computational geometry for generating nested meshes with good element quality [S2]. The specific application to diamond hierarchies and the encoding scheme by Weiss and De Floriani [WDF08] was detailed in works on level-of-detail for volumetric terrain rendering [S1, unofficial] and supercubes for diamond hierarchies [S2]. The approach allows for efficient, crack-free surface extraction from arbitrary volumetric models such as signed distance fields [S1, unofficial].

## Sources
[S1] Level of Detail for Real-Time Volumetric Terrain Rendering, https://doi.org/10.2312/pe.vmv.vmv13.211-218, fetched 2026-10-26 (unofficial)
[S2] Supercubes: A High-Level Primitive for Diamond Hierarchies, https://doi.org/10.1109/tvcg.2009.186, fetched 2026-10-28
