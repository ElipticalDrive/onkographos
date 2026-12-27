# Contour Tree

Also called: Join Tree, Split Tree

## Overview
The contour tree is a topological data structure that encodes how contour components merge and split as the isovalue sweeps across the scalar range [S2, unofficial][S3, unofficial]. It captures the evolution of isosurfaces by tracking connected level sets, representing the scalar field's topology as a tree of critical points and arcs [S3, unofficial]. Unlike the [Reeb Graph](9315-reeb-graph.md), which handles domains with loops, the contour tree assumes a simply connected domain [S3, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A mesh $M$ of size $n$ embedded in $\mathbb{R}^d$ and a continuous real-valued function $\mathcal{F}$ defined over all cells of $M$ [S4].
*   **Output:** A contour tree $\mathcal{T}$ consisting of supernodes (vertices) and superarcs (edges) [S4].

**Data Structures:**
*   **Event Queue:** A heap structure storing vertices to be processed in decreasing order of scalar value [S4].
*   **Status Structure:** Implicitly maintained in the mesh. Each active cell stores a pointer to a contour name, which in turn points to the corresponding superarc in $\mathcal{T}$ [S4].
*   **Active Cells:** Cells intersected by the current isosurface. Only active cells require status pointers [S4].

**Assumptions:**
1.  Inside any face of any dimension of $M$, all criticalities and their function values can be determined [S4].
2.  Inside any face, the range $(\min, \max)$ of function values can be determined [S4].
3.  Inside any face, the piece of contour of any value can be determined [S4].
4.  In 2D facets/edges, these computations take $O(1)$ time; for vertices, time is linear in degree [S4].
5.  All bifurcations and junctions have degree exactly 3 (out-degree 2 for bifurcations, in-degree 2 for junctions). Higher degrees are clusters of degree-3 supernodes [S4].

**Definitions:**
*   **Contour Class:** A maximal set of continuous contours not containing critical points [S6].
*   **Supernode:** A node in $\mathcal{T}$ corresponding to a contour containing a criticality [S4].
    *   **Leaf:** Local maximum (contour created) or local minimum (contour destroyed) [S3, unofficial].
    *   **Bifurcation:** In-degree 1, out-degree > 1 (split) [S4].
    *   **Junction:** In-degree > 1, out-degree 1 (merge) [S4].
    *   **Normal:** In-degree 1, out-degree 1 [S4].
*   **Superarc:** An edge in $\mathcal{T}$ representing a single contour between its creation and destruction supernodes [S3, unofficial].

**Algorithm (2D Sweep):**
The algorithm sweeps the scalar value from $+\infty$ to $-\infty$, tracking active contours [S4].

1.  **Initialize:**
    *   Create an empty event queue $Q$.
    *   Identify all local maxima in $M$. Insert their values into $Q$ [S4].
    *   Initialize the status structure: no cells are active [S4].
    *   Initialize empty contour tree $\mathcal{T}$ [S4].

2.  **Process Events:**
    *   While $Q$ is not empty:
        *   Extract vertex $v$ with highest scalar value from $Q$ [S4].
        *   Determine type of $v$: local maximum, local minimum, saddle, or non-critical [S4].
        *   **If Local Maximum:**
            *   Create new supernode $u_{max}$ in $\mathcal{T}$ [S4].
            *   Create new superarc $a$ incident to $u_{max}$ (no lower node yet) [S4].
            *   Mark all cells incident to $v$ as active [S4].
            *   Set pointer of each active cell to contour name $C$, where $C$ points to $a$ [S4].
        *   **If Local Minimum:**
            *   Create new supernode $u_{min}$ in $\mathcal{T}$ [S4].
            *   Identify the superarc $a$ corresponding to the disappearing contour at $v$'s value [S4].
            *   Attach $a$ to $u_{min}$ [S4].
            *   Mark all cells incident to $v$ as inactive. Remove them from the active mesh copy if optimizing storage [S4].
        *   **If Non-Critical Vertex:**
            *   Create new node $u$ in $\mathcal{T}$ [S4].
            *   Identify the superarc $a$ corresponding to the contour containing the vertex [S4].
            *   Make $a$ incident to $u$ [S4].
            *   Create new arc $a'$ incident to $u$ [S4].
            *   Determine which incident cells stop being active and which start [S4].
            *   For newly active cells, set their pointer to the contour name of $a'$ [S4].
            *   For remaining active cells, pointers remain unchanged [S4].
            *   Insert newly active incident vertices into $Q$ [S4].
        *   **If Saddle:**
            *   Determine the saddle type (merge or split) by traversing the contour containing $v$ [S4].
            *   **Merge (two contours $C_i, C_j$ merge):**
                *   Create new supernode $u_{junction}$ in $\mathcal{T}$ [S4].
                *   Make the superarcs corresponding to contours $C_i$ and $C_j$ incident to $u_{junction}$ [S4].
                *   Create new superarc $a_{new}$ for the merged contour [S4]. Attach $a_{new}$ to $u_{junction}$ [S4].
                *   Identify smaller contour using tandem search [S4].
                *   Rename cells in smaller contour to point to $a_{new}$'s contour name [S4].
            *   **Split (one contour $C_k$ splits into $C_i, C_j$):**
                *   Create new supernode $u_{bifurcation}$ for one existing superarc [S4].
                *   Create new superarc $a_{new}$ for the new contour branch [S4].
                *   Identify smaller resulting contour using tandem search from saddle [S4].
                *   Rename cells in smaller resulting contour to point to $a_{new}$'s contour name [S4].
            *   Insert newly active incident vertices into $Q$ [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import heapq

def compute_contour_tree(mesh, function):
    # Data structures
    event_queue = []  # Min-heap storing (-value, vertex)
    active_cells = {}  # Maps cell_id -> contour_name
    contour_to_arc = {}  # Maps contour_name -> superarc_object
    supernodes = []
    superarcs = []
    processed_vertices = set()
    
    def create_supernode(value, node_type):
        node = {'value': value, 'type': node_type, 'children': [], 'parent': None}
        supernodes.append(node)
        return node

    def create_superarc(parent_node, child_node=None):
        arc = {'parent': parent_node, 'child': child_node, 'contour_name': f"arc_{len(superarcs)}"}
        superarcs.append(arc)
        contour_to_arc[arc['contour_name']] = arc
        return arc

    # 1. Initialize event queue with local maxima
    for v in mesh.vertices:
        if all(function(v) > function(n) for n in mesh.neighbors(v)):
            heapq.heappush(event_queue, (-function(v), v))
            
    # 2. Process events
    while event_queue:
        neg_val, v = heapq.heappop(event_queue)
        val = -neg_val
        
        if v in processed_vertices:
            continue
        processed_vertices.add(v)
        
        # Classify vertex type
        neighbors = mesh.neighbors(v)
        if not neighbors:
            v_type = 'LOCAL_MAX'
        else:
            max_n = max(function(n) for n in neighbors)
            min_n = min(function(n) for n in neighbors)
            if function(v) > max_n:
                v_type = 'LOCAL_MAX'
            elif function(v) < min_n:
                v_type = 'LOCAL_MIN'
            elif min_n < function(v) < max_n:
                v_type = 'SADDLE'
            else:
                v_type = 'NON_CRITICAL'
        
        if v_type == 'LOCAL_MAX':
            u_max = create_supernode(val, 'MAX')
            arc = create_superarc(u_max)
            # Mark all cells incident to v as active [S4]
            for cell in mesh.incident_cells(v):
                if cell not in active_cells:
                    active_cells[cell] = arc['contour_name']
                    for neighbor_v in mesh.vertices_of(cell):
                        if neighbor_v not in processed_vertices:
                            heapq.heappush(event_queue, (-function(neighbor_v), neighbor_v))
                            
        elif v_type == 'LOCAL_MIN':
            u_min = create_supernode(val, 'MIN')
            # Identify the superarc a corresponding to the disappearing contour at v's value [S4]
            incident_cells = mesh.incident_cells(v)
            if incident_cells:
                active_arc_name = active_cells[incident_cells[0]]
                active_arc = contour_to_arc[active_arc_name]
                active_arc['child'] = u_min
                # Mark all cells incident to v as inactive [S4]
                for cell in incident_cells:
                    if cell in active_cells:
                        del active_cells[cell]
                        
        elif v_type == 'NON_CRITICAL':
            u_node = create_supernode(val, 'NORMAL')
            incident_cells = mesh.incident_cells(v)
            # Use the active cell's pointer to find the superarc [S4]
            active_arc_name = active_cells[incident_cells[0]]
            active_arc = contour_to_arc[active_arc_name]
            active_arc['child'] = u_node
            # Create new arc incident to the node [S4]
            new_arc = create_superarc(u_node)
            
            # Determine which incident cells stop being active and which start [S4]
            for cell in incident_cells:
                if cell not in active_cells:
                    active_cells[cell] = new_arc['contour_name']
                    for neighbor_v in mesh.vertices_of(cell):
                        if neighbor_v not in processed_vertices:
                            heapq.heappush(event_queue, (-function(neighbor_v), neighbor_v))
                            
        elif v_type == 'SADDLE':
            incident_cells = mesh.incident_cells(v)
            active_arc_names = set(active_cells[c] for c in incident_cells if c in active_cells)
            
            if len(active_arc_names) > 1:
                # Merge: two contours Ci, Cj merge [S4]
                u_junction = create_supernode(val, 'JUNCTION')
                for arc_name in active_arc_names:
                    contour_to_arc[arc_name]['child'] = u_junction
                
                new_arc = create_superarc(u_junction)
                
                # Tandem search to find smaller contour [S4]
                # Traverse both contours simultaneously, alternating steps
                smaller_contour_cells = []
                q1 = [c for c in incident_cells if active_cells.get(c) == list(active_arc_names)[0]]
                q2 = [c for c in incident_cells if active_cells.get(c) == list(active_arc_names)[1]]
                visited1, visited2 = set(), set()
                while q1 and q2:
                    if q1:
                        c = q1.pop(0)
                        if c not in visited1:
                            visited1.add(c)
                            smaller_contour_cells.append(c)
                            for neighbor in mesh.neighbors_of_cell(c):
                                if active_cells.get(neighbor) == list(active_arc_names)[0] and neighbor not in visited1:
                                    q1.append(neighbor)
                    if q2:
                        c = q2.pop(0)
                        if c not in visited2:
                            visited2.add(c)
                            smaller_contour_cells.append(c)
                            for neighbor in mesh.neighbors_of_cell(c):
                                if active_cells.get(neighbor) == list(active_arc_names)[1] and neighbor not in visited2:
                                    q2.append(neighbor)
                
                # Rename cells in smaller contour to new superarc's name [S4]
                for cell in smaller_contour_cells:
                    active_cells[cell] = new_arc['contour_name']
            else:
                # Split: one contour Ck splits into Ci, Cj [S4]
                u_bifurcation = create_supernode(val, 'BIFURCATION')
                old_arc_name = list(active_arc_names)[0]
                new_arc = create_superarc(u_bifurcation)
                
                # Tandem search from saddle in two opposite directions [S4]
                smaller_branch_cells = []
                q1 = [c for c in incident_cells if active_cells.get(c) == old_arc_name]
                q2 = [c for c in incident_cells if active_cells.get(c) == old_arc_name]
                visited1, visited2 = set(), set()
                while q1 and q2:
                    if q1:
                        c = q1.pop(0)
                        if c not in visited1:
                            visited1.add(c)
                            smaller_branch_cells.append(c)
                            for neighbor in mesh.neighbors_of_cell(c):
                                if active_cells.get(neighbor) == old_arc_name and neighbor not in visited1:
                                    q1.append(neighbor)
                    if q2:
                        c = q2.pop(0)
                        if c not in visited2:
                            visited2.add(c)
                            smaller_branch_cells.append(c)
                            for neighbor in mesh.neighbors_of_cell(c):
                                if active_cells.get(neighbor) == old_arc_name and neighbor not in visited2:
                                    q2.append(neighbor)
                    
                # Rename cells in smaller resulting contour [S4]
                for cell in smaller_branch_cells:
                    active_cells[cell] = new_arc['contour_name']
            
            # Insert newly active incident vertices into queue [S4]
            for cell in incident_cells:
                if cell not in active_cells:
                    active_cells[cell] = new_arc['contour_name']
                    for neighbor_v in mesh.vertices_of(cell):
                        if neighbor_v not in processed_vertices:
                            heapq.heappush(event_queue, (-function(neighbor_v), neighbor_v))
                            
    return {'supernodes': supernodes, 'superarcs': superarcs}
```

**Edge Cases and Pitfalls:**
*   **Genus:** The contour tree does not capture changes in topological genus (loops) [S3, unofficial]. The input domain must be simply connected [S3, unofficial].
*   **Storage:** Storing pointers for all cells is expensive. Optimization: maintain a copy of only the active part of the mesh. Delete cells from the copy when they become inactive [S4].
*   **Size Tracking:** Cannot track contour size in an integer for efficient Split; tandem search is required [S4].
*   **High Dimensions:** Critical vertices are difficult to identify in 4D+ data [S3, unofficial].

## Subtopics

### [Reeb Graph](9315-reeb-graph.md)
Generalizes the contour tree to handle domains with loops (non-simply connected). It explicitly accounts for the genus of the input domain and serves as a roadmap for volume exploration and automatic transfer function design.

### [Topological Zone Transfer Function Application](11654-topological-zone-transfer-function-application.md)
Applies distinct transfer functions to different topological zones of a scalar field, determined by mapping sample points to arcs in a contour tree via monotone paths. It uses dynamic tube sweeping to broaden connections between components, providing a smoother approximation of the scalar field.

### [Contour-Tree-Defined Segmentation](11672-contour-tree-defined-segmentation.md)
Partitions a scalar volume into topological zones, where each zone corresponds to an arc in the contour tree of the underlying trilinear interpolant. It solves the problem of assigning independent transfer functions to distinct topological structures based on their creation and destruction isovalue ranges.

### [Stratified Morse Theory for Euler Characteristic](11757-stratified-morse-theory-for-euler-characteristic.md)
A mathematical framework and verification pipeline used to compute the Euler characteristic ($\chi$) of isosurfaces generated from piecewise trilinear scalar fields. It explicitly stratifies the grid into vertices, edges, faces, and cells to apply Morse theory locally, making it robust for verifying algorithms that guarantee topological correctness in the presence of ambiguous configurations.

### [Time-varying Contour Topology Tracking](17245-time-varying-contour-topology-tracking.md)
Establishes temporal correspondence between isosurfaces in time-varying scalar fields by maintaining and intersecting labeled Join Trees (JT) and Separate Trees (ST) across consecutive timesteps. It explicitly handles the dynamic intersection of upper and lower objects between timesteps to resolve topology changes.

### [Path Seeds](23817-path-seeds.md)
Generates isosurface seeds directly from a contour tree at runtime, replacing pre-computed minimal seed sets. This approach reduces memory overhead and pre-processing time while maintaining a one-to-one correspondence between contours, isosurface seeds, and superarcs of the contour tree. It achieves provably minimal storage complexity of $\Theta(t)$ where $t$ is the number of branches.

### [Minimal Seed Set Extraction](23824-minimal-seed-set-extraction.md)
Computes a small subset of mesh cells (seeds) such that every possible isosurface contour of a scalar field passes through at least one seed. It uses a greedy sweep algorithm that guarantees a seed set with at most $b$ more seeds than the optimum, where $b$ is the number of bifurcations in the contour tree.

### [Greedy Approximation for Small Seed Sets](24452-greedy-approximation-for-small-seed-sets.md)
Computes a seed set for isosurface traversal in a scalar field represented by a mesh, ensuring that every possible contour passes through at least one seed. It builds on the contour tree to provide a seed set whose size is guaranteed to be no more than twice the size of the minimum possible seed set. It achieves near-linear time complexity ($O(n \log^2 n)$ in 2D) while maintaining a strict approximation bound.

### Contour Tree Branch Navigation
Navigates the contour tree to find paths between branches [S7, unofficial]. Uses a rooted tree decomposition instead of the contour tree (a free tree) to find the path between branches $b$ and $c$ [S7, unofficial]. Walks up the parent link of the deeper of the two branches simultaneously until both paths reach the common ancestor $a$ [S7, unofficial]. Stops if walking towards increasing function value passes a saddle with a higher value than the sampled point, or if walking towards decreasing function value passes a saddle with a lower value [S7, unofficial].

## Operating characteristics
*   **Time Complexity:**
    *   General $d$-dimensional: $O(n^2)$ worst-case time, $O(n \log n + \sum |C_i|)$ where $m$ is saddles and $|C_i|$ is contour complexity [S4].
    *   2D Mesh: $O(n \log n)$ time [S4].
    *   Merging Global Join/Split Trees: Linear time in total number of critical points [S1].
*   **Space Complexity:**
    *   Standard: $O(n)$ storage [S4].
    *   Optimized (Active Copy): $O(\text{no. maxima} + \max |C_i|)$ additional storage [S4].
*   **Performance:**
    *   Multithreaded "contour forest" algorithms offer speedups limited by load imbalance and redundant computations [S3, unofficial].
    *   Sorting only critical vertices improves processing time in large datasets [S3, unofficial].
*   **Strengths:**
    *   Captures topological changes (merges/splits) explicitly [S3, unofficial].
    *   Enables seed-based isosurface extraction, reducing storage for interval trees [S4].
    *   Identifies important isovalues via persistence metrics [S2, unofficial].
*   **Limitations:**
    *   Requires simply connected domains (no loops) [S3, unofficial].
    *   Does not capture genus changes [S3, unofficial].
    *   Critical point identification is difficult in 4D+ [S3, unofficial].

## Background
The contour tree was formalized in "Computing Contour Trees in All Dimensions" by Hamish Carr, Jack Snoeyink, and Ulrike Axen (2003) [S2, unofficial]. It builds on earlier work by Boyell and Ruston [S3, unofficial] and uses concepts from Morse theory to capture topology changes at critical points [S3, unofficial]. It is used to identify important isovalues, generate seed sets for isosurface extraction, and serve as a visual representation of data topology [S5].

## Sources
[S1] Computing Contour Trees for 2D Piecewise Polynomial Functions, https://doi.org/10.1111/cgf.13165, fetched 2026-10-26
[S2] Visualization and Data Analysis for High-Performance Computing, https://doi.org/10.2172/1329547, fetched 2026-10-26 (unofficial)
[S3] Chapter Topological Visualisation Techniques for Volume Multifield Data, https://archive.org/details/oapen-20.500.12657-49310, fetched 2026-10-27 (unofficial)
[S4] Contour trees and small seed sets for isosurface traversal, https://doi.org/10.1145/262839.269238, fetched 2026-10-27
[S5] Path Seeds and Flexible Isosurfaces Using Topology for Exploratory Visualization, https://doi.org/10.2312/vissym/vissym03/049-058, fetched 2026-10-30
[S6] Time-varying contour topology, https://doi.org/10.1109/tvcg.2006.16, fetched 2026-11-08
[S7] Topology-Controlled Volume Rendering, https://www.computer.org/csdl/journal/tg/2007/02/04069241/13rRUytF41s, fetched 2026-10-31 (unofficial)
