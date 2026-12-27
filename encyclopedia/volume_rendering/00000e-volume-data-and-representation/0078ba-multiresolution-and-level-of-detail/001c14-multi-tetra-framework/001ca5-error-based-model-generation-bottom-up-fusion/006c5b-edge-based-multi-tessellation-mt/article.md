# Edge-based Multi-Tessellation (MT)

Also called: Edge-based MT, Edge-based Multiresolution Tetrahedral (MT) Mesh Extraction, Multi-Tessellation (MT) Definition, irregular multiresolution model

## Overview
Edge-based Multi-Tessellation (MT) is a multiresolution tetrahedral mesh model based on irregular simplicial complexes, constructed via bottom-up decimation of a reference mesh using edge-collapse simplification [S1]. It solves the problem of representing spatial fields with variable resolution while maintaining topological correctness and connectivity information, specialized for non-convex or irregular domains where regular subdivision methods are difficult to apply [S1]. Unlike the Hierarchy of Tetrahedra (HT), which uses regular tetrahedral bisection, Edge-based MT uses irregular edge collapses, allowing it to capture complex domain shapes accurately even at low resolutions, though it incurs higher storage costs for topology encoding when per-tetrahedron error values are stored [S1].

## How it works
**Inputs:** A reference mesh (the highest resolution tetrahedral decomposition of the domain $D$) and a field value table associated with the mesh vertices [S1].
**Outputs:** A multiresolution representation $M = (F_b, U, R)$ consisting of a base mesh $F_b$, a set of updates $U$, and a dependency relation $R$ [S1].

**Data Structures:**
1.  **Base Mesh ($F_b$):** An irregular coarse mesh covering the domain $D$, encoded as an indexed structure with face-adjacency information [S1].
2.  **Dependency Relation ($R$):** Encoded implicitly using a forest of binary trees and a vertex enumeration mechanism [S1].
    *   **Forest Structure:** A forest of binary trees where leaf nodes correspond to vertices of the reference mesh, internal nodes correspond to vertices generated during the decimation process, and roots correspond to vertices of the base mesh $F_b$ [S1].
    *   **Children Definition:** For each internal node $v$, its two children are the endpoints $v'$ and $v''$ of the edge $e$ created when splitting $v$ (the inverse of the edge collapse that created $v$) [S1].
    *   **Storage Cost:** 12 bytes per vertex $n$ of the reference mesh [S1].
3.  **Updates ($U$):** Each update $u$ corresponds to a vertex split (inverse of an edge collapse) [S1]. An update is implicitly encoded with the following fields [S1]:
    *   **Offset Vector:** A 3D vector used to compute the spatial position of the split vertices $v'$ and $v''$ relative to the parent vertex $v$ [S1].
    *   **Offset Value:** A scalar used to compute the field value of $v'$ and $v''$ relative to $v$ [S1].
    *   **Error Value ($\epsilon(u)$):** A scalar representing the maximum approximation error associated with the tetrahedra forming the update [S1]. This single value applies to all tetrahedra in the conforming update [S1].
    *   **Bit Mask:** A bitmask where each bit corresponds to a tetrahedron incident at the split vertex $v$ [S1]. This mask determines how incident tetrahedra are partitioned into two subsets during the vertex split operation [S1].
    *   **Storage Cost:** 18 bytes per update [S1].

**Algorithm Steps:**
1.  **Construct Reference Mesh:** Generate a fine tetrahedral mesh covering the domain $D$ [S1]. For structured data, this is typically done by splitting each cube of eight data points into five tetrahedra [S1].
2.  **Bottom-Up Decimation:** Perform edge-collapse simplification on the reference mesh to generate the base mesh and a sequence of updates [S1].
    *   **Edge Collapse:** Contract an edge $e$ with endpoints $v'$ and $v''$ to a point $v$ [S1]. Tetrahedra containing both $v'$ and $v''$ collapse into triangles [S1]. This is the simplification operator [S1].
    *   **Vertex Split (Update):** The inverse operation [S1]. Expands vertex $v$ into edge $e$ with endpoints $v'$ and $v''$ [S1]. Incident tetrahedra are partitioned into two subsets by a fan of triangles incident at $v$ [S1]. Tetrahedra in the subsets are deformed to be incident at $v'$ and $v''$ respectively [S1]. Triangles in the fan become tetrahedra incident at edge $e$ [S1].
3.  **Encode Updates:** For each vertex split performed during decimation (recorded in reverse order of collapse):
    *   Calculate the offset vector and offset value to define the geometry and field values of $v'$ and $v''$ from $v$ [S1].
    *   Calculate the error $\epsilon(u)$ as the maximum error of the tetrahedra involved in the split [S1].
    *   Generate the bit mask indicating which incident tetrahedra belong to each subset of the split [S1].
4.  **Encode Dependency:** Build the forest of binary trees [S1]. The leaves are the reference mesh vertices [S1]. Internal nodes represent the vertices created by splits [S1]. Roots are the base mesh vertices [S1]. The parent-child relationships in the tree define the dependency relation $R$: an update $u_2$ directly depends on $u_1$ if $u_2$ removes tetrahedra inserted by $u_1$ [S1].
5.  **Store Base Mesh:** Encode the remaining coarse mesh $F_b$ with its connectivity and adjacencies [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math
from typing import List, Dict, Tuple, Set

class ForestNode:
    def __init__(self, is_leaf: bool, vertex_id: int):
        self.is_leaf = is_leaf
        self.vertex_id = vertex_id
        self.left_child = None
        self.right_child = None

class Update:
    def __init__(self, parent_id: int, v1_id: int, v2_id: int,
                 offset_vec: Tuple[float, float, float], offset_val: float,
                 error_val: float, bit_mask: int):
        self.parent_id = parent_id
        self.v1_id = v1_id
        self.v2_id = v2_id
        self.offset_vec = offset_vec
        self.offset_val = offset_val
        self.error_val = error_val
        self.bit_mask = bit_mask

class Mesh:
    def __init__(self, vertices: Dict[int, Tuple[float, float, float]], 
                 tetrahedra: List[Tuple[int, int, int, int]]):
        self.vertices = vertices
        self.tetrahedra = tetrahedra
        self.adjacency = {}
        for i, tet in enumerate(tetrahedra):
            for v in tet:
                self.adjacency.setdefault(v, []).append(i)

def build_edge_based_mt(reference_mesh: Mesh, field_values: Dict[int, float]) -> Tuple[Mesh, List[Update], List[ForestNode]]:
    """
    Builds an Edge-based Multi-Tessellation from a reference mesh.
    Simulates bottom-up decimation to construct the forest and updates.
    """
    # Step 1: Initialize forest leaves for reference mesh vertices
    forest_nodes = {}
    for v_id in reference_mesh.vertices:
        forest_nodes[v_id] = ForestNode(is_leaf=True, vertex_id=v_id)
    
    # Step 2: Simulate edge-collapse decimation sequence
    # In practice, a decimation algorithm produces a list of collapses.
    # Each collapse merges v1 and v2 into a new vertex v_new.
    # We track the forest nodes and generate updates in reverse order.
    collapse_sequence = [] # List of (v1_id, v2_id, v_new_id)
    # [G] Standard edge-collapse decimation algorithm would populate this list.
    # For implementation completeness, we assume it is provided or generated.
    
    updates = []
    base_vertices = set()
    
    # Process collapses to build forest and prepare update data
    for v1_id, v2_id, v_new_id in collapse_sequence:
        # Create internal node for the collapsed vertex
        new_node = ForestNode(is_leaf=False, vertex_id=v_new_id)
        new_node.left_child = forest_nodes[v1_id]
        new_node.right_child = forest_nodes[v2_id]
        forest_nodes[v_new_id] = new_node
        
        # Track base mesh vertices (those never collapsed)
        base_vertices.add(v_new_id)
        
    # Step 3: Reverse collapses to generate updates (vertex splits)
    for v1_id, v2_id, v_new_id in reversed(collapse_sequence):
        # [G] Standard decimation computes offset vectors/values and error bounds.
        offset_vec = (0.0, 0.0, 0.0)
        offset_val = 0.0
        error_val = 0.0
        bit_mask = 0
        
        # [G] Bit mask is constructed by iterating incident tetrahedra at v_new_id
        # and assigning bits based on which subset they belong to after split.
        incident_tets = reference_mesh.adjacency.get(v_new_id, [])
        for i, tet_idx in enumerate(incident_tets):
            bit_mask |= (1 << i)
            
        updates.append(Update(
            parent_id=v_new_id,
            v1_id=v1_id,
            v2_id=v2_id,
            offset_vec=offset_vec,
            offset_val=offset_val,
            error_val=error_val,
            bit_mask=bit_mask
        ))
        
    # Step 4: Encode base mesh
    base_mesh_vertices = {v: reference_mesh.vertices[v] for v in base_vertices}
    base_mesh_tets = [tet for tet in reference_mesh.tetrahedra if all(v in base_vertices for v in tet)]
    base_mesh = Mesh(base_mesh_vertices, base_mesh_tets)
    
    return base_mesh, updates, list(forest_nodes.values())

def extract_mesh(base_mesh: Mesh, updates: List[Update], closed_set: Set[int]) -> Mesh:
    """
    Extracts a conforming mesh from the MT using a closed set of updates.
    A set U' is closed if for each u in U', all predecessors of u in R are also in U'.
    """
    current_mesh = base_mesh
    
    # Step 1: Topological sort updates based on dependency (forest parent-child)
    sorted_updates = []
    visited = set()
    def dfs(u_idx):
        if u_idx in visited: return
        visited.add(u_idx)
        for i, u in enumerate(updates):
            if u.parent_id == u_idx and i not in visited:
                dfs(i)
        sorted_updates.append(u_idx)
        
    # [G] Standard topological sort on the forest dependency graph
    for i in range(len(updates)):
        if i not in visited:
            dfs(i)
            
    # Step 2: Apply only updates in the closed set
    for u_idx in sorted_updates:
        if u_idx in closed_set:
            current_mesh = apply_vertex_split(current_mesh, updates[u_idx])
            
    return current_mesh

def apply_vertex_split(mesh: Mesh, update: Update) -> Mesh:
    """
    Applies a vertex split to the mesh.
    Expands vertex v into edge (v', v'').
    Partitions incident tetrahedra using the bit mask.
    """
    v = update.parent_id
    v1 = update.v1_id
    v2 = update.v2_id
    
    # Compute new vertex positions and field values
    v1_pos = (mesh.vertices[v][0] + update.offset_vec[0], 
              mesh.vertices[v][1] + update.offset_vec[1], 
              mesh.vertices[v][2] + update.offset_vec[2])
    v2_pos = (mesh.vertices[v][0] - update.offset_vec[0], 
              mesh.vertices[v][1] - update.offset_vec[1], 
              mesh.vertices[v][2] - update.offset_vec[2])
              
    new_vertices = mesh.vertices.copy()
    new_vertices[v1] = v1_pos
    new_vertices[v2] = v2_pos
    
    # Partition incident tetrahedra using bit mask
    incident_tets = mesh.adjacency.get(v, [])
    subset1 = []
    subset2 = []
    fan_triangles = []
    
    for i, tet_idx in enumerate(incident_tets):
        tet = mesh.tetrahedra[tet_idx]
        if update.bit_mask & (1 << i):
            subset1.append(tet)
        else:
            subset2.append(tet)
            
    # [G] Fan triangles are formed by common faces of subset1 and subset2 incident to v.
    # These faces are expanded into tetrahedra using the new edge (v1, v2).
    new_tetrahedra = []
    for t1 in subset1:
        for t2 in subset2:
            # [G] Standard geometric reconstruction creates new tets from fan faces
            new_tetrahedra.append((t1[0], t1[1], t1[2], t1[3])) # Placeholder for actual reconstruction logic
    for t in subset1 + subset2:
        new_tetrahedra.append(t)
        
    # Update mesh connectivity
    new_tets = [t for t in mesh.tetrahedra if t not in incident_tets] + new_tetrahedra
    new_adjacency = {}
    for i, tet in enumerate(new_tets):
        for v_id in tet:
            new_adjacency.setdefault(v_id, []).append(i)
            
    return Mesh(new_vertices, new_tets)
```

**Parameters and Typical Values:**
*   **Storage Cost:**
    *   Dependency relation: 12 bytes per vertex $n$ of the reference mesh [S1].
    *   Update information: 18 bytes per update [S1].
    *   Total storage: $30n$ bytes plus the cost of the base mesh (negligible) [S1].
*   **Update Statistics (from experiments on "Smallbucky" and "Plasma" datasets):**
    *   Average number of tetrahedra added by an update: 5 [S1].
    *   Average size of first component (sub-mesh $\phi_1$): 27 tetrahedra [S1].
    *   Average size of second component (split-set $\phi_2$): 32 tetrahedra [S1].
*   **Mesh Quality:**
    *   Average circumradius-to-shortest-edge ratio ($r$): 1.38 [S1].

**Edge Cases and Pitfalls:**
*   **Closed Sets:** Extracting a mesh requires selecting a *closed* subset of updates [S1]. If a subset is not closed (i.e., an update is included but its dependency predecessor is not), the resulting mesh will be topologically invalid (non-conforming) [S1].
*   **Error Estimation:** The error value $\epsilon(u)$ is a single scalar for the entire update [S1]. This assumes uniform error distribution within the update [S1]. If error varies significantly within the split region, this single value may not accurately reflect the local approximation quality [S1].
*   **Bit Mask Size:** The bit mask size depends on the number of incident tetrahedra [S1]. For high-degree vertices, this can be large, though the source notes it is part of the 18-byte update cost, implying a fixed or compressed representation [S1].

## Subtopics

### Hierarchy of Tetrahedra (HT)
A regular multiresolution model based on top-down recursive refinement (tetrahedral bisection) of a base mesh [S1]. It is specific to structured data and produces Delaunay tetrahedra with better shape quality (lower $r$ ratio) but has higher storage cost for error values (49n bytes) compared to MT's 30n bytes [S1]. Choose HT for structured data where mesh quality and isosurface pruning efficiency are critical; choose MT for irregular domains or when lower storage cost for topology is preferred [S1].

### Regular Multi-Tessellation
A conforming multiresolution mesh built through top-down recursive refinement of the base mesh [S1]. It is the regular counterpart to the irregular Edge-based MT [S1]. It uses tetrahedral bisection and is suitable for structured grids [S1].

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** $O(n)$, where $n$ is the number of vertices in the reference mesh [S1]. Total storage is $30n$ bytes plus base mesh overhead [S1].
*   **Measured Performance:**
    *   Storage cost is approximately 1/5th of storing the reference mesh with connectivity and face-adjacency, and less than 2/5th with connectivity only [S1].
    *   MT uses fewer tetrahedra than HT for the same data (e.g., 163,840 vs 196,608 for "Smallbucky" at full resolution) because it splits cubes into 5 tetrahedra vs HT's 6 [S1].
*   **Strengths:**
    *   Handles irregular and non-convex domains effectively [S1].
    *   Lower storage cost for topology compared to full resolution mesh [S1].
    *   Extracts meshes with connectivity and adjacency information at no extra cost [S1].
*   **Limitations:**
    *   Higher storage cost than HT if per-tetrahedron error values are stored (49n bytes vs 30n bytes) [S1].
    *   Tetrahedra quality (circumradius-to-shortest-edge ratio) is lower than HT (1.38 vs better for HT) [S1].
    *   Edge collapse is less flexible than vertex insertion for non-convex domains, but vertex insertion is difficult for irregular meshes [S1].
*   **When to Use:** Use Edge-based MT for irregular or unstructured data sets where capturing the domain shape accurately is important and storage efficiency for topology is a priority [S1]. Use HT for structured data where mesh quality and isosurface pruning efficiency are more important [S1].

## Background
Edge-based Multi-Tessellation was introduced in [2] (cited as [S1] in the provided text, likely "Multiresolution tetrahedral meshes: an analysis and a comparison" by the same authors as [S1]) as the only known multiresolution model based on irregular meshes at the time of writing [S1]. It specializes a continuous multiresolution model for representing k-dimensional spatial entities through simplicial complexes [S1]. The method builds on techniques for encoding dependency relations in triangle meshes by El Sana and Varshney [7] (cited in [S1]) [S1]. It is used in volume rendering and geometric computations over irregular domains [S1].

## Sources
[S1] Multiresolution tetrahedral meshes: an analysis and a comparison, https://doi.org/10.1109/smi.2002.1003532, fetched 2026-10-26
