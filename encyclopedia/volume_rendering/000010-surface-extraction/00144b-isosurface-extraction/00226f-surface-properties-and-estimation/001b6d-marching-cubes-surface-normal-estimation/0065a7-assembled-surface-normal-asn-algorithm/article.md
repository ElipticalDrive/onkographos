# Assembled Surface Normal (ASN) algorithm
## Overview
The Assembled Surface Normal (ASN) algorithm identifies the external boundary of a hexahedral finite element mesh by assembling local normal vectors at nodes, which cancel out for internal surfaces [S1, unofficial]. It differs from sibling methods like the Polygon-Search/Cancel algorithm by relying on vector cancellation during finite element assembly rather than explicit topological pairing [S1, unofficial].
## How it works
**Inputs and Outputs:**
*   **Input:** Hexahedral mesh defined by global nodal coordinates and reduced surface connectivity data $S_{ij}$ [S1, unofficial].
*   **Output:** A set of unique, averaged unit normal vectors for nodes on the external surface; internal nodes are identified by zero-magnitude normals [S1, unofficial].

**Data Structures:**
*   $S_{ij}$: Reduced connectivity data associating local nodal numbers with hex element faces [S1, unofficial].
    *   $i$: Index ranging from $1$ to $6 N_{hex}$, where $N_{hex}$ is the number of hex elements (each element has 6 faces) [S1, unofficial].
    *   $j$: Index ranging from $1$ to $N_{nse}$, where $N_{nse}$ is the number of nodes per surface element (typically 4 for quadrilateral faces) [S1, unofficial].
    *   Layout: Maps a local node index on a specific face of an element to its global node number [S1, unofficial].

**Steps:**
1.  **Compute Local Normals:** For each face of every hex element, compute the local normal vector at each node of that face using the cross product of edge vectors derived from global coordinates gathered via $S_{ij}$ [S1, unofficial]. For node $n_1$ on a face, the local normal $\mathbf{n}_j$ is:
    $$ \mathbf{n}_j = (\mathbf{x}_{n_2} - \mathbf{x}_{n_1}) \times (\mathbf{x}_{n_3} - \mathbf{x}_{n_1}) $$
    where $\mathbf{x}$ denotes the global coordinate vector of the node [S1, unofficial].
2.  **Normalize Local Normals:** Convert each local normal to a unit vector $\mathbf{e}_j$:
    $$ \mathbf{e}_j = \frac{\mathbf{n}_j}{\|\mathbf{n}_j\|} $$ [S1, unofficial].
3.  **Assemble Global Normals:** Perform a finite element assembly procedure to sum the local unit vectors $\mathbf{e}_j$ into a global assembled normal vector $\mathbf{n}^i$ for each global node $i$ [S1, unofficial]. This scatters contributions from local face nodes to their corresponding global node indices using the global nodal numbering embedded in $S_{ij}$ [S1, unofficial].
4.  **Normalize Global Normals:** Compute the final global unit normal vector $\mathbf{e}^i$ for each node:
    $$ \mathbf{e}^i = \frac{\mathbf{n}^i}{\|\mathbf{n}^i\|} $$ [S1, unofficial].
5.  **Identify Surface:** Nodes with $\|\mathbf{n}^i\| \approx 0$ are internal (normals canceled out) [S1, unofficial]. Nodes with non-zero $\mathbf{e}^i$ are on the external surface [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def cross_product(a, b):
    return [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]]

def magnitude(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def normalize(v):
    m = magnitude(v)
    if m == 0: return [0.0, 0.0, 0.0]
    return [x / m for x in v]

def assembled_surface_normal(S_ij, global_nodes):
    """
    S_ij: List of faces. Each face is a list of Nnse global node indices.
    global_nodes: Array of global node coordinates (N, 3).
    """
    Nnse = len(S_ij[0])      # Number of nodes per face (typically 4)
    
    # Initialize global assembled normals to zero
    max_node_id = max(node_id for face in S_ij for node_id in face)
    global_normals = [[0.0, 0.0, 0.0] for _ in range(max_node_id + 1)]
    
    # Step 1 & 2: Compute local normals, normalize, and scatter to global
    for face in S_ij:
        # Get coordinates for the nodes on this face
        coords = [global_nodes[node_id] for node_id in face]
        
        for j in range(Nnse):
            # Compute local normal at node j using cross product of two edges
            # Matches source formula: n_j = (x_{next} - x_j) x (x_{prev} - x_j)
            next_j = (j + 1) % Nnse
            prev_j = (j - 1) % Nnse
            
            edge1 = [coords[next_j][k] - coords[j][k] for k in range(3)]
            edge2 = [coords[prev_j][k] - coords[j][k] for k in range(3)]
            
            local_normal = cross_product(edge1, edge2)
            local_unit = normalize(local_normal)
            
            # Step 3: Assemble (scatter) to global node
            global_node_id = face[j]
            global_normals[global_node_id][0] += local_unit[0]
            global_normals[global_node_id][1] += local_unit[1]
            global_normals[global_node_id][2] += local_unit[2]

    # Step 4: Normalize global normals
    final_normals = {}
    for node_id, vec in enumerate(global_normals):
        mag = magnitude(vec)
        if mag > 1e-9:
            final_normals[node_id] = [v / mag for v in vec]
        else:
            final_normals[node_id] = [0.0, 0.0, 0.0]
            
    return final_normals
```

**Parameters:**
*   $N_{hex}$: Number of hexahedral elements [S1, unofficial].
*   $N_{nse}$: Number of nodes per surface element (4 for quads) [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Internal Surface Cancellation:** Paired internal surfaces generate vertex unit normals that cancel during assembly, resulting in zero components for internal nodes [S1, unofficial]. This is the primary mechanism for surface identification [S1, unofficial].
*   **Loss of Topology:** The algorithm discards all interior data and retains only the polygons associated with the empty shell for rendering [S1, unofficial]. It fails to retain volumetric and topological information required for adaptive schemes [S1, unofficial].

## Subtopics

### [SEVA (Surface Extraction with Volumetric Adaptivity)](19436-seva-surface-extraction-with-volumetric-adaptivity.md)
SEVA is a two-pass algorithm for incremental surface extraction from hexahedral finite element meshes that accommodates volumetric adaptivity, such as element removal or failure. It identifies paired internal surfaces by hashing local connectivity and nodal weights, then constructs a polygon list containing only external (unpaired) surfaces. It is distinguished from standard marching cubes by its explicit handling of element removal via a master surface list counter, ensuring that previously hidden interior surfaces are correctly exposed as external surfaces when adjacent elements fail.

## Operating characteristics
*   **Time Complexity:** The algorithm requires $24 N_{hex}$ unit normal computations plus global assembly operations for a given 3-D mesh [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Provides a robust surface extraction mechanism for identifying the external surface of a domain [S1, unofficial].
*   **Limitations:** Computationally intensive compared to alternatives like PSC [S1, unofficial]. Discards interior data, making it unsuitable for adaptive remeshing or volumetric analysis [S1, unofficial].
*   **When to use:** When only the external shell geometry is needed for rendering and adaptive topological data is not required [S1, unofficial].
*   **When not to use:** When volumetric adaptivity, element removal, or interior topology preservation is necessary [S1, unofficial].

## Background
The Assembled Surface Normal (ASN) algorithm was introduced by Belytschko and Law in 1985 [S1, unofficial]. It is based on finite element assembly procedures, similar to those described by Hughes (1987) [S1, unofficial]. It is used in visualization methods for high-resolution, transient, 3-D finite element simulations [S1, unofficial].

## Sources
[S1] Visualization methods for high-resolution, transient, 3-D, finite element situations, https://digital.library.unt.edu/ark:/67531/metadc686501/?q=tensor field visualization volume, fetched 2026-10-29 (unofficial)
